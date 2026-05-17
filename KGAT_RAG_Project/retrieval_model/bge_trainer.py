import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
from utils.config_loader import ConfigLoader
from transformers import get_linear_schedule_with_warmup


class EmbeddingDataset(Dataset):

    def __init__(self, data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} training samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sample = {
            "query": item["query"],
            "positive": item["positive"],
            "negative": item.get("negative", [])
        }
        return sample


class EmbeddingTrainer:

    def __init__(self, config: ConfigLoader = None):
        self.config = config if config else ConfigLoader()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.batch_size = self.config.get("training.batch_size", 16)
        self.epochs = self.config.get("training.epochs", 5)
        self.learning_rate = self.config.get("training.learning_rate", 3e-5)
        self.gradient_accumulation_steps = self.config.get("training.gradient_accumulation_steps", 2)
        self.temperature = self.config.get("training.temperature", 0.1)
        self.warmup_steps = self.config.get("training.warmup_steps", 200)
        self.max_grad_norm = self.config.get("training.max_grad_norm", 1.0)
        self.max_length = self.config.get("training.max_length", 256)

        self.output_path = self.config.get("data.output_path")
        self.model_save_path = self.config.get("data.model_path",
                                               os.path.join(self.output_path, "tcm_embedding_model"))
        self.model_name = self.config.get("embedding.model_name", "BAAI/bge-m3")

        self._init_model()

    def _init_model(self):
        from sentence_transformers import SentenceTransformer

        print(f"Initializing model: {self.model_name}")

        local_model_path = self.config.get("data.model_path")
        if local_model_path and os.path.exists(local_model_path):
            model_files = os.listdir(local_model_path)
            if "config.json" in model_files and "pytorch_model.bin" in model_files:
                print(f"Loading from configured path: {local_model_path}")
                self.model = SentenceTransformer(local_model_path)
                print("Model loaded successfully!")
                self._setup_training()
                return

        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
        model_cache_path = os.path.join(cache_dir, f"models--{self.model_name.replace('/', '--')}")
        if os.path.exists(model_cache_path):
            snapshots_dir = os.path.join(model_cache_path, "snapshots")
            if os.path.exists(snapshots_dir):
                snapshots = os.listdir(snapshots_dir)
                if snapshots:
                    snapshot_path = os.path.join(snapshots_dir, snapshots[0])
                    print(f"Loading from HuggingFace cache: {snapshot_path}")
                    self.model = SentenceTransformer(snapshot_path)
                    print("Model loaded successfully!")
                    self._setup_training()
                    return

        print(f"Downloading from HuggingFace Hub...")
        self.model = SentenceTransformer(self.model_name)
        print("Model downloaded successfully!")
        self._setup_training()

    def _setup_training(self):
        self.model = self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.CrossEntropyLoss()
        self.scheduler = None
        self.scaler = torch.amp.GradScaler("cuda") if self.device.type == "cuda" else None
        print(f"Training setup: lr={self.learning_rate}, temp={self.temperature}, "
              f"amp={self.scaler is not None}")

    def _encode(self, texts):
        features = self.model.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        features = {k: v.to(self.device) for k, v in features.items()}
        output = self.model(features)
        embeddings = output["sentence_embedding"]
        return torch.nn.functional.normalize(embeddings, p=2, dim=1)

    @torch.no_grad()
    def _validate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        for batch in dataloader:
            q_emb = self._encode(batch["query"])
            p_emb = self._encode(batch["positive"])
            sim = torch.matmul(q_emb, p_emb.t()) / self.temperature
            labels = torch.arange(q_emb.size(0), device=self.device)
            total_loss += self.loss_fn(sim, labels).item()
        self.model.train()
        return total_loss / len(dataloader)

    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(progress_bar):
            with torch.amp.autocast("cuda", enabled=self.scaler is not None):
                q_emb = self._encode(batch["query"])
                p_emb = self._encode(batch["positive"])
                sim = torch.matmul(q_emb, p_emb.t()) / self.temperature
                labels = torch.arange(q_emb.size(0), device=self.device)
                loss = self.loss_fn(sim, labels)
                loss = loss / self.gradient_accumulation_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % self.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.gradient_accumulation_steps

            if step % 20 == 0:
                with torch.no_grad():
                    pos_sim = sim.diag().mean().item()
                    neg_mask = ~torch.eye(q_emb.size(0), dtype=bool, device=self.device)
                    neg_sim = sim[neg_mask].mean().item()
                progress_bar.set_postfix({
                    "loss": f"{loss.item() * self.gradient_accumulation_steps:.4f}",
                    "pos": f"{pos_sim:.3f}",
                    "neg": f"{neg_sim:.3f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                })

        remaining = (step + 1) % self.gradient_accumulation_steps
        if remaining != 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad()

        return total_loss / len(dataloader)

    def _load_checkpoint(self):
        if not os.path.isdir(self.model_save_path):
            return None, 0
        ckpts = [f for f in os.listdir(self.model_save_path)
                 if f.startswith("epoch_") and f.endswith(".pth")]
        if not ckpts:
            return None, 0
        ckpts.sort(key=lambda x: int(x.replace("epoch_", "").replace(".pth", "")))
        latest = ckpts[-1]
        ckpt = torch.load(os.path.join(self.model_save_path, latest),
                          map_location=self.device)
        return ckpt, ckpt["epoch"]

    def train(self, train_data_path, val_data_path=None, resume=True):
        start_epoch = 1
        if resume:
            ckpt, completed = self._load_checkpoint()
            if ckpt is not None:
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch = completed + 1
                print(f"Resumed from epoch_{completed}.pth, start at epoch {start_epoch}")

        if start_epoch > self.epochs:
            print(f"Already completed {self.epochs} epochs, skip training")
            return

        print("=" * 50)
        print(f"Training: {self.model_name}  (in-batch negatives)")
        print(f"  Epochs: {start_epoch}-{self.epochs}  |  BS: {self.batch_size}")
        print(f"  LR: {self.learning_rate}  |  Temp: {self.temperature}")
        print("=" * 50)

        dataset = EmbeddingDataset(train_data_path)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                                collate_fn=self._collate_fn)

        val_loader = None
        if val_data_path and os.path.exists(val_data_path):
            val_dataset = EmbeddingDataset(val_data_path)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size,
                                    shuffle=False, collate_fn=self._collate_fn)

        remaining_epochs = self.epochs - start_epoch + 1
        total_steps = (len(dataloader) * remaining_epochs
                       // self.gradient_accumulation_steps)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=max(1, total_steps),
        )

        best_val_loss = float("inf")
        for epoch in range(start_epoch, self.epochs + 1):
            train_loss = self.train_epoch(dataloader, epoch)

            val_str = ""
            if val_loader:
                val_loss = self._validate(val_loader)
                val_str = f"  val_loss={val_loss:.4f}"
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    val_str += " *"

            print(f"Epoch {epoch}/{self.epochs}  train_loss={train_loss:.4f}{val_str}")

            ckpt_path = os.path.join(self.model_save_path, f"epoch_{epoch}.pth")
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'loss': train_loss,
            }, ckpt_path)

        self.model.save(self.model_save_path)
        print(f"Model saved to: {self.model_save_path}")

    def _collate_fn(self, batch):
        return {
            "query": [item["query"] for item in batch],
            "positive": [item["positive"] for item in batch],
        }

    def get_embedding_from_text(self, texts):
        embeddings = self.model.encode(texts, convert_to_tensor=True)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()


if __name__ == "__main__":
    trainer = EmbeddingTrainer()
    output = trainer.config.get("data.output_path")
    train_path = os.path.join(output, "bge_train.json")
    val_path = os.path.join(output, "bge_val.json")
    if not os.path.exists(train_path):
        train_path = os.path.join(output, "bge_training_data.json")
        val_path = None

    if os.path.exists(train_path):
        trainer.train(train_path, val_path)
    else:
        print(f"Training data not found: {train_path}")
        print("Please run dataset_builder.py first to generate training data.")
