import os
import sys
import json
import random
import gc
import math
import argparse
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


class SearchDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    return {
        "query": [item["query"] for item in batch],
        "positive": [item["positive"] for item in batch],
        "negative": [item.get("negative", []) for item in batch],
    }


def load_and_split_data(data_path, n_samples=None, val_ratio=0.15, seed=42):
    with open(data_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    n_total = len(all_data)
    if n_samples is not None and n_samples < n_total:
        rng = random.Random(seed)
        all_data = rng.sample(all_data, n_samples)
        n_total = n_samples

    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val

    rng = random.Random(seed)
    indices = list(range(n_total))
    rng.shuffle(indices)

    train_data = [all_data[i] for i in indices[:n_train]]
    val_data = [all_data[i] for i in indices[n_train:]]

    print(f"Data split: {n_train} train / {n_val} val (total {n_total})")
    return train_data, val_data


def compute_val_metrics(model, val_loader, temperature, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_pos_sim = 0.0
    total_neg_sim = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            queries = batch["query"]
            positives = batch["positive"]
            negatives_list = batch["negative"]

            has_negatives = (negatives_list and len(negatives_list) > 0
                             and len(negatives_list[0]) > 0)

            q_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(queries).items()}
            p_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(positives).items()}

            q_emb = model(q_inputs)["sentence_embedding"]
            p_emb = model(p_inputs)["sentence_embedding"]
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=1)
            p_emb = torch.nn.functional.normalize(p_emb, p=2, dim=1)

            bs = q_emb.size(0)

            if has_negatives:
                all_neg_texts = []
                for negs in negatives_list:
                    all_neg_texts.extend(negs)

                neg_chunk_size = 16
                neg_chunks = []
                for i in range(0, len(all_neg_texts), neg_chunk_size):
                    chunk_texts = all_neg_texts[i:i + neg_chunk_size]
                    chunk_inputs = {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(chunk_texts).items()}
                    chunk_emb = model(chunk_inputs)["sentence_embedding"]
                    neg_chunks.append(chunk_emb)

                n_emb = torch.cat(neg_chunks, dim=0)
                n_emb = torch.nn.functional.normalize(n_emb, p=2, dim=1)

                candidates = torch.cat([p_emb, n_emb], dim=0)
                sim = torch.matmul(q_emb, candidates.t()) / temperature
                labels = torch.arange(bs, device=device)
                loss = loss_fn(sim, labels)

                pos_sim = (q_emb * p_emb).sum(dim=1).mean().item()
                neg_sim = (q_emb.unsqueeze(1) * n_emb.unsqueeze(0)).sum(dim=2).mean().item()
            else:
                sim = torch.matmul(q_emb, p_emb.t()) / temperature
                labels = torch.arange(bs, device=device)
                loss = loss_fn(sim, labels)

                pos_sim = sim.diag().mean().item()
                neg_mask = ~torch.eye(bs, dtype=bool, device=device)
                neg_sim = sim[neg_mask].mean().item()

            total_loss += loss.item()
            total_pos_sim += pos_sim
            total_neg_sim += neg_sim
            n_batches += 1

    return {
        "val_loss": total_loss / n_batches,
        "val_pos_sim": total_pos_sim / n_batches,
        "val_neg_sim": total_neg_sim / n_batches,
    }


def train_one_trial(trial_config, train_data, val_data, device):
    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup

    model_path = os.path.join(PROJECT_ROOT, "models", "bge-m3")
    model = SentenceTransformer(model_path, device=device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=trial_config["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        SearchDataset(train_data),
        batch_size=trial_config["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        SearchDataset(val_data),
        batch_size=trial_config["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    total_steps = (len(train_loader) // trial_config.get("gradient_accumulation_steps", 2)
                   * trial_config["n_epochs"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=trial_config.get("warmup_steps", 100),
        num_training_steps=max(1, total_steps),
    )

    grad_accum = trial_config.get("gradient_accumulation_steps", 2)
    max_grad_norm = trial_config.get("max_grad_norm", 1.0)
    temperature = trial_config["temperature"]

    best_val_loss = float("inf")
    train_losses = []

    for epoch in range(1, trial_config["n_epochs"] + 1):
        model.train()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):
            queries = batch["query"]
            positives = batch["positive"]
            negatives_list = batch["negative"]

            has_negatives = (negatives_list and len(negatives_list) > 0
                             and len(negatives_list[0]) > 0)

            q_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(queries).items()}
            q_emb = model(q_inputs)["sentence_embedding"]
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=1)

            p_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(positives).items()}
            p_emb = model(p_inputs)["sentence_embedding"]
            p_emb = torch.nn.functional.normalize(p_emb, p=2, dim=1)

            bs = q_emb.size(0)

            if has_negatives:
                all_neg_texts = []
                for negs in negatives_list:
                    all_neg_texts.extend(negs)

                neg_chunk_size = trial_config.get("neg_encoding_batch_size", 16)
                neg_chunks = []
                for i in range(0, len(all_neg_texts), neg_chunk_size):
                    chunk_texts = all_neg_texts[i:i + neg_chunk_size]
                    chunk_inputs = {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in model.tokenize(chunk_texts).items()}
                    chunk_emb = model(chunk_inputs)["sentence_embedding"]
                    neg_chunks.append(chunk_emb)

                n_emb = torch.cat(neg_chunks, dim=0)
                n_emb = torch.nn.functional.normalize(n_emb, p=2, dim=1)

                candidates = torch.cat([p_emb, n_emb], dim=0)
                sim = torch.matmul(q_emb, candidates.t()) / temperature
                labels = torch.arange(bs, device=device)
            else:
                sim = torch.matmul(q_emb, p_emb.t()) / temperature
                labels = torch.arange(bs, device=device)

            loss = loss_fn(sim, labels)
            loss = loss / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * grad_accum

        remaining = (step + 1) % grad_accum
        if remaining != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        val_metrics = compute_val_metrics(model, val_loader, temperature, device)
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "train_losses": train_losses,
        "best_val_loss": best_val_loss,
        "final_val_loss": val_metrics["val_loss"],
        "val_pos_sim": val_metrics["val_pos_sim"],
        "val_neg_sim": val_metrics["val_neg_sim"],
        "pos_neg_gap": val_metrics["val_pos_sim"] - val_metrics["val_neg_sim"],
    }


def sample_config(trial_id, search_space):
    rng = random.Random(trial_id * 12345 + hash(str(datetime.now())))

    return {
        "temperature": round(rng.uniform(*search_space["temperature"]), 3),
        "learning_rate": round(
            10 ** rng.uniform(math.log10(search_space["learning_rate"][0]),
                              math.log10(search_space["learning_rate"][1])), 8
        ),
        "num_negatives": rng.choice(search_space["num_negatives"]),
        "batch_size": rng.choice(search_space["batch_size"]),
        "max_grad_norm": round(rng.uniform(*search_space["max_grad_norm"]), 1),
        "warmup_steps": rng.choice(search_space["warmup_steps"]),
        "gradient_accumulation_steps": rng.choice(search_space["gradient_accumulation_steps"]),
        "n_epochs": search_space.get("n_epochs", 2),
    }


def run_search(data_path, n_trials=20, n_samples=5000, n_epochs=2,
               output_path=None, model_device=None):
    device = model_device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Trials: {n_trials}, Subset: {n_samples}, Epochs/trial: {n_epochs}")

    search_space = {
        "temperature": (0.03, 0.25),
        "learning_rate": (5e-6, 1e-4),
        "num_negatives": [3, 5, 7, 10, 12],
        "batch_size": [8, 12, 16, 24],
        "max_grad_norm": (0.3, 3.0),
        "warmup_steps": [50, 100, 150, 200],
        "gradient_accumulation_steps": [1, 2, 4],
        "n_epochs": n_epochs,
    }

    train_data, val_data = load_and_split_data(data_path, n_samples=n_samples)

    results = []
    best_score = float("inf")
    best_config = None

    print(f"\n{'='*70}")
    print(f"{'Trial':<6} {'Temp':<8} {'LR':<10} {'Neg':<5} {'BS':<4} "
          f"{'GNorm':<6} {'ValLoss':<10} {'Gap':<8} {'Status'}")
    print(f"{'='*70}")

    for trial_id in range(n_trials):
        config = sample_config(trial_id, search_space)
        n_neg_actual = min(config["num_negatives"],
                           len(train_data[0].get("negative", [])))

        for item in train_data:
            if len(item.get("negative", [])) > n_neg_actual:
                item["negative"] = item["negative"][:n_neg_actual]
        for item in val_data:
            if len(item.get("negative", [])) > n_neg_actual:
                item["negative"] = item["negative"][:n_neg_actual]

        try:
            metrics = train_one_trial(config, train_data, val_data, device)
        except torch.cuda.OutOfMemoryError:
            print(f"{trial_id:<6} {config['temperature']:<8.3f} {config['learning_rate']:<10.2e} "
                  f"{n_neg_actual:<5} {config['batch_size']:<4} {config['max_grad_norm']:<6.1f} "
                  f"{'OOM':<10} {'-':<8} SKIP")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            print(f"{trial_id:<6} {config['temperature']:<8.3f} {config['learning_rate']:<10.2e} "
                  f"{n_neg_actual:<5} {config['batch_size']:<4} {config['max_grad_norm']:<6.1f} "
                  f"{'ERR':<10} {'-':<8} {str(e)[:30]}")
            continue

        result = {
            "trial_id": trial_id,
            "config": config,
            "n_negatives_used": n_neg_actual,
            "metrics": {k: round(v, 6) if isinstance(v, float) else v
                        for k, v in metrics.items()},
        }
        results.append(result)

        score = metrics["final_val_loss"]
        is_best = score < best_score
        if is_best:
            best_score = score
            best_config = config

        status = "*** BEST ***" if is_best else ""
        print(f"{trial_id:<6} {config['temperature']:<8.3f} {config['learning_rate']:<10.2e} "
              f"{n_neg_actual:<5} {config['batch_size']:<4} {config['max_grad_norm']:<6.1f} "
              f"{score:<10.4f} {metrics['pos_neg_gap']:<8.4f} {status}")

    results.sort(key=lambda r: r["metrics"]["final_val_loss"])

    print(f"\n{'='*70}")
    print("TOP-5 CONFIGURATIONS")
    print(f"{'='*70}")
    for i, r in enumerate(results[:5]):
        c = r["config"]
        m = r["metrics"]
        print(f"  #{i+1}  "
              f"temp={c['temperature']:.3f}  "
              f"lr={c['learning_rate']:.2e}  "
              f"neg={r['n_negatives_used']}  "
              f"bs={c['batch_size']}  "
              f"gnorm={c['max_grad_norm']:.1f}  "
              f"warmup={c['warmup_steps']}  "
              f"val_loss={m['final_val_loss']:.4f}  "
              f"gap={m['pos_neg_gap']:.4f}")

    if output_path is None:
        output_path = os.path.join(PROJECT_ROOT, "outputs", "hyperparameter_search_results.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "search_space": {k: str(v) if not isinstance(v, list) else v
                             for k, v in search_space.items()},
            "n_trials": n_trials,
            "n_samples": n_samples,
            "n_epochs": n_epochs,
            "timestamp": datetime.now().isoformat(),
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved: {output_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BGE-M3 对比学习超参数搜索")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--n_epochs", type=int, default=2)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    data_path = os.path.join(PROJECT_ROOT, "outputs", "bge_training_data.json")
    if not os.path.exists(data_path):
        print(f"训练数据未找到: {data_path}")
        print("请先运行 rag_system/dataset_builder.py 生成数据")
        sys.exit(1)

    results = run_search(
        data_path=data_path,
        n_trials=args.n_trials,
        n_samples=args.n_samples,
        n_epochs=args.n_epochs,
        output_path=args.output,
        model_device=args.device,
    )
