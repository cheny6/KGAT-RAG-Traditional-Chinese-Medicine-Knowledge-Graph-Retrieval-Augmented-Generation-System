# -*- coding: utf-8 -*-
"""
Qwen大语言模型冻结训练模块
功能：支持冻结/解冻大语言模型进行微调
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm
from utils.config_loader import ConfigLoader

class QwenDataset(Dataset):
    """Qwen训练数据集"""
    
    def __init__(self, data_path, tokenizer, max_length=1024):
        """
        Args:
            data_path: 训练数据路径
            tokenizer: 预训练tokenizer
            max_length: 最大序列长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 设置pad token（如果不存在）
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Loaded {len(self.data)} training samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 构建prompt
        prompt = f"""患者症状：{item['symptom_text']}
请根据中医知识，给出适合的中药治疗方案：
"""
        
        # 构建response
        response = f"针对{'、'.join(item['symptom_names'])}，推荐使用{'、'.join(item['herb_names'])}等中药进行治疗。"
        
        # 组合成完整文本
        text = prompt + response + self.tokenizer.eos_token
        
        # 编码
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": encoding["input_ids"].flatten()  # 自监督训练，labels=input_ids
        }

class QwenTrainer:
    """Qwen模型训练器"""
    
    def __init__(self, config: ConfigLoader = None):
        """初始化训练器
        
        Args:
            config: 配置加载器实例
        """
        self.config = config if config else ConfigLoader()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # 配置参数
        self.batch_size = self.config.get("training.batch_size", 8)
        self.epochs = self.config.get("training.epochs", 3)
        self.learning_rate = self.config.get("training.learning_rate", 1e-5)
        self.freeze_llm = self.config.get("training.freeze_llm", True)
        self.freeze_layers = self.config.get("training.freeze_layers", 8)
        
        # 模型路径
        self.output_path = self.config.get("data.output_path")
        self.model_save_path = os.path.join(self.output_path, "qwen_tcm")
        
        # 初始化模型
        self.model = None
        self.tokenizer = None
        self.optimizer = None
    
    def _init_model(self, model_name="Qwen/Qwen-7B-Chat"):
        """初始化Qwen模型
        
        Args:
            model_name: 预训练模型名称
        """
        print(f"Initializing Qwen model: {model_name}")
        
        # 配置4-bit量化
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        # 设置pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Model initialized successfully!")
    
    def freeze_model(self, freeze_llm=None, freeze_layers=None):
        """冻结模型参数
        
        Args:
            freeze_llm: 是否冻结整个LLM
            freeze_layers: 冻结前N层
        """
        if freeze_llm is None:
            freeze_llm = self.freeze_llm
        if freeze_layers is None:
            freeze_layers = self.freeze_layers
        
        print(f"\nFreeze configuration: freeze_llm={freeze_llm}, freeze_layers={freeze_layers}")
        
        if freeze_llm:
            # 冻结整个模型
            for param in self.model.parameters():
                param.requires_grad = False
            
            print("✓ Entire model frozen")
        else:
            # 只冻结前N层
            num_layers = len(self.model.transformer.h)
            print(f"Model has {num_layers} transformer layers")
            
            for i, layer in enumerate(self.model.transformer.h):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                    print(f"✓ Layer {i} frozen")
                else:
                    print(f"✓ Layer {i} trainable")
            
            # 冻结embedding层
            for param in self.model.transformer.wte.parameters():
                param.requires_grad = False
            print("✓ Embedding layer frozen")
    
    def train_epoch(self, dataloader):
        """训练一个epoch
        
        Args:
            dataloader: 数据加载器
        
        Returns:
            avg_loss: 平均损失
        """
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(dataloader, desc="Training"):
            # 移动数据到设备
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # 前向传播
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        return avg_loss
    
    def train(self, train_data_path, freeze_llm=None, freeze_layers=None):
        """训练模型
        
        Args:
            train_data_path: 训练数据路径
            freeze_llm: 是否冻结LLM
            freeze_layers: 冻结层数
        """
        print("=" * 60)
        print("Qwen LLM 训练")
        print("=" * 60)
        
        # 初始化模型
        self._init_model()
        
        # 冻结配置
        self.freeze_model(freeze_llm, freeze_layers)
        
        # 获取可训练参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        print(f"\nTrainable parameters: {sum(p.numel() for p in trainable_params):,}")
        
        # 初始化优化器
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.learning_rate)
        
        # 创建数据集和数据加载器
        dataset = QwenDataset(train_data_path, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # 训练循环
        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            
            avg_loss = self.train_epoch(dataloader)
            
            print(f"Average loss: {avg_loss:.4f}")
            
            # 保存检查点
            checkpoint_path = os.path.join(self.model_save_path, f"epoch_{epoch + 1}.pth")
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'loss': avg_loss
            }, checkpoint_path)
        
        # 保存最终模型
        self.model.save_pretrained(self.model_save_path)
        self.tokenizer.save_pretrained(self.model_save_path)
        
        print(f"\n✓ 模型训练完成！")
        print(f"✓ 模型保存到: {self.model_save_path}")
    
    def generate(self, prompt, max_new_tokens=200):
        """生成回答
        
        Args:
            prompt: 输入提示
            max_new_tokens: 最大生成token数
        
        Returns:
            response: 生成的回答
        """
        self.model.eval()
        
        with torch.no_grad():
            encoding = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            outputs = self.model.generate(
                **encoding,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
        # 提取回答部分
        if "给出适合的中药治疗方案：" in response:
            response = response.split("给出适合的中药治疗方案：")[1].strip()
        
        return response


if __name__ == "__main__":
    # 训练入口
    trainer = QwenTrainer()
    train_data_path = os.path.join(
        trainer.output_path,
        "symptom_herb_pairs.json"
    )
    
    if os.path.exists(train_data_path):
        # 测试不同冻结策略
        freeze_strategies = [
            (True, 0),   # 完全冻结
            (False, 6),  # 冻结前6层
            (False, 8),  # 冻结前8层
            (False, 12)  # 冻结前12层
        ]
        
        for freeze_llm, freeze_layers in freeze_strategies:
            print(f"\n" + "="*60)
            print(f"Training with freeze_llm={freeze_llm}, freeze_layers={freeze_layers}")
            print("="*60)
            
            # 创建新的训练器实例
            trainer = QwenTrainer()
            trainer.model_save_path = os.path.join(
                trainer.output_path,
                f"qwen_tcm_freeze_{freeze_llm}_layers_{freeze_layers}"
            )
            trainer.train(train_data_path, freeze_llm=freeze_llm, freeze_layers=freeze_layers)
    else:
        print(f"训练数据文件不存在: {train_data_path}")
        print("请先运行 dataset_builder.py 生成训练数据")