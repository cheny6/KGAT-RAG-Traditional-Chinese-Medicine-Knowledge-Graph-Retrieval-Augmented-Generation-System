# KGAT-RAG 中医知识图谱检索增强生成系统

基于 KGAT 草药知识图谱的中医领域 RAG 系统，包含知识图谱数据分析、对比学习嵌入模型训练（BGE-M3）、FAISS 向量检索、Qwen LLM 微调和多指标评估。

## 项目结构

```
KGAT_RAG_Project/
├── configs/
│   └── config.yaml                  # 中心配置文件
├── data_analysis/
│   └── data_analyzer.py             # KG 数据统计分析与可视化
├── rag_system/
│   └── dataset_builder.py           # KG 三元组 → RAG/对比学习数据集
├── retrieval_model/
│   ├── bge_trainer.py               # BGE-M3 对比学习训练器
│   ├── faiss_retriever.py           # FAISS 向量检索引擎
│   └── evaluator.py                 # Recall/Precision/MRR 评估
├── llm_finetune/
│   └── qwen_trainer.py              # Qwen LLM 冻结/解冻微调
├── utils/
│   └── config_loader.py             # YAML 配置加载器
├── models/
│   └── bge-m3/                      # BGE-M3 模型权重（本地）
├── outputs/                         # 输出目录（自动生成）
│   ├── bge_training_data.json       # 对比学习训练数据
│   ├── rag_triples.json             # RAG 三元组文档
│   ├── symptom_herb_pairs.json      # 症状-草药配对数据
│   ├── queries.json                 # 评估查询集
│   ├── tcm_embedding_model/         # 微调后的嵌入模型
│   ├── data_analysis_result.json    # 数据分析报告
│   └── evaluation_results.json      # 评估指标
├── main.py                          # 流水线主入口
├── hyperparameter_search.py         # 超参数随机搜索
└── README.md
```

## 数据概览

KGAT 草药知识图谱（`KGAT_herb_kg/`）：

| 类别     | 数量   |
| -------- | ------ |
| 实体     | 8,967  |
| 关系类型 | 15     |
| 三元组   | 14,568 |

关系类型包括：主治、功能、归经、药性、药味、用量、贮藏、炮制等。

## 环境依赖

```bash
pip install torch transformers sentence-transformers
pip install faiss-cpu                    # 或 faiss-gpu
pip install numpy pandas scikit-learn
pip install tqdm pyyaml matplotlib
```

## 配置说明

编辑 `configs/config.yaml`：

```yaml
data:
  kgat_data_path: "/path/to/KGAT_herb_kg"
  output_path: "/path/to/KGAT_RAG_Project/outputs"
  model_path: "/path/to/KGAT_RAG_Project/models/bge-m3"

embedding:
  model_name: "BAAI/bge-m3"

training:
  batch_size: 16
  epochs: 5
  learning_rate: 0.00003
  temperature: 0.1          # 对比学习温度系数
  num_negatives: 7          # 每个样本的显式负样本数
  gradient_accumulation_steps: 2
  warmup_steps: 200
  max_grad_norm: 1.0
```

## 流水线运行

### 完整流程

```bash
python main.py --stage all
```

### 分阶段运行

```bash
# 1. 数据分析
python main.py --stage analysis

# 2. 构建 RAG + 对比学习数据集
python main.py --stage dataset

# 3. 训练 BGE-M3 对比学习嵌入模型
python main.py --stage bge_train

# 4. 构建 FAISS 向量索引
python main.py --stage faiss

# 5. 评估检索模型
python main.py --stage evaluation

# 6. 微调 Qwen LLM（冻结模式）
python main.py --stage llm_train --freeze_llm --freeze_layers 8

# 7. 推理
python main.py --stage inference --query "患者出现头晕，应该用什么中药治疗？"
```

## 对比学习训练

BGE-M3 使用 InfoNCE（对比学习）损失在中医知识图谱三元组上进行微调：

- **查询**：多样化自然语言问题（7 种模板随机选择），如 `"紫苏梗的用量是什么？"`
- **正样本**：对应的答案陈述，如 `"紫苏梗的用量是5～10g"`
- **负样本**：每个正样本配 7 个负样本（50% 同药材不同属性的硬负样本 + 50% 随机负样本）
- **损失函数**：温度缩放的 CrossEntropyLoss，同时使用显式负样本和 batch 内负样本

### 超参数搜索

```bash
# 快速试探（20 次试验，5000 条数据，每 trial 2 epoch）
python hyperparameter_search.py

# 充分搜索
python hyperparameter_search.py --n_trials 50 --n_samples 8000 --n_epochs 3

# 用全部数据精细搜索
python hyperparameter_search.py --n_trials 30 --n_samples 14000 --n_epochs 2
```

搜索空间覆盖 temperature、learning_rate、num_negatives、batch_size、max_grad_norm 等关键参数，结果保存到 `outputs/hyperparameter_search_results.json`。

## 评估指标

| 指标        | 说明                                     |
| ----------- | ---------------------------------------- |
| Recall@k    | 前 k 个结果中命中真实答案的比例          |
| Precision@k | 前 k 个结果中正确结果的比例              |
| MRR         | 平均倒数排名（第一个正确答案的排名倒数） |
| Coverage    | 测试集中至少被检索到一次的真实答案比例   |

k 值默认为 [1, 5, 10, 20]。

## 对比实验

```bash
# 不同冻结层数
python main.py --stage llm_train --freeze_llm --freeze_layers 4
python main.py --stage llm_train --freeze_llm --freeze_layers 8
python main.py --stage llm_train --freeze_llm --freeze_layers 12

# 冻结 vs 解冻
python main.py --stage llm_train --freeze_llm
python main.py --stage llm_train --freeze_layers 6
```

## 输出文件

| 文件                                           | 说明                                         |
| ---------------------------------------------- | -------------------------------------------- |
| `outputs/data_analysis_result.json`          | 数据分析结果                                 |
| `outputs/entity_length_dist.png`             | 实体名称长度分布                             |
| `outputs/relation_dist.png`                  | 关系类型分布                                 |
| `outputs/similarity_matrix.png`              | 实体相似度热力图                             |
| `outputs/entity_clustering.png`              | 实体聚类图                                   |
| `outputs/rag_triples.json`                   | RAG 三元组数据集                             |
| `outputs/bge_training_data.json`             | 对比学习训练数据（query/positive/negatives） |
| `outputs/symptom_herb_pairs.json`            | 症状-草药配对数据                            |
| `outputs/queries.json`                       | 评估查询集                                   |
| `outputs/tcm_embedding_model/`               | 微调后的 BGE-M3 模型                         |
| `outputs/evaluation_results.json`            | 检索评估结果                                 |
| `outputs/hyperparameter_search_results.json` | 超参数搜索结果                               |

## 注意事项

1. 首次运行需下载 BGE-M3 预训练模型，或提前放置到 `models/bge-m3/`
2. 训练 Qwen 需要 GPU（建议显存 >= 16GB）
3. 嵌入模型训练支持 CPU，但 GPU 可显著加速
4. 按顺序执行：先 dataset → bge_train → faiss → evaluation
5. 超参数搜索
