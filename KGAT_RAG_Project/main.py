import os
import argparse
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, current_dir)

from utils.config_loader import ConfigLoader
from data_analysis.data_analyzer import KGDataAnalyzer
from rag_system.dataset_builder import TcmDiffRAGDatasetBuilder
from retrieval_model.bge_trainer import EmbeddingTrainer
from retrieval_model.faiss_retriever import FAISSRetriever
from retrieval_model.evaluator import RetrievalEvaluator
from llm_finetune.qwen_trainer import QwenTrainer

def run_data_analysis(config):
    print(f"\n{'='*50}\n阶段1: 数据分析\n{'='*50}")
    analyzer = KGDataAnalyzer(config.get("data.kgat_data_path"))
    analyzer.run_full_analysis()
    analyzer.save_results(os.path.join(config.get("data.output_path"), "data_analysis_result.json"))

def run_dataset_building(config):
    print(f"\n{'='*50}\n阶段2: 构建Tcm-Diff-RAG数据集\n{'='*50}")
    builder = TcmDiffRAGDatasetBuilder(config)
    builder.run()

def run_bge_training(config):
    print(f"\n{'='*50}\n阶段3: 训练嵌入模型 {config.get('embedding.model_name')}\n{'='*50}")
    trainer = EmbeddingTrainer(config)
    train_path = os.path.join(config.get("data.output_path"), "bge_train.json")
    val_path = os.path.join(config.get("data.output_path"), "bge_val.json")
    if not os.path.exists(train_path):
        train_path = os.path.join(config.get("data.output_path"), "bge_training_data.json")
        val_path = None

    if os.path.exists(train_path):
        trainer.train(train_path, val_path)
    else:
        print(f"训练数据不存在: {train_path}")

def run_faiss_indexing(config):
    print(f"\n{'='*50}\n阶段4: 构建FAISS向量索引\n{'='*50}")
    retriever = FAISSRetriever(config)
    retriever.load_model()

    herb_docs_path = os.path.join(config.get("data.output_path"), "herb_documents.json")
    if os.path.exists(herb_docs_path):
        retriever.build_index(herb_docs_path)
    else:
        print(f"药材文档不存在: {herb_docs_path}")

def run_evaluation(config):
    print(f"\n{'='*50}\n阶段5: 评估检索模型\n{'='*50}")

    retriever = FAISSRetriever(config)
    retriever.load_model()

    if not retriever.load_index():
        print("索引不存在，尝试构建...")
        herb_docs_path = os.path.join(config.get("data.output_path"), "herb_documents.json")
        if os.path.exists(herb_docs_path):
            retriever.build_index(herb_docs_path)
        else:
            print(f"药材文档不存在: {herb_docs_path}")
            return

    evaluator = RetrievalEvaluator(config)
    evaluator.evaluate_jsonl(retriever)
    evaluator.evaluate_kg(retriever)

def run_llm_training(config, freeze_llm=True, freeze_layers=8):
    print(f"\n{'='*50}\n阶段6: 训练Qwen LLM (freeze_llm={freeze_llm}, freeze_layers={freeze_layers})\n{'='*50}")
    trainer = QwenTrainer(config)
    train_data_path = os.path.join(config.get("data.output_path"), "symptom_herb_pairs.json")

    if os.path.exists(train_data_path):
        trainer.train(train_data_path, freeze_llm=freeze_llm, freeze_layers=freeze_layers)
    else:
        print(f"训练数据不存在: {train_data_path}")

def run_inference(config, query_text):
    print(f"\n{'='*50}\n阶段7: 推理\n{'='*50}")
    retriever = FAISSRetriever(config)
    retriever.load_model()

    if not retriever.load_index():
        print("索引不存在!")
        return

    print(f"查询: {query_text}")
    results = retriever.search(query_text, top_k=5)

    print("\n检索结果:")
    for i, result in enumerate(results):
        print(f"{i+1}. [{result['score']:.4f}] {result['triple_text']}")

def main():
    parser = argparse.ArgumentParser(description="KGAT-RAG项目主入口")
    parser.add_argument("--stage", type=str, default="all")
    parser.add_argument("--query", type=str, default="")
    parser.add_argument("--freeze_llm", action="store_true", default=False)
    parser.add_argument("--freeze_layers", type=int, default=8)

    args = parser.parse_args()

    config = ConfigLoader()
    os.makedirs(config.get("data.output_path"), exist_ok=True)

    if args.stage == "all":
        run_data_analysis(config)
        run_dataset_building(config)
        run_bge_training(config)
        run_faiss_indexing(config)
        run_evaluation(config)
        run_llm_training(config, freeze_llm=args.freeze_llm, freeze_layers=args.freeze_layers)
    elif args.stage == "analysis":
        run_data_analysis(config)
    elif args.stage == "dataset":
        run_dataset_building(config)
    elif args.stage == "bge_train":
        run_bge_training(config)
    elif args.stage == "faiss":
        run_faiss_indexing(config)
    elif args.stage == "evaluation":
        run_evaluation(config)
    elif args.stage == "llm_train":
        run_llm_training(config, freeze_llm=args.freeze_llm, freeze_layers=args.freeze_layers)
    elif args.stage == "inference":
        if args.query:
            run_inference(config, args.query)
        else:
            print("请提供查询文本: --query '患者症状...'")
    else:
        print(f"未知阶段: {args.stage}")


if __name__ == "__main__":
    main()
