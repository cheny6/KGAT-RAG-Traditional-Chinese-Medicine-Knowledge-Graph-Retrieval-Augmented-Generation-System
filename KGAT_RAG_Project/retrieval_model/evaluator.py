import os
import json
import numpy as np
from utils.config_loader import ConfigLoader

class RetrievalEvaluator:

    def __init__(self, config: ConfigLoader = None):
        self.config = config if config else ConfigLoader()
        self.output_path = self.config.get("data.output_path")
        self.k_values = self.config.get("evaluation.k_values", [1, 5, 10, 20])

    def load_queries(self, query_path=None):
        if query_path is None:
            query_path = os.path.join(self.output_path, "queries.json")
        with open(query_path, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        print(f"Loaded {len(queries)} queries")
        return queries

    def recall_at_k(self, retrieved_items, ground_truth, k):
        retrieved = set([item["head_entity"]["name"] for item in retrieved_items[:k]])
        truth = set(ground_truth)
        if len(truth) == 0:
            return 0.0
        return len(retrieved & truth) / len(truth)

    def precision_at_k(self, retrieved_items, ground_truth, k):
        retrieved = [item["head_entity"]["name"] for item in retrieved_items[:k]]
        truth = set(ground_truth)
        if len(retrieved) == 0:
            return 0.0
        return sum(1 for item in retrieved if item in truth) / len(retrieved)

    def mrr(self, retrieved_items, ground_truth):
        truth = set(ground_truth)
        for rank, item in enumerate(retrieved_items, start=1):
            if item["head_entity"]["name"] in truth:
                return 1.0 / rank
        return 0.0

    def coverage(self, all_retrieved_items, all_ground_truth):
        all_retrieved = set()
        all_truth = set()
        for retrieved, truth in zip(all_retrieved_items, all_ground_truth):
            for item in retrieved:
                all_retrieved.add(item["head_entity"]["name"])
            all_truth.update(truth)
        if len(all_truth) == 0:
            return 0.0
        return len(all_retrieved & all_truth) / len(all_truth)

    def evaluate(self, retriever, queries=None):
        print("=" * 50)
        print("检索模型评估")
        print("=" * 50)

        if queries is None:
            queries = self.load_queries()

        if len(queries) == 0:
            print("No queries to evaluate!")
            return {}

        print(f"Evaluating {len(queries)} queries...")

        all_results = []
        all_ground_truth = []

        for query in queries:
            search_query = query["symptom_names"][0]
            results = retriever.search(search_query, top_k=max(self.k_values))
            all_results.append(results)
            all_ground_truth.append(query["ground_truth"])

        metrics = {}

        for k in self.k_values:
            recalls = [self.recall_at_k(results, truth, k)
                       for results, truth in zip(all_results, all_ground_truth)]
            metrics[f"recall@{k}"] = {
                "mean": float(np.mean(recalls)),
                "std": float(np.std(recalls)),
            }
            print(f"Recall@{k}: {metrics[f'recall@{k}']['mean']:.4f}"
                  f" +/- {metrics[f'recall@{k}']['std']:.4f}")

        for k in self.k_values:
            precisions = [self.precision_at_k(results, truth, k)
                          for results, truth in zip(all_results, all_ground_truth)]
            metrics[f"precision@{k}"] = {
                "mean": float(np.mean(precisions)),
                "std": float(np.std(precisions)),
            }
            print(f"Precision@{k}: {metrics[f'precision@{k}']['mean']:.4f}"
                  f" +/- {metrics[f'precision@{k}']['std']:.4f}")

        mrrs = [self.mrr(results, truth)
                for results, truth in zip(all_results, all_ground_truth)]
        metrics["mrr"] = {
            "mean": float(np.mean(mrrs)),
            "std": float(np.std(mrrs)),
        }
        print(f"MRR: {metrics['mrr']['mean']:.4f} +/- {metrics['mrr']['std']:.4f}")

        cov = self.coverage(all_results, all_ground_truth)
        metrics["coverage"] = float(cov)
        print(f"Coverage: {cov:.4f}")

        output_file = os.path.join(self.output_path, "evaluation_results.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        print(f"结果已保存: {output_file}")
        return metrics

    def evaluate_jsonl(self, retriever, jsonl_path=None):
        print("=" * 50)
        print("JSONL GT 评估")
        print("=" * 50)

        if jsonl_path is None:
            jsonl_path = "/home/chenyifeng/音乐/补充/tcm/test.jsonl"

        with open(jsonl_path) as f:
            jsonl_data = [json.loads(line) for line in f]

        queries = self.load_queries()
        if len(queries) != len(jsonl_data):
            print(f"Warning: queries({len(queries)}) != jsonl({len(jsonl_data)})")

        for i, (q, jl) in enumerate(zip(queries, jsonl_data)):
            q["ground_truth"] = jl["answers"]

        gt_sizes = [len(q["ground_truth"]) for q in queries]
        print(f"GT 平均: {sum(gt_sizes)/len(gt_sizes):.1f} 味药/症状, 总计: {sum(gt_sizes)} 对")

        return self.evaluate(retriever, queries)

    def evaluate_full(self, retriever, queries=None):
        print("=" * 50)
        print("全量 GT 评估")
        print("=" * 50)

        if queries is None:
            queries = self.load_queries()

        pairs_path = os.path.join(self.output_path, "symptom_herb_pairs.json")
        with open(pairs_path) as f:
            all_pairs = json.load(f)
        full_gt = {}
        for p in all_pairs:
            sym = p["symptom_text"]
            if sym not in full_gt:
                full_gt[sym] = set()
            full_gt[sym].update(p["herb_names"])

        for q in queries:
            sym = q["symptom_names"][0]
            q["ground_truth"] = list(full_gt.get(sym, set()))

        gt_sizes = [len(q["ground_truth"]) for q in queries]
        print(f"GT 平均: {sum(gt_sizes)/len(gt_sizes):.1f} 味药/症状, 总计: {sum(gt_sizes)} 对")

        return self.evaluate(retriever, queries)

    def evaluate_kg(self, retriever, queries=None):
        print("=" * 50)
        print("KG 验证评估")
        print("=" * 50)

        if queries is None:
            queries = self.load_queries()

        pairs_path = os.path.join(self.output_path, "symptom_herb_pairs.json")
        with open(pairs_path) as f:
            all_pairs = json.load(f)
        symptom_to_herbs = {}
        for p in all_pairs:
            sym = p["symptom_text"]
            if sym not in symptom_to_herbs:
                symptom_to_herbs[sym] = set()
            symptom_to_herbs[sym].update(p["herb_names"])

        print(f"Evaluating {len(queries)} queries...")

        all_results = []
        total_hits = 0
        total_retrieved = 0

        for query in queries:
            search_query = query["symptom_names"][0]
            valid_herbs = symptom_to_herbs.get(search_query, set())
            results = retriever.search(search_query, top_k=max(self.k_values))
            all_results.append(results)
            retrieved_herbs = [r["head_entity"]["name"] for r in results]
            hits = [h for h in retrieved_herbs if h in valid_herbs]
            total_hits += len(hits)
            total_retrieved += len(retrieved_herbs)

        metrics = {}
        for k in self.k_values:
            scores = []
            for results, query in zip(all_results, queries):
                valid_herbs = symptom_to_herbs.get(query["symptom_names"][0], set())
                retrieved = [r["head_entity"]["name"] for r in results[:k]]
                hits = len([h for h in retrieved if h in valid_herbs])
                scores.append(hits / k if k > 0 else 0)
            metrics[f"hit_rate@{k}"] = float(np.mean(scores))
            print(f"HitRate@{k}: {metrics[f'hit_rate@{k}']:.4f}")

        covered = 0
        for results, query in zip(all_results, queries):
            valid_herbs = symptom_to_herbs.get(query["symptom_names"][0], set())
            retrieved = [r["head_entity"]["name"] for r in results]
            if any(h in valid_herbs for h in retrieved):
                covered += 1
        metrics["coverage"] = covered / len(queries) if queries else 0
        print(f"Coverage: {metrics['coverage']:.4f}")
        print(f"Total hits / retrieved: {total_hits} / {total_retrieved}")

        return metrics

    def compare_models(self, retrievers, retriever_names, queries=None):
        print("=" * 50)
        print("模型性能比较")
        print("=" * 50)

        if queries is None:
            queries = self.load_queries()

        comparison = {}
        for retriever, name in zip(retrievers, retriever_names):
            print(f"\nEvaluating {name}...")
            metrics = self.evaluate(retriever, queries.copy())
            comparison[name] = metrics

        output_file = os.path.join(self.output_path, "model_comparison.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)

        print(f"比较结果已保存: {output_file}")
        return comparison


if __name__ == "__main__":
    from faiss_retriever import FAISSRetriever

    evaluator = RetrievalEvaluator()
    retriever = FAISSRetriever()
    retriever.load_model()

    if not retriever.load_index():
        herb_path = os.path.join(retriever.output_path, "herb_documents.json")
        if os.path.exists(herb_path):
            retriever.build_index(herb_path)
        else:
            print(f"索引文档不存在: {herb_path}")
            exit()

    evaluator.evaluate_full(retriever)
    evaluator.evaluate_kg(retriever)
