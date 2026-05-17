import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

MODEL_PATH = "/home/chenyifeng/音乐/KGAT_RAG_Project/models/bge-m3"
QUERIES_PATH = "/home/chenyifeng/音乐/KGAT_RAG_Project/outputs/queries.json"
PAIRS_PATH = "/home/chenyifeng/音乐/KGAT_RAG_Project/outputs/symptom_herb_pairs.json"

model = SentenceTransformer(MODEL_PATH)

print("Loading herb vocabulary...")
with open(PAIRS_PATH) as f:
    pairs = json.load(f)
all_herbs = list(set().union(*[entry["herb_names"] for entry in pairs]))
print(f"Total unique herbs: {len(all_herbs)}")

herb_embeddings = model.encode(all_herbs, convert_to_tensor=True)

with open(QUERIES_PATH) as f:
    queries = json.load(f)

def evaluate_retrieval(queries, model, herb_names, herb_embs, k_values=[1,5,10,20]):
    results = {k: [] for k in k_values}
    mrr_list = []
    precisions = {k: [] for k in k_values}

    for q in tqdm(queries, desc="Evaluating"):
        symptom = q["symptom_names"][0]
        gold_herbs = set(q["ground_truth"])

        query_emb = model.encode(symptom, convert_to_tensor=True)
        scores = util.cos_sim(query_emb, herb_embs)[0]
        sorted_indices = scores.argsort(descending=True)

        for k in k_values:
            top_k_herbs = [herb_names[i] for i in sorted_indices[:k]]
            hit = len(set(top_k_herbs) & gold_herbs) > 0
            results[k].append(1.0 if hit else 0.0)
            precision = len(set(top_k_herbs) & gold_herbs) / k
            precisions[k].append(precision)

        for rank, idx in enumerate(sorted_indices):
            if herb_names[idx] in gold_herbs:
                mrr_list.append(1.0 / (rank + 1))
                break
        else:
            mrr_list.append(0.0)

    print("\n========== Evaluation Results ==========")
    for k in k_values:
        print(f"Recall@{k}: {np.mean(results[k]):.4f} +/- {np.std(results[k]):.4f}")
        print(f"Precision@{k}: {np.mean(precisions[k]):.4f} +/- {np.std(precisions[k]):.4f}")
    print(f"MRR: {np.mean(mrr_list):.4f} +/- {np.std(mrr_list):.4f}")
    print(f"Coverage: {np.mean([1.0 if len(set(q['ground_truth']) & set(all_herbs))>0 else 0.0 for q in queries]):.4f}")

    out_path = "/home/chenyifeng/音乐/KGAT_RAG_Project/outputs/symptom_herb_eval.json"
    with open(out_path, "w") as f:
        json.dump({
            "recall": {k: float(np.mean(results[k])) for k in k_values},
            "precision": {k: float(np.mean(precisions[k])) for k in k_values},
            "mrr": float(np.mean(mrr_list)),
        }, f, indent=2)
    print(f"Results saved to {out_path}")

evaluate_retrieval(queries, model, all_herbs, herb_embeddings)
