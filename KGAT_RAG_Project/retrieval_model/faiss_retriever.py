import os
import json
import faiss
import numpy as np
import torch
from utils.config_loader import ConfigLoader

class FAISSRetriever:

    def __init__(self, config: ConfigLoader = None):
        self.config = config if config else ConfigLoader()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.output_path = self.config.get("data.output_path")
        self.index_path = os.path.join(self.output_path, "faiss_index")

        self.model = None
        self.model_type = self.config.get("embedding.model_type", "sentence_transformers")
        self.index = None
        self.id_to_item = {}

    def load_model(self, model_path=None):
        if model_path is None:
            model_path = self.config.get("data.model_path")

        model_name = self.config.get("embedding.model_name", "BAAI/bge-m3")

        print(f"Loading model from: {model_path}")

        from sentence_transformers import SentenceTransformer

        if os.path.exists(model_path):
            self.model = SentenceTransformer(model_path)
            print(f"Loaded fine-tuned model from: {model_path}")
        else:
            print(f"Model path not found, using pre-trained model: {model_name}")
            self.model = SentenceTransformer(model_name)

        self.model = self.model.to(self.device)
        print("Model loaded successfully!")

    def get_embedding(self, texts, batch_size=256):
        if self.model_type == "sentence_transformers":
            max_len = self.config.get("training.max_length", 256)
            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i + batch_size]
                features = self.model.tokenizer(
                    chunk,
                    max_length=max_len,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                )
                features = {k: v.to(self.device) for k, v in features.items()}
                with torch.no_grad():
                    output = self.model(features)
                all_embeddings.append(output["sentence_embedding"].cpu())
            embeddings = torch.cat(all_embeddings, dim=0)
        else:
            with torch.no_grad():
                encoding = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**encoding)
                embeddings = outputs.last_hidden_state[:, 0, :]

        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()

    def build_index(self, data_path):
        print("Building FAISS index...")

        with open(data_path, 'r', encoding='utf-8') as f:
            rag_data = json.load(f)

        texts = [item.get("search_text", item.get("description", item["triple_text"]))
                 for item in rag_data]

        print(f"Encoding {len(texts)} documents...")
        embeddings = self.get_embedding(texts)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.id_to_item = {str(i): item for i, item in enumerate(rag_data)}

        os.makedirs(self.index_path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.index_path, "index.faiss"))

        with open(os.path.join(self.index_path, "id_to_item.json"), 'w', encoding='utf-8') as f:
            json.dump(self.id_to_item, f, ensure_ascii=False, indent=2)

        print(f"Index built: {self.index.ntotal} vectors, saved to {self.index_path}")

    def load_index(self):
        index_file = os.path.join(self.index_path, "index.faiss")
        id_map_file = os.path.join(self.index_path, "id_to_item.json")

        if os.path.exists(index_file):
            self.index = faiss.read_index(index_file)
            print(f"Loaded index: {self.index.ntotal} vectors")
        else:
            print(f"Index file not found: {index_file}")
            return False

        if os.path.exists(id_map_file):
            with open(id_map_file, 'r', encoding='utf-8') as f:
                self.id_to_item = json.load(f)
            print(f"Loaded {len(self.id_to_item)} item mappings")

        return True

    def search(self, query, top_k=10):
        if self.index is None:
            print("Index not loaded!")
            return []

        query_embedding = self.get_embedding([query])
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0 and idx < len(self.id_to_item):
                item = self.id_to_item[str(idx)]
                results.append({
                    "score": float(scores[0][i]),
                    **item
                })

        return results

    def batch_search(self, queries, top_k=10):
        if self.index is None:
            print("Index not loaded!")
            return []

        query_embeddings = self.get_embedding(queries)
        scores, indices = self.index.search(query_embeddings, top_k)

        all_results = []
        for i in range(len(queries)):
            results = []
            for j, idx in enumerate(indices[i]):
                if idx >= 0 and idx < len(self.id_to_item):
                    item = self.id_to_item[str(idx)]
                    results.append({
                        "score": float(scores[i][j]),
                        **item
                    })
            all_results.append(results)

        return all_results


if __name__ == "__main__":
    retriever = FAISSRetriever()
    retriever.load_model()

    rag_data_path = os.path.join(retriever.output_path, "rag_triples.json")
    if os.path.exists(rag_data_path):
        retriever.build_index(rag_data_path)
    else:
        print(f"RAG数据文件不存在: {rag_data_path}")
        exit()

    query = "患者出现头晕，应该用什么中药治疗？"
    results = retriever.search(query, top_k=5)

    print(f"\n查询: {query}")
    print("检索结果:")
    for i, result in enumerate(results):
        print(f"{i+1}. [{result['score']:.4f}] {result['triple_text']}")
