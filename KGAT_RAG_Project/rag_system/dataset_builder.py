import os
import json
from tqdm import tqdm
from utils.config_loader import ConfigLoader

class TcmDiffRAGDatasetBuilder:
    
    def __init__(self, config: ConfigLoader = None):
        self.config = config if config else ConfigLoader()
        self.kgat_path = self.config.get("data.kgat_data_path")
        self.output_path = self.config.get("data.output_path")
        
        # 数据存储
        self.entity_mapping = {}
        self.entity_id_to_name = {}
        self.relation_mapping = {}
        self.relation_id_to_name = {}
        self.triples = []
        
    def load_kgat_data(self):
        print("Loading KGAT entity mapping...")
        with open(os.path.join(self.kgat_path, "entitymapping.txt"), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    name, eid = parts[0], int(parts[1])
                    self.entity_mapping[name] = eid
                    self.entity_id_to_name[eid] = name
        
        print(f"Loaded {len(self.entity_mapping)} entities")
        
        print("Loading KGAT relation mapping...")
        with open(os.path.join(self.kgat_path, "relationmapping.txt"), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    name, rid = parts[0], int(parts[1])
                    self.relation_mapping[name] = rid
                    self.relation_id_to_name[rid] = name
        
        print(f"Loaded {len(self.relation_mapping)} relations")
        
        print("Loading KGAT triples...")
        with open(os.path.join(self.kgat_path, "kg_final_one_hop.txt"), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    self.triples.append((int(parts[0]), int(parts[1]), int(parts[2])))
        
        print(f"Loaded {len(self.triples)} triples")
    
    def build_rag_dataset(self):
        print("\nBuilding RAG dataset...")
        
        rag_data = []
        for head_id, rel_id, tail_id in tqdm(self.triples, desc="Processing triples"):
            head_name = self.entity_id_to_name.get(head_id, f"ENTITY_{head_id}")
            rel_name = self.relation_id_to_name.get(rel_id, f"RELATION_{rel_id}")
            tail_name = self.entity_id_to_name.get(tail_id, f"ENTITY_{tail_id}")
            
            triple_text = f"({head_name}, {rel_name}, {tail_name})"

            search_text = f"{head_name}的{rel_name}是{tail_name}"

            description = f"{head_name}具有{rel_name}的{tail_name}"

            rag_item = {
                "id": f"triple_{head_id}_{rel_id}_{tail_id}",
                "head_entity": {
                    "id": head_id,
                    "name": head_name
                },
                "relation": {
                    "id": rel_id,
                    "name": rel_name
                },
                "tail_entity": {
                    "id": tail_id,
                    "name": tail_name
                },
                "triple_text": triple_text,
                "search_text": search_text,
                "description": description,
                "source": "KGAT_herb_kg"
            }
            
            rag_data.append(rag_item)
        
        print(f"Built {len(rag_data)} RAG items")
        return rag_data
    
    def build_symptom_herb_dataset(self):
        print("\nBuilding symptom-herb dataset...")
        
        symptom_herb_data = []
        
        train_path = os.path.join(self.kgat_path, "train.txt")
        test_path = os.path.join(self.kgat_path, "test.txt")
        
        for data_path, data_type in [(train_path, "train"), (test_path, "test")]:
            if os.path.exists(data_path):
                with open(data_path, 'r', encoding='utf-8') as f:
                    for idx, line in enumerate(f):
                        parts = line.strip().split('\t')
                        if len(parts) == 2:
                            symptom_ids = [int(x) for x in parts[0].split()]
                            herb_ids = [int(x) for x in parts[1].split()]
                            
                            symptom_names = [self.entity_id_to_name.get(sid, f"SYM_{sid}") for sid in symptom_ids]
                            herb_names = [self.entity_id_to_name.get(hid, f"HERB_{hid}") for hid in herb_ids]
                            
                            item = {
                                "id": f"{data_type}_{idx}",
                                "type": data_type,
                                "symptom_ids": symptom_ids,
                                "symptom_names": symptom_names,
                                "herb_ids": herb_ids,
                                "herb_names": herb_names,
                                "symptom_text": "; ".join(symptom_names),
                                "herb_text": "; ".join(herb_names)
                            }
                            
                            symptom_herb_data.append(item)
        
        print(f"Built {len(symptom_herb_data)} symptom-herb pairs")
        return symptom_herb_data
    
    def build_query_dataset(self):
        print("\nBuilding query dataset...")
        
        query_data = []
        
        test_path = os.path.join(self.kgat_path, "test.txt")
        if os.path.exists(test_path):
            with open(test_path, 'r', encoding='utf-8') as f:
                for idx, line in enumerate(f):
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        symptom_ids = [int(x) for x in parts[0].split()]
                        herb_ids = [int(x) for x in parts[1].split()]
                        
                        symptom_names = [self.entity_id_to_name.get(sid, f"SYM_{sid}") for sid in symptom_ids]
                        herb_names = [self.entity_id_to_name.get(hid, f"HERB_{hid}") for hid in herb_ids]
                        
                        query_text = f"患者出现{'、'.join(symptom_names)}，应该用什么中药治疗？"
                        
                        item = {
                            "id": f"query_{idx}",
                            "symptom_ids": symptom_ids,
                            "symptom_names": symptom_names,
                            "herb_ids": herb_ids,
                            "herb_names": herb_names,
                            "query_text": query_text,
                            "ground_truth": herb_names
                        }
                        
                        query_data.append(item)
        
        print(f"Built {len(query_data)} queries")
        return query_data
    
    def build_herb_documents(self, rag_data, symptom_herb_data=None):
        from collections import defaultdict

        print("\nBuilding herb-symptom pair documents for indexing...")

        pairs = set()
        herb_info = {}

        for item in rag_data:
            h = item["head_entity"]["name"]
            herb_info[h] = item["head_entity"]["id"]
            for tail in [item["tail_entity"]["name"]]:
                pass

        if symptom_herb_data:
            for pair in symptom_herb_data:
                for herb in pair["herb_names"]:
                    for sym in pair["symptom_names"]:
                        pairs.add((herb, sym))
                    if herb not in herb_info:
                        herb_info[herb] = -1

        templates = [
            "{herb}可用于治疗{symptom}",
            "{herb}主治{symptom}",
            "{herb}能够改善{symptom}",
            "{herb}对{symptom}有治疗作用",
        ]

        import random
        random.seed(42)
        docs = []
        for herb, symptom in tqdm(sorted(pairs), desc="Building pair docs"):
            template = random.choice(templates)
            text = template.format(herb=herb, symptom=symptom)
            docs.append({
                "id": f"pair_{herb}_{symptom}",
                "search_text": text,
                "head_entity": {
                    "id": herb_info.get(herb, -1),
                    "name": herb,
                },
                "relation": {"id": -1, "name": "主治"},
                "tail_entity": {"id": -1, "name": symptom},
                "triple_text": text,
                "description": text,
                "source": "KGAT_symptom_herb_pairs",
            })

        print(f"Built {len(docs)} herb-symptom pair documents")
        return docs

    def save_dataset(self, data, filename):
        output_file = os.path.join(self.output_path, filename)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved to {output_file}")
    
    def run(self):
        print("=" * 60)
        print("Tcm-Diff-RAG 数据集构建")
        print("=" * 60)
        
        self.load_kgat_data()
        
        rag_data = self.build_rag_dataset()
        self.save_dataset(rag_data, "rag_triples.json")

        symptom_herb_data = self.build_symptom_herb_dataset()
        self.save_dataset(symptom_herb_data, "symptom_herb_pairs.json")

        herb_docs = self.build_herb_documents(rag_data, symptom_herb_data)
        self.save_dataset(herb_docs, "herb_documents.json")
        
        query_data = self.build_query_dataset()
        self.save_dataset(query_data, "queries.json")
        
        train_dataset = self.build_bge_training_data(rag_data, symptom_herb_data)
        if isinstance(train_dataset, dict):
            self.save_dataset(train_dataset["train"], "bge_train.json")
            self.save_dataset(train_dataset["val"], "bge_val.json")
            self.save_dataset(train_dataset["test"], "bge_test.json")
        else:
            self.save_dataset(train_dataset, "bge_training_data.json")
        
        print("\n" + "=" * 60)
        print("数据集构建完成!")
        print("=" * 60)
    
    def build_bge_training_data(self, rag_data, symptom_herb_data=None):
        import random
        random.seed(42)

        print("\nBuilding BGE-M3 training data (in-batch negatives, herb-doc positives)...")

        all_pairs = []
        for pair in symptom_herb_data or []:
            stext = pair["symptom_text"]
            dtype = pair.get("type", "train")
            for herb in pair["herb_names"]:
                all_pairs.append((stext, herb, dtype))

        if not all_pairs:
            print("Warning: No valid pairs, falling back to triple-based data")
            return self._build_triple_training_data(rag_data)

        single_pairs = [(s, h, t) for s, h, t in all_pairs if ";" not in s]
        print(f"  Single-symptom pairs: {len(single_pairs)} / {len(all_pairs)} total")

        train_pairs = [(s, h) for s, h, t in single_pairs if t == "train"]
        test_pairs = [(s, h) for s, h, t in single_pairs if t == "test"]

        random.shuffle(train_pairs)
        n_val = max(1, int(len(train_pairs) * 0.1))
        val_pairs = train_pairs[:n_val]
        train_pairs = train_pairs[n_val:]

        pos_templates = [
            "{herb}可用于治疗{symptom}",
            "{herb}主治{symptom}",
            "{herb}能够改善{symptom}",
            "{herb}对{symptom}有治疗作用",
        ]

        def pairs_to_samples(pairs):
            samples = []
            for symptom, herb in pairs:
                tpl = random.choice(pos_templates)
                positive = tpl.format(herb=herb, symptom=symptom)
                samples.append({"query": symptom, "positive": positive})
            return samples

        result = {
            "train": pairs_to_samples(train_pairs),
            "val": pairs_to_samples(val_pairs),
            "test": pairs_to_samples(test_pairs),
        }
        print(f"  Train: {len(result['train'])}  Val: {len(result['val'])}  Test: {len(result['test'])}")
        return result

    def _build_triple_training_data(self, rag_data):
        import random
        random.seed(42)

        pos_templates = [
            "{head}的{rel}是{tail}",
            "{head}这味药的{rel}为{tail}",
        ]
        training_data = []
        for item in rag_data:
            head = item["head_entity"]["name"]
            rel = item["relation"]["name"]
            tail = item["tail_entity"]["name"]
            q_template = random.choice([
                "{head}的{rel}是什么？",
                "请问{head}的{rel}是什么？",
            ])
            query = q_template.format(head=head, rel=rel)
            p_template = random.choice(pos_templates)
            positive = p_template.format(head=head, rel=rel, tail=tail)
            training_data.append({"query": query, "positive": positive})

        return {"train": training_data, "val": [], "test": []}


if __name__ == "__main__":
    builder = TcmDiffRAGDatasetBuilder()
    builder.run()