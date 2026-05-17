import os
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

font = None
try:
    font = FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-microhei.ttc', size=12)
except:
    try:
        font = FontProperties(fname='/usr/share/fonts/truetype/simhei/simhei.ttf', size=12)
    except:
        font = None

class KGDataAnalyzer:
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.entity_mapping = {}  
        self.entity_id_to_name = {}
        self.relation_mapping = {} 
        self.relation_id_to_name = {}  
        self.triples = [] 
        self.stats = {}
    
    def load_data(self):
        print("[1/3] Loading entity mapping...")
        self._load_entity_mapping()
        
        print("[2/3] Loading relation mapping...")
        self._load_relation_mapping()
        
        print("[3/3] Loading triples...")
        self._load_triples()
        
        print(f"✓ Data loading completed! Entities: {len(self.entity_mapping)}, Relations: {len(self.relation_mapping)}, Triples: {len(self.triples)}")
    
    def _load_entity_mapping(self):
        filepath = os.path.join(self.data_path, "entitymapping.txt")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    name, eid = parts[0], int(parts[1])
                    self.entity_mapping[name] = eid
                    self.entity_id_to_name[eid] = name
    
    def _load_relation_mapping(self):
        filepath = os.path.join(self.data_path, "relationmapping.txt")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    name, rid = parts[0], int(parts[1])
                    self.relation_mapping[name] = rid
                    self.relation_id_to_name[rid] = name
    
    def _load_triples(self):
        filepath = os.path.join(self.data_path, "kg_final_one_hop.txt")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    self.triples.append((int(parts[0]), int(parts[1]), int(parts[2])))
    
    def analyze_length_distribution(self):
        entity_names = list(self.entity_mapping.keys())
        lengths = [len(name) for name in entity_names]
        length_counts = Counter(lengths)
        plt.figure(figsize=(12, 6))
        plt.hist(lengths, bins=range(1, max(lengths)+2), edgecolor='black')
        plt.title('Entity Length Distribution')
        plt.xlabel('Length (characters)')
        plt.ylabel('Count')
        plt.grid(axis='y', alpha=0.75)
        plt.savefig(os.path.join('/home/chenyifeng/音乐/KGAT_RAG_Project/outputs', 'entity_length_dist.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.stats['length_distribution'] = {
            'total_entities': len(entity_names),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'mean_length': float(np.mean(lengths)),
            'std_length': float(np.std(lengths)),
            'length_counts': dict(length_counts)
        }
        
        return self.stats['length_distribution']
    
    def analyze_entity_distribution(self):
        relation_counts = Counter([t[1] for t in self.triples])
        
        print(f"总实体数: {len(self.entity_mapping)}")
        print(f"总关系类型: {len(self.relation_mapping)}")
        print(f"总三元组数: {len(self.triples)}")
        print("\n各关系类型三元组分布:")
        
        stats_list = []
        for rid, count in sorted(relation_counts.items(), key=lambda x: -x[1]):
            name = self.relation_id_to_name.get(rid, f"未知关系_{rid}")
            stats_list.append({"relation_name": name, "relation_id": rid, "triple_count": count})
            print(f"  {name} (ID:{rid}): {count} 个三元组")

        names = [item['relation_name'] for item in stats_list]
        counts = [item['triple_count'] for item in stats_list]
        
        plt.figure(figsize=(14, 6))
        plt.bar(range(len(names)), counts, tick_label=names)
        plt.title('Relation Distribution')
        plt.xlabel('Relation Type')
        plt.ylabel('Triple Count')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.75)
        plt.savefig(os.path.join('/home/chenyifeng/音乐/KGAT_RAG_Project/outputs', 'relation_dist.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.stats['entity_distribution'] = stats_list
        return stats_list
    
    def calculate_entity_similarity(self, sample_size=200):
        entity_names = list(self.entity_mapping.keys())
        if sample_size < len(entity_names):
            np.random.seed(42)
            sample_indices = np.random.choice(len(entity_names), sample_size, replace=False)
            sample_names = [entity_names[i] for i in sample_indices]
        else:
            sample_names = entity_names

        vectorizer = CountVectorizer(token_pattern=r'[\u4e00-\u9fa5]+')
        X = vectorizer.fit_transform(sample_names)
        similarity_matrix = cosine_similarity(X)
        flat_sim = similarity_matrix.flatten()
        flat_sim = flat_sim[flat_sim < 1.0]
        max_sim = 0
        max_pair = ("", "")
        for i in range(len(sample_names)):
            for j in range(i + 1, len(sample_names)):
                if similarity_matrix[i, j] > max_sim:
                    max_sim = similarity_matrix[i, j]
                    max_pair = (sample_names[i], sample_names[j])
        plt.figure(figsize=(10, 8))
        plt.imshow(similarity_matrix, cmap='viridis', interpolation='nearest')
        plt.title('Entity Similarity Matrix')
        plt.colorbar(label='余弦相似度')
        plt.savefig(os.path.join('/home/chenyifeng/音乐/KGAT_RAG_Project/outputs', 'similarity_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        self.stats['entity_similarity'] = {
            'mean_similarity': float(np.mean(flat_sim)),
            'max_similarity': float(np.max(flat_sim)),
            'min_similarity': float(np.min(flat_sim)),
            'std_similarity': float(np.std(flat_sim)),
            'most_similar_pair': max_pair,
            'sample_size': sample_size,
            'similarity_matrix_shape': similarity_matrix.shape
        }
        
        return self.stats['entity_similarity']
    
    def cluster_entities(self, n_clusters=10, sample_size=200):
        entity_names = list(self.entity_mapping.keys())
        if sample_size < len(entity_names):
            np.random.seed(42)
            sample_indices = np.random.choice(len(entity_names), sample_size, replace=False)
            sample_names = [entity_names[i] for i in sample_indices]
        else:
            sample_names = entity_names
        vectorizer = CountVectorizer(token_pattern=r'[\u4e00-\u9fa5]+')
        X = vectorizer.fit_transform(sample_names).toarray()
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(X)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        cluster_counts = Counter(labels)
        print("\n各簇实体数量分布:")
        for cluster_id, count in sorted(cluster_counts.items()):
            print(f"  簇{cluster_id}: {count} 个实体")

        print("\n各簇代表性实体:")
        cluster_entities = {i: [] for i in range(n_clusters)}
        for name, label in zip(sample_names, labels):
            cluster_entities[label].append(name)
        
        for cluster_id, entities in cluster_entities.items():
            sample_entities = entities[:5]
            print(f"  簇{cluster_id}: {', '.join(sample_entities)}")

        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.7)
        plt.title('Entity Clustering (PCA)')
        plt.legend(handles=scatter.legend_elements()[0], labels=[f'Cluster {i}' for i in range(n_clusters)])
        plt.savefig(os.path.join('/home/chenyifeng/音乐/KGAT_RAG_Project/outputs', 'entity_clustering.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.stats['entity_clustering'] = {
            'n_clusters': n_clusters,
            'sample_size': sample_size,
            'cluster_counts': dict(cluster_counts),
            'cluster_entities': cluster_entities,
            'explained_variance': float(pca.explained_variance_ratio_.sum())
        }
        
        return self.stats['entity_clustering']
    
    def analyze_triple_patterns(self):
        """分析三元组模式特征"""
        print("\n=== 三元组模式分析 ===")
        
        # 统计头实体分布
        head_counts = Counter([t[0] for t in self.triples])
        tail_counts = Counter([t[2] for t in self.triples])
        
        # 计算平均度数
        avg_head_degree = np.mean(list(head_counts.values()))
        avg_tail_degree = np.mean(list(tail_counts.values()))
        top_heads = head_counts.most_common(10)
        top_tails = tail_counts.most_common(10)
        
        print("\n高频头实体(度数):")
        for eid, cnt in top_heads:
            name = self.entity_id_to_name.get(eid, f"ID_{eid}")
            print(f"  {name}: {cnt}")
        
        print("\n高频尾实体(度数):")
        for eid, cnt in top_tails:
            name = self.entity_id_to_name.get(eid, f"ID_{eid}")
            print(f"  {name}: {cnt}")
        
        self.stats['triple_patterns'] = {
            'avg_head_degree': float(avg_head_degree),
            'avg_tail_degree': float(avg_tail_degree),
            'max_head_degree': max(head_counts.values()),
            'max_tail_degree': max(tail_counts.values()),
            'top_heads': [(eid, cnt) for eid, cnt in top_heads],
            'top_tails': [(eid, cnt) for eid, cnt in top_tails]
        }
        
        return self.stats['triple_patterns']
    
    def analyze_train_test_split(self):
        """分析训练/测试数据划分"""
        print("\n=== 训练/测试数据划分分析 ===")
        
        train_data = []
        test_data = []
        
        # 加载训练数据
        train_path = os.path.join(self.data_path, "train.txt")
        if os.path.exists(train_path):
            with open(train_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        symptoms = [int(x) for x in parts[0].split()]
                        herbs = [int(x) for x in parts[1].split()]
                        train_data.append((symptoms, herbs))
        
        # 加载测试数据
        test_path = os.path.join(self.data_path, "test.txt")
        if os.path.exists(test_path):
            with open(test_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        symptoms = [int(x) for x in parts[0].split()]
                        herbs = [int(x) for x in parts[1].split()]
                        test_data.append((symptoms, herbs))
        
        print(f"训练样本数: {len(train_data)}")
        print(f"测试样本数: {len(test_data)}")
        
        # 统计症状-草药分布
        all_symptoms = []
        all_herbs = []
        for symptoms, herbs in train_data + test_data:
            all_symptoms.extend(symptoms)
            all_herbs.extend(herbs)
        
        print(f"涉及症状数: {len(set(all_symptoms))}")
        print(f"涉及草药数: {len(set(all_herbs))}")
        
        # 统计平均每个样本的症状数和草药数
        avg_sym_per_sample = np.mean([len(s) for s, _ in train_data + test_data])
        avg_herb_per_sample = np.mean([len(h) for _, h in train_data + test_data])
        
        print(f"平均每个样本症状数: {avg_sym_per_sample:.2f}")
        print(f"平均每个样本草药数: {avg_herb_per_sample:.2f}")
        
        self.stats['train_test_split'] = {
            'train_samples': len(train_data),
            'test_samples': len(test_data),
            'total_symptoms': len(set(all_symptoms)),
            'total_herbs': len(set(all_herbs)),
            'avg_symptoms_per_sample': float(avg_sym_per_sample),
            'avg_herbs_per_sample': float(avg_herb_per_sample)
        }
        
        return self.stats['train_test_split']
    
    def run_full_analysis(self):
        """运行完整数据分析流程"""
        print("=" * 60)
        print("KGAT草药知识图谱数据分析")
        print("=" * 60)
        
        self.load_data()
        self.analyze_length_distribution()
        self.analyze_entity_distribution()
        self.calculate_entity_similarity()
        self.cluster_entities()
        self.analyze_triple_patterns()
        self.analyze_train_test_split()
        
        return self.stats
    
    def _convert_to_serializable(self, obj):
        """递归转换对象为可序列化类型"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {self._convert_to_serializable(k): self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    def save_results(self, output_path):
        """保存分析结果到JSON文件"""
        # 移除无法序列化的内容并转换类型
        stats_copy = self.stats.copy()
        if 'entity_clustering' in stats_copy:
            stats_copy['entity_clustering'] = {
                k: v for k, v in stats_copy['entity_clustering'].items() 
                if k != 'cluster_entities'
            }
        
        # 转换所有numpy类型为原生Python类型
        stats_copy = self._convert_to_serializable(stats_copy)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats_copy, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 分析结果已保存到: {output_path}")


if __name__ == "__main__":
    # 数据分析入口
    analyzer = KGDataAnalyzer("/home/chenyifeng/音乐/KGAT_herb_kg")
    stats = analyzer.run_full_analysis()
    analyzer.save_results("/home/chenyifeng/音乐/KGAT_RAG_Project/outputs/data_analysis_result.json")
    
    print("\n" + "=" * 60)
    print("数据分析完成!")
    print("=" * 60)