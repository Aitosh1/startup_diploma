# scripts/09_icd10_normalization.py
"""
Нормализация медицинских сущностей к кодам ICD-10 с помощью 
multilingual-e5 + FAISS векторного поиска.
"""
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import faiss
from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent


# Встроенный словарь (расширить через полный ICD-10 JSON)
ICD10_SAMPLE = {
    "K22.0": "Ахалазия кардиальной части",
    "K22.1": "Язва пищевода",
    "K22.2": "Непроходимость пищевода",
    "K21.0": "Гастроэзофагеальный рефлюкс с эзофагитом",
    "K21.9": "Гастроэзофагеальный рефлюкс без эзофагита",
    "K25.0": "Острая язва желудка с кровотечением",
    "K92.1": "Мелена",
    "R13.0": "Дисфагия",
    "R11": "Тошнота и рвота",
    "J93.1": "Спонтанный пневмоторакс",
    "J98.2": "Интерстициальная эмфизема",
    "K92.0": "Кровавая рвота (гематемезис)",
    "T81.0": "Кровотечение и гематома, осложняющие процедуру",
}

# Синонимы и разговорные варианты для аугментации поиска
ICD10_SYNONYMS = {
    "K22.0": ["ахалазия", "ахалазия пищевода", "кардиоспазм", 
              "мегаэзофагус", "нарушение расслабления НПС"],
    "R13.0": ["дисфагия", "затруднение глотания", "нарушение глотания",
              "трудно глотать", "еда не проходит"],
    "J93.1": ["пневмоторакс", "воздух в грудной клетке", "спавшееся лёгкое"],
}

def load_full_icd10(icd10_json_path: str = None) -> Dict[str, str]:
    if icd10_json_path is None:
        icd10_json_path = str(ROOT_DIR / "data" / "icd10" / "icd10_full.json")
    if Path(icd10_json_path).exists():
        with open(icd10_json_path, encoding="utf-8") as f:
            return json.load(f)
    # fallback на встроенный словарь
    extended = dict(ICD10_SAMPLE)
    for code, synonyms in ICD10_SYNONYMS.items():
        for syn in synonyms:
            extended[f"{code}|{syn}"] = syn
    return extended

class ICD10Normalizer:
    def __init__(self,
                model_name: str = "intfloat/multilingual-e5-large",
                icd10_data: Dict[str, str] = None,
                index_path: str = None):
        self.model      = SentenceTransformer(model_name)
        if index_path is None:
            index_path = str(ROOT_DIR / "data" / "icd10")
        self.index_path = Path(index_path)
        self.codes = []
        self.descriptions = []
        self.index = None
        
        if icd10_data:
            self.icd10_data = icd10_data
        else:
            self.icd10_data = load_full_icd10()
    
    def build_index(self, force_rebuild: bool = False):
        """Строим или загружаем FAISS индекс."""
        index_file = self.index_path / "icd10.index"
        meta_file = self.index_path / "icd10_meta.pkl"
        
        if not force_rebuild and index_file.exists() and meta_file.exists():
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(str(index_file))
            with open(meta_file, "rb") as f:
                meta = pickle.load(f)
            self.codes = meta["codes"]
            self.descriptions = meta["descriptions"]
            print(f"Loaded index with {len(self.codes)} entries")
            return
        
        print("Building FAISS index...")
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self.codes = list(self.icd10_data.keys())
        self.descriptions = list(self.icd10_data.values())
        
        # Кодируем все описания с prefix для e5
        texts_to_encode = [f"passage: {desc}" for desc in self.descriptions]
        
        print(f"Encoding {len(texts_to_encode)} ICD-10 entries...")
        embeddings = self.model.encode(
            texts_to_encode,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings = embeddings.astype(np.float32)
        
        # Inner Product индекс (для нормализованных векторов = косинусное сходство)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        
        # Сохраняем
        faiss.write_index(self.index, str(index_file))
        with open(meta_file, "wb") as f:
            pickle.dump({"codes": self.codes, "descriptions": self.descriptions}, f)
        
        print(f"Index built and saved: {len(self.codes)} entries, dim={dimension}")
    
    def normalize(self, entity_text: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Нормализуем медицинскую сущность к ICD-10 коду.
        Возвращает: список (код, описание, score)
        """
        if self.index is None:
            self.build_index()
        
        # e5 требует prefix "query: " для запросов
        query_embedding = self.model.encode(
            [f"query: {entity_text}"],
            normalize_embeddings=True,
        ).astype(np.float32)
        
        scores, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.codes):
                code = self.codes[idx].split("|")[0]  # убираем суффикс синонима
                desc = self.descriptions[idx]
                results.append((code, desc, float(score)))
        
        return results
    
    def normalize_ner_output(self, ner_entities: List[Dict]) -> List[Dict]:
        """
        Нормализуем список NER сущностей из модели.
        ner_entities: [{"text": "ахалазия", "label": "DISEASE", ...}]
        """
        normalizable_labels = {"DISEASE", "SYMPTOM", "PROCEDURE"}
        
        enriched = []
        for entity in ner_entities:
            result = dict(entity)
            if entity.get("label") in normalizable_labels:
                matches = self.normalize(entity["text"], top_k=3)
                if matches:
                    best_code, best_desc, best_score = matches[0]
                    result["icd10_code"] = best_code
                    result["icd10_description"] = best_desc
                    result["icd10_confidence"] = best_score
                    result["icd10_alternatives"] = [
                        {"code": c, "desc": d, "score": s} 
                        for c, d, s in matches[1:]
                    ]
            enriched.append(result)
        
        return enriched

def demo():
    """Демонстрация нормализатора."""
    normalizer = ICD10Normalizer()
    normalizer.build_index()
    
    test_entities = [
        "ахалазия кардии",
        "дисфагия",
        "затруднение глотания",
        "пневмоторакс",
        "нарушение расслабления нижнего пищеводного сфинктера",
        "кровотечение из пищевода",
        "рефлюкс",
    ]
    
    print("\nICD-10 Normalization Results:")
    print("="*70)
    for entity in test_entities:
        results = normalizer.normalize(entity, top_k=3)
        print(f"\nQuery: '{entity}'")
        for rank, (code, desc, score) in enumerate(results, 1):
            print(f"  {rank}. [{code}] {desc} (score: {score:.3f})")

if __name__ == "__main__":
    demo()