# scripts/05_compare_ner_models.py
"""
Детальное сравнение RuBioRoBERTa vs XLM-RoBERTa-large на тестовых данных.
"""
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
import sys

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
device = 0 if torch.cuda.is_available() else -1

def load_model_pipeline(model_path: str, model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    ner_pipeline = pipeline(
        "ner", 
        model=model, 
        tokenizer=tokenizer, 
        aggregation_strategy="simple",
        device=device,  # GPU если есть
    )
    return ner_pipeline

def evaluate_model(ner_pipe, test_data: list, id2label: dict) -> dict:
    all_true, all_pred = [], []
    
    for sample in test_data:
        text = " ".join(sample["tokens"])
        true_labels = sample["labels"]
        
        # Получаем предсказания
        predictions = ner_pipe(text)
        
        # Конвертируем обратно в token-level BIO
        pred_bio = ["O"] * len(sample["tokens"])
        for pred in predictions:
            # Находим соответствующие токены по позиции
            entity_label = pred["entity_group"]
            start_word = len(text[:pred["start"]].split())
            end_word = len(text[:pred["end"]].split())
            
            for i in range(start_word, min(end_word + 1, len(pred_bio))):
                if i == start_word:
                    pred_bio[i] = f"B-{entity_label}"
                else:
                    pred_bio[i] = f"I-{entity_label}"
        
        all_true.append(true_labels)
        all_pred.append(pred_bio)
    
    return {
        "f1": f1_score(all_true, all_pred),
        "precision": precision_score(all_true, all_pred),
        "recall": recall_score(all_true, all_pred),
        "report": classification_report(all_true, all_pred),
    }

def main():
    data_dir = ROOT_DIR / "data" / "processed" / "ner"
    
    with open(data_dir / "test.json", encoding="utf-8") as f:
        test_data = json.load(f)
    with open(data_dir / "labels.json") as f:
        label_info = json.load(f)
    id2label = {int(k): v for k, v in label_info["id2label"].items()}
    
    models = {
        "RuBioRoBERTa": "models/ner_rubio/best_model",
        "XLM-RoBERTa-large": "models/ner_xlm/best_model",
    }
    
    comparison_results = {}
    
    for model_name, model_path in models.items():
        if not Path(model_path).exists():
            print(f"Skipping {model_name}: model not found at {model_path}")
            continue
        print(f"\nEvaluating {model_name}...")
        pipe = load_model_pipeline(model_path, model_name)
        results = evaluate_model(pipe, test_data[:200], id2label)  # 200 примеров для скорости
        comparison_results[model_name] = results
        print(f"\n{model_name} Results:")
        print(f"  F1:        {results['f1']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall:    {results['recall']:.4f}")
        print("\nDetailed Report:")
        print(results["report"])
    
    # Итоговое сравнение
    print("\n" + "="*70)
    print(f"{'Метрика':<20} {'RuBioRoBERTa':>20} {'XLM-RoBERTa-large':>20}")
    print("="*70)
    for metric in ["f1", "precision", "recall"]:
        rubio_val = comparison_results.get("RuBioRoBERTa", {}).get(metric, "N/A")
        xlm_val = comparison_results.get("XLM-RoBERTa-large", {}).get(metric, "N/A")
        rubio_str = f"{rubio_val:.4f}" if isinstance(rubio_val, float) else rubio_val
        xlm_str = f"{xlm_val:.4f}" if isinstance(xlm_val, float) else xlm_val
        print(f"{metric:<20} {rubio_str:>20} {xlm_str:>20}")
    print("="*70)
    
    # Сохраняем
    save_results = {k: {m: v for m, v in res.items() if m != "report"} 
                    for k, res in comparison_results.items()}
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "ner_comparison.json", "w") as f:
        json.dump(save_results, f, indent=2)

if __name__ == "__main__":
    main()