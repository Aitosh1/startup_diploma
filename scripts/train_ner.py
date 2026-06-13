# scripts/04_train_ner.py
"""
Fine-tuning двух моделей на медицинском NER.
Запуск: python scripts/04_train_ner.py --model rubio
        python scripts/04_train_ner.py --model xlm
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer, DataCollatorForTokenClassification
)
from seqeval.metrics import classification_report, f1_score

ROOT_DIR = Path(__file__).parent.parent

# ── конфиг моделей ──────────────────────────────────────────────
MODEL_CONFIGS = {
    "rubio": {
        "model_id": "sberbank-ai/RuBioRoBERTa",
        "output_dir": "models/ner_rubio",
        "learning_rate": 2e-5,
        "description": "RuBioRoBERTa",
    },
    "xlm": {
        "model_id": "xlm-roberta-large",
        "output_dir": "models/ner_xlm",
        "learning_rate": 1e-5,
        "description": "XLM-RoBERTa-large",
    },
}

class NERDataset(Dataset):
    def __init__(self, data: list, tokenizer, label2id: dict, max_length: int = 512):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.samples = data
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        tokens = sample["tokens"]
        labels = sample["labels"]
        
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        # Выравниваем метки с субтокенами (первый субтокен → метка, остальные → -100)
        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        prev_word_id = None
        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != prev_word_id:
                label_str = labels[word_id] if word_id < len(labels) else "O"
                aligned_labels.append(self.label2id.get(label_str, 0))
            else:
                aligned_labels.append(-100)  # не первый субтокен
            prev_word_id = word_id
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(aligned_labels),
        }

def compute_metrics_factory(id2label: dict):
    """Фабрика для передачи id2label в функцию метрик."""
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        true_labels, pred_labels = [], []
        for pred_seq, label_seq in zip(predictions, labels):
            true_seq, pred_seq_filtered = [], []
            for pred, label in zip(pred_seq, label_seq):
                if label != -100:
                    true_seq.append(id2label[label])
                    pred_seq_filtered.append(id2label[pred])
            true_labels.append(true_seq)
            pred_labels.append(pred_seq_filtered)
        
        f1 = f1_score(true_labels, pred_labels)
        report = classification_report(true_labels, pred_labels, output_dict=False)
        print(report)
        return {"f1": f1}
    return compute_metrics

def train_ner_model(model_key: str):
    config = MODEL_CONFIGS[model_key]
    data_dir = ROOT_DIR / "data" / "processed" / "ner"
    
    # Загрузка меток
    with open(data_dir / "labels.json") as f:
        label_info = json.load(f)
    label2id = label_info["label2id"]
    id2label = {int(k): v for k, v in label_info["id2label"].items()}
    
    # Загрузка данных
    with open(data_dir / "train.json", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(data_dir / "val.json", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(data_dir / "test.json", encoding="utf-8") as f:
        test_data = json.load(f)
    
    print(f"\n{'='*60}")
    print(f"Model: {config['description']}")
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print(f"{'='*60}\n")
    
    # Токенизатор и модель
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    model = AutoModelForTokenClassification.from_pretrained(
        config["model_id"],
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    
    # Датасеты
    train_dataset = NERDataset(train_data, tokenizer, label2id)
    val_dataset = NERDataset(val_data, tokenizer, label2id)
    test_dataset = NERDataset(test_data, tokenizer, label2id)
    
    # Аргументы обучения
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        num_train_epochs=5,
        per_device_train_batch_size=16 if model_key == "rubio" else 8,
        per_device_eval_batch_size=16 if model_key == "rubio" else 8,
        learning_rate=config["learning_rate"],
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=f"logs/{model_key}",
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )
    
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_factory(id2label),
    )
    
    print(f"Starting training for {model_key}...")
    trainer.train()
    
    # Тест
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    print(f"Test results: {test_results}")
    
    # Сохранение модели и результатов
    output_path = Path(config["output_dir"])
    trainer.save_model(str(output_path / "best_model"))
    tokenizer.save_pretrained(str(output_path / "best_model"))
    
    with open(output_path / "test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nModel saved to {output_path / 'best_model'}")
    return test_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rubio", "xlm", "both"], 
                        default="both", help="Какую модель обучать")
    args = parser.parse_args()
    
    results = {}
    if args.model in ("rubio", "both"):
        results["rubio"] = train_ner_model("rubio")
    if args.model in ("xlm", "both"):
        results["xlm"] = train_ner_model("xlm")
    
    if len(results) == 2:
        print("\n" + "="*60)
        print("СРАВНЕНИЕ МОДЕЛЕЙ:")
        for model_name, res in results.items():
            print(f"  {model_name}: F1 = {res.get('eval_f1', 'N/A'):.4f}")
        print("="*60)
    