# scripts/10_train_note_generation.py
"""
Fine-tuning Qwen2.5-7B для генерации структурированных клинических заметок.
Вход: диалог врач-пациент (текст)
Выход: 7-секционная клиническая заметка
"""
import json
from pathlib import Path
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer

ROOT_DIR = Path(__file__).parent.parent

# ── Конфиг ──────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = str(ROOT_DIR / "models" / "qwen_note_gen")
MAX_SEQ_LENGTH = 2048

NOTE_SECTIONS = [
    "chief_complaint",
    "history_of_present_illness", 
    "physical_examination",
    "assessment",
    "plan",
    "patient_education",
    "follow_up",
]

SYSTEM_PROMPT = """Ты медицинский ассистент, специализирующийся на составлении клинических заметок.
По диалогу врача и пациента составь структурированную клиническую заметку на русском языке.
Заметка должна содержать 7 разделов строго в формате JSON."""

def format_training_example(sample: dict) -> str:
    """Форматирование примера для SFT."""
    # Формируем диалог
    dialogue_text = ""
    for turn in sample.get("turns", []):
        role = turn.get("role", turn.get("speaker", ""))
        text = turn.get("text", "")
        dialogue_text += f"{role}: {text}\n"
    
    # Формируем заметку
    note = sample.get("structured_note", {})
    note_json = json.dumps(note, ensure_ascii=False, indent=2)
    
    # Форматируем в Qwen Instruct формат
    formatted = f"""<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
Диалог:
{dialogue_text.strip()}<|im_end|>
<|im_start|>assistant
{note_json}<|im_end|>"""
    
    return formatted

def load_all_training_data() -> list:
    """Загружаем все доступные диалоги."""
    all_data = []
    
    # 1) Синтетические диалоги из протоколов
    synthetic_path = ROOT_DIR / "data" / "synthetic" / "dialogs_ru.json"
    if synthetic_path.exists():
        with open(synthetic_path, encoding="utf-8") as f:
            synthetic = json.load(f)
        all_data.extend(synthetic)
        print(f"Synthetic dialogs: {len(synthetic)}")
    
    # 2) Переведённые MTS-Dialog
    for split in ["train", "validation"]:
        mts_path = ROOT_DIR / "data" / "processed" / "mts_dialog_ru" / f"{split}.json"
        if mts_path.exists():
            with open(mts_path, encoding="utf-8") as f:
                mts_data = json.load(f)
            # Адаптируем формат MTS-Dialog к нашему
            for item in mts_data:
                adapted = {
                    "turns": [
                        {"role": "Врач", "text": item.get("dialogue_ru", "")[:500]}
                    ],
                    "structured_note": {
                        "chief_complaint": item.get("section_header", ""),
                        "history_of_present_illness": item.get("note_ru", ""),
                        "physical_examination": "",
                        "assessment": "",
                        "plan": "",
                        "patient_education": "",
                        "follow_up": "",
                    }
                }
                all_data.append(adapted)
            print(f"MTS-Dialog {split}: {len(mts_data)}")
    
    return all_data

def train_note_generator():
    training_data = load_all_training_data()
    print(f"\nTotal training examples: {len(training_data)}")
    
    # Форматируем
    formatted_texts = [format_training_example(s) for s in training_data]
    
    # Разбивка train/val (90/10)
    split_idx = int(len(formatted_texts) * 0.9)
    train_texts = formatted_texts[:split_idx]
    val_texts = formatted_texts[split_idx:]
    
    train_dataset = Dataset.from_dict({"text": train_texts})
    val_dataset = Dataset.from_dict({"text": val_texts})
    
    # 4-bit квантизация для эффективного обучения
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    # Загрузка модели
    print("Loading Qwen2.5-7B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    
    # LoRA конфиг для Qwen
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        load_best_model_at_end=True,
        report_to="none",
        warmup_ratio=0.05,
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
    )
    
    print("Starting Note Generation fine-tuning...")
    trainer.train()
    
    # Сохраняем
    model.save_pretrained(f"{OUTPUT_DIR}/lora_adapters")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/lora_adapters")
    print(f"Saved to {OUTPUT_DIR}/lora_adapters")

if __name__ == "__main__":
    train_note_generator()