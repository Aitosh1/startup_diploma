# scripts/07_train_whisper_lora.py
"""
Fine-tuning Whisper large-v3 с LoRA на русском/казахском медицинском аудио.
"""
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_from_disk, DatasetDict
from transformers import (
    WhisperProcessor, WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
    WhisperFeatureExtractor, WhisperTokenizer
)
from peft import LoraConfig, get_peft_model, TaskType
import evaluate

from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent

# ── конфиг ──────────────────────────────────────────────────────
WHISPER_MODEL = "openai/whisper-large-v3"
OUTPUT_DIR = str(ROOT_DIR / "models" / "whisper_lora_ru_kz")
LANGUAGE = "ru"  # основной язык для обучения
TASK = "transcribe"
MAX_AUDIO_LENGTH = 30  # секунд
SAMPLING_RATE = 16000

LORA_CONFIG = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "v_proj", "k_proj", "out_proj", 
                    "fc1", "fc2"],
    lora_dropout=0.05,
    bias="none",
)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int
    
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
        # Обрабатываем входные фичи (mel-спектрограммы)
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        
        # Обрабатываем метки (транскрипции)
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        
        # -100 заменяет padding в labels
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        
        # Убираем decoder_start_token из labels если он там есть
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        
        batch["labels"] = labels
        return batch

def prepare_dataset(batch, processor, max_length=MAX_AUDIO_LENGTH):
    """Конвертация аудио в mel-спектрограммы и токенизация текста."""
    audio = batch["audio"]
    
    # Обрезаем/паддируем до max_length
    max_samples = max_length * SAMPLING_RATE
    audio_array = audio["array"][:max_samples]
    
    batch["input_features"] = processor.feature_extractor(
        audio_array,
        sampling_rate=SAMPLING_RATE,
        return_tensors="np",
    ).input_features[0]
    
    batch["labels"] = processor.tokenizer(
        batch["sentence"],
        return_tensors="np",
    ).input_ids[0]
    
    return batch

def compute_metrics_factory(processor):
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")
    
    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        
        # Заменяем -100 → pad_token_id для декодирования
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        
        return {"wer": wer, "cer": cer}
    
    return compute_metrics

def train_whisper():
    data_dir = ROOT_DIR / "data" / "processed" / "asr"
    
    # Загружаем данные
    print("Loading datasets...")
    cv_ru = load_from_disk(str(data_dir / "common_voice_ru"))
    
    # Инициализируем процессор
    processor = WhisperProcessor.from_pretrained(
        WHISPER_MODEL, language=LANGUAGE, task=TASK
    )
    
    # Подготовка датасета
    print("Preprocessing audio...")
    cv_ru_processed = cv_ru.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=cv_ru["train"].column_names,
        num_proc=4,
    )
    
    # Загружаем модель
    print("Loading Whisper model...")
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL)
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )
    model.config.suppress_tokens = []
    
    # Применяем LoRA
    print("Applying LoRA...")
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()
    
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        warmup_steps=500,
        max_steps=5000,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=100,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to="none",
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=cv_ru_processed["train"],
        eval_dataset=cv_ru_processed["validation"],
        tokenizer=processor,
        data_collator=data_collator,
        compute_metrics=compute_metrics_factory(processor),
    )
    
    print("Starting Whisper LoRA fine-tuning...")
    trainer.train()
    
    # Сохраняем LoRA адаптеры
    model.save_pretrained(f"{OUTPUT_DIR}/lora_adapters")
    processor.save_pretrained(f"{OUTPUT_DIR}/lora_adapters")
    print(f"LoRA adapters saved to {OUTPUT_DIR}/lora_adapters")

if __name__ == "__main__":
    train_whisper()