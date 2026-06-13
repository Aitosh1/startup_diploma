# Medix — Система автоматической генерации клинических протоколов

> **Пайплайн:** аудиозапись консультации → структурированный клинический протокол (JSON)

---

# 📋 Содержание

1. Обзор
2. Архитектура
3. Структура проекта
4. Установка
5. Запуск
6. Скрипты
7. Выходной формат
8. Ограничения

---

# Обзор

**Medix** — исследовательский прототип системы автоматической документации медицинских консультаций.

Система обрабатывает аудиозапись диалога между врачом и пациентом и автоматически генерирует структурированный клинический протокол.

## Основной пайплайн

```text
Аудиофайл (WAV/MP3)
        │
        ▼
Диаризация (pyannote 3.1)
        │
        ▼
Транскрипция (Whisper large-v3 + LoRA)
        │
        ▼
NER (RuBioRoBERTa)
        │
        ▼
ICD-10 нормализация (multilingual-e5 + FAISS)
        │
        ▼
Note Generation (Qwen2.5-7B QLoRA)
        │
        ▼
JSON протокол + валидация
```

## Ключевые компоненты

| Компонент       | Модель                           | Язык  | Метод             |
| --------------- | -------------------------------- | ----- | ----------------- |
| Диаризация      | pyannote/speaker-diarization-3.1 | RU/KZ | Out-of-box        |
| ASR             | Whisper large-v3                 | RU/KZ | Fine-tuning LoRA  |
| NER             | RuBioRoBERTa                     | RU    | Fine-tuning BIO   |
| ICD-10          | multilingual-e5-large            | RU    | FAISS IndexFlatIP |
| Note Generation | Qwen2.5-7B-Instruct              | RU    | QLoRA 4-bit       |

---

# Архитектура

```text
                  ┌──────────────────────────────┐
                  │        ВХОДНЫЕ ДАННЫЕ        │
                  │  • WAV / MP3                │
                  │  • Текстовый диалог         │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │   Диаризация + Whisper ASR   │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │        NER (RuBioRoBERTa)    │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │ ICD-10 Normalization (FAISS) │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │  Note Generation (Qwen2.5)   │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │     Validation + JSON        │
                  └──────────────┬──────────────┘
                                 │
                                 ▼
                           JSON / PDF Output
```

---

# Структура проекта

```text
diploma/
│
├── scripts/
│   ├── 01_prepare_mts_dialog.py
│   ├── 02_generate_synthetic_dialogs.py
│   ├── 03_prepare_ner_data.py
│   ├── 04_train_ner.py
│   ├── 05_compare_ner_models.py
│   ├── 06_prepare_asr_data.py
│   ├── 07_train_whisper_lora.py
│   ├── 08_diarization.py
│   ├── 09_icd10_normalization.py
│   ├── 10_train_note_generation.py
│   ├── 11_inference_pipeline.py
│   └── llm_client.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── configs/
├── models/
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

---

# Установка

## Требования

* Python 3.11+
* CUDA 11.8+
* VRAM 16 GB+
* RAM 32 GB
* Свободное место 50+ GB

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel

pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Создать `.env`:

```env
ANTHROPIC_API_KEY=...
HF_TOKEN=...
```

---

# Запуск

## Быстрый inference

```bash
source .venv/bin/activate
python scripts/11_inference_pipeline.py
```

## Полный пайплайн

```bash
bash run_pipeline.sh
```

---

# Скрипты

| №  | Скрипт                        | Назначение            |
| -- | ----------------------------- | --------------------- |
| 01 | prepare_mts_dialog.py         | Подготовка MTS Dialog |
| 02 | generate_synthetic_dialogs.py | Генерация синтетики   |
| 03 | prepare_ner_data.py           | Подготовка NER        |
| 04 | train_ner.py                  | Обучение NER          |
| 05 | compare_ner_models.py         | Сравнение моделей     |
| 06 | prepare_asr_data.py           | Подготовка ASR        |
| 07 | train_whisper_lora.py         | Fine-tuning Whisper   |
| 08 | diarization.py                | Диаризация + ASR      |
| 09 | icd10_normalization.py        | ICD-10 кодирование    |
| 10 | train_note_generation.py      | Обучение Qwen         |
| 11 | inference_pipeline.py         | Полный inference      |

---

# Выходной формат

```json
{
  "note": {
    "chief_complaint": "...",
    "history_of_present_illness": "...",
    "physical_examination": "...",
    "assessment": "...",
    "plan": "...",
    "patient_education": "...",
    "follow_up": "..."
  },
  "icd10_primary": {
    "code": "K22.0",
    "confidence": 0.94
  },
  "entities": [],
  "validation_passed": true
}
```
