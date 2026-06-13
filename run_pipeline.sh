# run_pipeline.sh — запуск в правильном порядке

#!/bin/bash
set -e

echo "=== STEP 1: Подготовка данных NER ==="
python scripts/03_prepare_ner_data.py

echo "=== STEP 2: Загрузка ASR данных ==="
python scripts/06_prepare_asr_data.py

echo "=== STEP 3: Генерация синтетических диалогов ==="
python scripts/02_generate_synthetic_dialogs.py

echo "=== STEP 4: Перевод MTS-Dialog ==="
python scripts/01_prepare_mts_dialog.py

echo "=== STEP 5: Обучение NER моделей (обе) ==="
python scripts/04_train_ner.py --model rubio
python scripts/04_train_ner.py --model xlm

echo "=== STEP 6: Сравнение NER моделей ==="
python scripts/05_compare_ner_models.py

echo "=== STEP 7: Fine-tuning Whisper + LoRA ==="
python scripts/07_train_whisper_lora.py

echo "=== STEP 8: Fine-tuning Note Generation ==="
python scripts/10_train_note_generation.py

echo "=== STEP 9: Демо inference ==="
python scripts/11_inference_pipeline.py

echo "=== Pipeline complete ==="