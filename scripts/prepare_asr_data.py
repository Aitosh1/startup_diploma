# scripts/06_prepare_asr_data.py
"""
Загрузка Mozilla Common Voice (RU + KZ) и подготовка для Whisper fine-tuning.
"""
from pathlib import Path
from datasets import load_dataset, Audio, DatasetDict, concatenate_datasets
import json

ROOT_DIR = Path(__file__).parent.parent

def load_common_voice(language: str, split: str = "train", 
                      max_samples: int = None) -> any:
    """
    language: 'ru' или 'kab' (казахский = 'kk' в CV)
    """
    lang_code = {"ru": "ru", "kz": "kk", "kk": "kk"}.get(language, language)
    
    dataset = load_dataset(
        "mozilla-foundation/common_voice_13_0",
        lang_code,
        split=split,
        trust_remote_code=True,
    )
    
    # Приводим аудио к 16kHz (нужно для Whisper)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    return dataset

def filter_and_clean(dataset, min_duration_s: float = 1.0, 
                     max_duration_s: float = 30.0):
    """Фильтрация слишком коротких/длинных записей."""
    def filter_fn(sample):
        audio_len = len(sample["audio"]["array"]) / sample["audio"]["sampling_rate"]
        return min_duration_s <= audio_len <= max_duration_s
    
    return dataset.filter(filter_fn)

def prepare_medical_tts_dataset(dialogs_path: str, output_dir: str):
    """
    TTS-генерация аудио из синтетических диалогов для аугментации ASR.
    Требует: pip install TTS
    """
    import json
    try:
        from TTS.api import TTS
    except ImportError:
        print("TTS not installed: pip install TTS")
        return
    
    with open(dialogs_path, encoding="utf-8") as f:
        dialogs = json.load(f)
    
    # Используем русскоязычную TTS модель
    tts = TTS("tts_models/ru/multi-dataset/your_tts", gpu=False)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    for dialog in dialogs[:50]:  # первые 50 для примера
        for turn_idx, turn in enumerate(dialog.get("turns", [])):
            text = turn["text"]
            filename = f"{dialog['id']}_turn_{turn_idx:03d}.wav"
            filepath = output_path / filename
            
            try:
                tts.tts_to_file(text=text, file_path=str(filepath))
                metadata.append({
                    "audio_path": str(filepath),
                    "text": text,
                    "speaker": turn["speaker"],
                    "dialog_id": dialog["id"],
                })
            except Exception as e:
                print(f"TTS error for {filename}: {e}")
    
    with open(output_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"Generated {len(metadata)} audio files")

def main():
    output_dir = ROOT_DIR / "data" / "processed" / "asr"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading Mozilla Common Voice RU...")
    cv_ru_train = load_common_voice("ru", "train", max_samples=5000)
    cv_ru_val = load_common_voice("ru", "validation", max_samples=500)
    
    print("Loading Mozilla Common Voice KZ...")
    cv_kz_train = load_common_voice("kz", "train", max_samples=3000)
    cv_kz_val = load_common_voice("kz", "validation", max_samples=300)
    
    # Фильтрация
    cv_ru_train = filter_and_clean(cv_ru_train)
    cv_kz_train = filter_and_clean(cv_kz_train)
    
    # Сохраняем в HuggingFace формате
    cv_ru = DatasetDict({"train": cv_ru_train, "validation": cv_ru_val})
    cv_kz = DatasetDict({"train": cv_kz_train, "validation": cv_kz_val})
    
    cv_ru.save_to_disk(str(output_dir / "common_voice_ru"))
    cv_kz.save_to_disk(str(output_dir / "common_voice_kz"))
    
    print(f"RU: train={len(cv_ru_train)}, val={len(cv_ru_val)}")
    print(f"KZ: train={len(cv_kz_train)}, val={len(cv_kz_val)}")

if __name__ == "__main__":
    main()