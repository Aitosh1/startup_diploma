# scripts/08_diarization.py
"""
Диаризация аудио: определение реплик Врач/Пациент с помощью pyannote.audio
"""
import torch
import json
from pathlib import Path
from pyannote.audio import Pipeline as DiarizationPipeline
from peft import PeftModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Загружаем .env
def _load_dotenv():
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

_load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN", "")

def load_asr_pipeline(model_dir: str, base_model: str = "openai/whisper-large-v3"):
    """Загружаем Whisper + LoRA адаптеры."""
    processor = WhisperProcessor.from_pretrained(model_dir)
    base = WhisperForConditionalGeneration.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, model_dir)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return processor, model, device

def transcribe_segment(audio_array, sampling_rate: int,
                        processor, model, device: str,
                        language: str = "ru") -> str:
    """Транскрибируем один аудио-сегмент."""
    inputs = processor(
        audio_array,
        sampling_rate=sampling_rate,
        return_tensors="pt",
    ).input_features.to(device)
    
    forced_ids = processor.get_decoder_prompt_ids(
        language=language, task="transcribe"
    )
    
    with torch.no_grad():
        generated = model.generate(
            inputs,
            forced_decoder_ids=forced_ids,
            max_new_tokens=225,
        )
    
    return processor.batch_decode(generated, skip_special_tokens=True)[0]

def process_audio_file(audio_path: str, 
                        asr_model_dir: str = "models/whisper_lora_ru_kz/lora_adapters",
                        language: str = "ru") -> dict:
    """
    Полный пайплайн: аудио → диаризация → транскрипция → структурированный диалог.
    """
    import soundfile as sf
    import numpy as np
    
    # 1) Диаризация
    print("Loading diarization pipeline...")
    diarization_pipeline = DiarizationPipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN,
    )
    
    print("Running diarization...")
    diarization = diarization_pipeline(audio_path)
    
    # 2) ASR модель
    print("Loading ASR model...")
    processor, asr_model, device = load_asr_pipeline(asr_model_dir)
    
    # 3) Читаем аудио
    audio_data, sr = sf.read(audio_path)
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1)  # стерео → моно
    
    # Ресемплируем если нужно
    if sr != 16000:
        import librosa
        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
        sr = 16000
    
    # 4) Транскрибируем каждый сегмент
    print("Transcribing segments...")
    turns = []
    speaker_map = {}  # SPEAKER_00 → Врач/Пациент (определяем по порядку)
    speaker_counter = 0
    
    for segment, _, speaker_label in diarization.itertracks(yield_label=True):
        # Маппинг pyannote speaker → роль (первый говорящий = Врач)
        if speaker_label not in speaker_map:
            speaker_map[speaker_label] = "Врач" if speaker_counter == 0 else "Пациент"
            speaker_counter += 1
        
        start_sample = int(segment.start * sr)
        end_sample = int(segment.end * sr)
        segment_audio = audio_data[start_sample:end_sample]
        
        if len(segment_audio) < sr * 0.5:  # пропускаем < 0.5 секунды
            continue
        
        text = transcribe_segment(segment_audio, sr, processor, asr_model, device, language)
        
        turns.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "speaker_label": speaker_label,
            "role": speaker_map[speaker_label],
            "text": text.strip(),
        })
        
        print(f"  [{segment.start:.1f}s - {segment.end:.1f}s] "
              f"{speaker_map[speaker_label]}: {text[:60]}...")
    
    result = {
        "audio_file": audio_path,
        "language": language,
        "speaker_mapping": speaker_map,
        "turns": turns,
        "full_text": "\n".join([f"{t['role']}: {t['text']}" for t in turns]),
    }
    
    return result

def batch_process_directory(
    audio_dir: str = None,
    output_dir: str = None,
    language: str = "ru"
):
    """Обрабатываем папку с аудио файлами."""

    if audio_dir is None:
        audio_dir = str(ROOT_DIR / "data" / "raw" / "audio_samples")

    if output_dir is None:
        output_dir = str(ROOT_DIR / "data" / "transcribed")

    audio_path = Path(audio_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    audio_files = list(audio_path.glob("*.wav")) + list(audio_path.glob("*.mp3"))
    print(f"Found {len(audio_files)} audio files")

    for audio_file in audio_files:
        print(f"\nProcessing: {audio_file.name}")

        try:
            result = process_audio_file(
                str(audio_file),
                language=language
            )

            out_file = output_path / f"{audio_file.stem}_transcribed.json"

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            print(f"  Saved to {out_file}")

        except Exception as e:
            print(f"  Error: {e}")

if __name__ == "__main__":
    import sys
    audio_input = sys.argv[1] if len(sys.argv) > 1 else "data/audio_samples"
    batch_process_directory(audio_input, "data/transcribed")