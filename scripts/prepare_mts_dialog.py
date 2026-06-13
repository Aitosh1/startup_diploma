# scripts/01_prepare_mts_dialog.py
import json
import time
from pathlib import Path
from deep_translator import GoogleTranslator

def translate_text(text: str, translator) -> str:
    """Переводим с разбивкой на чанки если текст длинный."""
    if len(text) < 4500:
        try:
            return translator.translate(text)
        except Exception as e:
            print(f"Translation error: {e}")
            return text
    # разбиваем на предложения
    sentences = text.split(". ")
    translated = []
    chunk = ""
    for sent in sentences:
        if len(chunk) + len(sent) < 4000:
            chunk += sent + ". "
        else:
            try:
                translated.append(translator.translate(chunk.strip()))
            except:
                translated.append(chunk.strip())
            chunk = sent + ". "
            time.sleep(0.5)
    if chunk:
        try:
            translated.append(translator.translate(chunk.strip()))
        except:
            translated.append(chunk)
    return " ".join(translated)

def main():
    import csv
    import urllib.request

    ROOT_DIR   = Path(__file__).parent.parent
    output_dir = ROOT_DIR / "data" / "processed" / "mts_dialog_ru"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Скачиваем напрямую с GitHub репозитория авторов
    files = {
        "train":      "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-TrainingSet.csv",
        "validation": "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-ValidationSet.csv",
    }

    translator = GoogleTranslator(source="en", target="ru")

    for split, url in files.items():
        print(f"Downloading {split}...")
        local_csv = output_dir / f"{split}_raw.csv"
        urllib.request.urlretrieve(url, local_csv)

        translated_samples = []
        with open(local_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for i, row in enumerate(rows):
            print(f"Processing {split} sample {i}/{len(rows)}")
            translated = {
                "id":               row.get("ID", i),
                "dialogue_ru":      translate_text(row.get("dialogue", ""), translator),
                "note_ru":          translate_text(row.get("note", ""), translator),
                "dialogue_en":      row.get("dialogue", ""),
                "note_en":          row.get("note", ""),
                "section_header":   row.get("section_header", ""),
            }
            translated_samples.append(translated)
            time.sleep(0.3)

            if i % 100 == 0 and i > 0:
                with open(output_dir / f"{split}_partial_{i}.json", "w", encoding="utf-8") as f:
                    json.dump(translated_samples, f, ensure_ascii=False, indent=2)

        with open(output_dir / f"{split}.json", "w", encoding="utf-8") as f:
            json.dump(translated_samples, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(translated_samples)} samples for {split}")

if __name__ == "__main__":
    main()