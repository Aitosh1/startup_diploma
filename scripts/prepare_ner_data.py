# scripts/03_prepare_ner_data.py
"""
Подготовка NER данных для обучения RuBioRoBERTa и XLM-RoBERTa.

Источники:
  1. RuDReC  — NER на русских медицинских текстах (препараты, симптомы, ADR)
  2. RuMedNER — NER из RuMedBench
  3. Протоколы МЗ РК — авторазметка через Claude API
  4. Синтетические диалоги — авторазметка через Claude API

Запуск:
  python scripts/03_prepare_ner_data.py
  python scripts/03_prepare_ner_data.py --skip-automark   # без Claude API
  python scripts/03_prepare_ner_data.py --only-automark   # только авторазметка
"""

import re
import json
import argparse
import time
from pathlib import Path
from dataclasses import dataclass

# ── Метки ───────────────────────────────────────────────────────────────────

ALL_LABELS = sorted([
    "O",
    "B-DRUG",      "I-DRUG",       # препараты, химиотерапия, вакцины
    "B-DISEASE",   "I-DISEASE",    # заболевания, диагнозы, синдромы
    "B-SYMPTOM",   "I-SYMPTOM",    # симптомы, жалобы, клинические признаки
    "B-ADR",       "I-ADR",        # нежелательные реакции на препарат
    "B-PROCEDURE", "I-PROCEDURE",  # процедуры, операции, методы лечения
    "B-ANATOMY",   "I-ANATOMY",    # анатомические структуры, органы
    "B-DEVICE",    "I-DEVICE",     # медицинские устройства, аппараты
    "B-LAB",       "I-LAB",        # лабораторные показатели (гемоглобин, СОЭ)
    "B-DOSAGE",    "I-DOSAGE",     # дозировки (50 мг/м2, 2 раза в день)
])

LABEL2ID = {l: i for i, l in enumerate(ALL_LABELS)}
ID2LABEL  = {i: l for l, i in LABEL2ID.items()}

# ── Маппинг меток из внешних датасетов → наши метки ─────────────────────────

# RuDReC метки
RUDREC_MAPPING = {
    "B-Drugname":   "B-DRUG",    "I-Drugname":   "I-DRUG",
    "B-Disease":    "B-DISEASE", "I-Disease":    "I-DISEASE",
    "B-Symptom":    "B-SYMPTOM", "I-Symptom":    "I-SYMPTOM",
    "B-ADR":        "B-ADR",     "I-ADR":        "I-ADR",
    "B-DiseaseNeg": "O",         "I-DiseaseNeg": "O",  # отрицание — в O
    "O":            "O",
}

# RuMedNER метки (могут отличаться в зависимости от версии датасета)
RUMEDNER_MAPPING = {
    "B-Medication":  "B-DRUG",      "I-Medication":  "I-DRUG",
    "B-Disease":     "B-DISEASE",   "I-Disease":     "I-DISEASE",
    "B-Symptom":     "B-SYMPTOM",   "I-Symptom":     "I-SYMPTOM",
    "B-Procedure":   "B-PROCEDURE", "I-Procedure":   "I-PROCEDURE",
    "B-Anatomy":     "B-ANATOMY",   "I-Anatomy":     "I-ANATOMY",
    "B-Drug":        "B-DRUG",      "I-Drug":        "I-DRUG",
    "O":             "O",
}

# ── Чёрный список (импортируем логику из 00_parse_protocols) ─────────────────

SECTIONS_BLACKLIST = {
    "developers", "reviewers", "references",
    "abbreviations", "revision_conditions", "conflict_of_interest",
}

BLACKLIST_SECTION_HEADER_PATTERNS = [
    r"список\s+разработчиков",
    r"разработчики\s+протокола",
    r"рецензент[ыи]",
    r"конфликт\s+интересов",
    r"использованн\w+\s+литератур",
    r"список\s+литератур",
    r"библиографи[яи]",
    r"сокращени[яе],?\s+используем",
    r"перечень\s+сокращений",
    r"условия\s+пересмотра",
    r"пересмотр\s+протокола",
    r"дата\s+разработки",
    r"пользователи\s+протокола",
    r"категори[яи]\s+пациентов",
]

BLACKLIST_LINE_PATTERNS = [
    (r"^\d{1,3}$",                                              "номер страницы"),
    (r"^\[\d+(?:[,\s]\d+)*\]$",                                "ссылка литературы"),
    (r"\bУД\s*[-–—]\s*[A-DА-ДA-D]\b",                         "уровень доказательности"),
    (r"\bУровень\s+доказательности\b",                         "уровень доказательности"),
    (r"\bКатегория\s+\d[А-ЯA-Z]?\b",                          "категория рекомендации"),
    (r"^[\d\s\.\-\*\[\]()/\\|]+$",                             "спецсимволы"),
    (r"^(?:первый|второй|третий|последующ\w+)\s+год\s*[-–—]",  "сроки наблюдения"),
    (r"^[А-ЯЁA-Z]{2,6}\s+[-–—]\s+[А-ЯЁа-яёA-Za-z]",         "расшифровка аббревиатуры"),
]


def is_blacklisted_section(section_name: str, section_text: str) -> bool:
    if section_name in SECTIONS_BLACKLIST:
        return True
    header = section_text[:200].lower()
    for pat in BLACKLIST_SECTION_HEADER_PATTERNS:
        if re.search(pat, header, re.IGNORECASE):
            return True
    return False


def is_blacklisted_line(line: str) -> bool:
    line = line.strip()
    if len(line) < 10:
        return True
    for pattern, _ in BLACKLIST_LINE_PATTERNS:
        if re.search(pattern, line, re.IGNORECASE):
            return True
    return False


def clean_text_for_ner(text: str) -> str:
    lines = text.split("\n")
    clean = []
    for line in lines:
        line = line.strip()
        line = re.sub(r"\[\d+(?:[,\s]*\d+)*\]", "", line).strip()
        line = re.sub(
            r"\s*\(?УД\s*[-–—]\s*[A-DА-ДA-D]\)?\s*;?\s*$",
            "", line, flags=re.IGNORECASE
        ).strip()
        if not is_blacklisted_line(line):
            clean.append(line)
    return "\n".join(clean)


# ── Утилиты ──────────────────────────────────────────────────────────────────

def fix_bio_sequence(tokens: list[str], labels: list[str]) -> list[str]:
    """
    Исправляем некорректные BIO последовательности.
    I- без предшествующего B- того же типа → заменяем на B-.
    """
    fixed = []
    prev_label = "O"
    for label in labels:
        if label.startswith("I-"):
            entity_type = label[2:]
            expected_b  = f"B-{entity_type}"
            if prev_label not in (expected_b, label):
                label = expected_b
        fixed.append(label)
        prev_label = label
    return fixed


def map_labels(labels: list[str], mapping: dict) -> list[str]:
    """Переводим метки из внешнего датасета в наши."""
    return [mapping.get(l, "O") for l in labels]


def sentences_from_protocol_sections(doc: dict) -> list[str]:
    """
    Извлекаем предложения из всех секций протокола
    кроме тех что в чёрном списке.
    """
    sentences = []
    sections = doc.get("sections", {})

    # Если секций нет — работаем с full_text
    if not sections:
        text = doc.get("full_text", "")
        if text:
            sections = {"full": text}

    for sec_name, sec_text in sections.items():

        # Применяем чёрный список
        if is_blacklisted_section(sec_name, sec_text):
            continue

        # Чистим текст
        cleaned = clean_text_for_ner(sec_text)

        # Разбиваем на предложения
        raw = re.split(
            r"(?<=[.;])\s+(?=[А-ЯЁA-Z])"
            r"|\n+"
            r"|(?<=\w)\s+[-–•]\s+(?=[А-ЯЁ])",
            cleaned
        )

        for sent in raw:
            sent = re.sub(r"\s+", " ", sent).strip()
            # Минимум 20 символов, максимум 800
            # (800 символов ≈ 200 токенов — хорошо вписывается в 512)
            if 20 <= len(sent) <= 800:
                sentences.append(sent)

    return sentences


# ── Загрузка внешних датасетов ────────────────────────────────────────────────

def load_rudrec() -> tuple[list, list, list]:
    """
    Загружаем RuDReC из HuggingFace.
    Возвращает (train, val, test) — списки {"tokens": [...], "labels": [...]}
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset("sberbank-ai/RuDReC", trust_remote_code=True)
    except Exception as e:
        print(f"[RuDReC] Не удалось загрузить: {e}")
        print("  Попробуй: pip install datasets")
        return [], [], []

    def process_split(split_data):
        result = []
        for sample in split_data:
            tokens = sample.get("tokens", [])
            raw_labels = sample.get("ner_tags", [])

            # Декодируем числовые метки если нужно
            if raw_labels and isinstance(raw_labels[0], int):
                label_names = split_data.features["ner_tags"].feature.names
                raw_labels = [label_names[i] for i in raw_labels]

            labels = map_labels(raw_labels, RUDREC_MAPPING)
            labels = fix_bio_sequence(tokens, labels)

            if tokens and labels and len(tokens) == len(labels):
                result.append({"tokens": tokens, "labels": labels,
                                "source": "rudrec"})
        return result

    train = process_split(dataset["train"])   if "train"      in dataset else []
    val   = process_split(dataset["validation"]) if "validation" in dataset else []
    test  = process_split(dataset["test"])    if "test"       in dataset else []

    print(f"[RuDReC] train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def load_rumedner() -> tuple[list, list]:
    """
    Загружаем RuMedNER из RuMedBench.
    Возвращает (train, val).
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset(
            "sberbank-ai/RuMedBench", "RuMedNER",
            trust_remote_code=True
        )
    except Exception as e:
        print(f"[RuMedNER] Не удалось загрузить: {e}")
        return [], []

    def process_split(split_data):
        result = []
        for sample in split_data:
            tokens = sample.get("tokens", [])
            raw_labels = sample.get("ner_tags", [])

            if raw_labels and isinstance(raw_labels[0], int):
                try:
                    label_names = split_data.features["ner_tags"].feature.names
                    raw_labels = [label_names[i] for i in raw_labels]
                except Exception:
                    continue

            labels = map_labels(raw_labels, RUMEDNER_MAPPING)
            labels = fix_bio_sequence(tokens, labels)

            if tokens and labels and len(tokens) == len(labels):
                result.append({"tokens": tokens, "labels": labels,
                                "source": "rumedner"})
        return result

    train = process_split(dataset["train"])      if "train"      in dataset else []
    val   = process_split(dataset["validation"]) if "validation" in dataset else []

    print(f"[RuMedNER] train={len(train)}, val={len(val)}")
    return train, val


# ── Авторазметка через Claude API ─────────────────────────────────────────────

AUTOMARK_SYSTEM = """Ты NER-разметчик медицинских текстов на русском языке.
Отвечай ТОЛЬКО валидным JSON без markdown, пояснений и преамбул.

Формат ответа:
{"sentences": [{"tokens": ["слово1", "слово2", ...], "labels": ["O", "B-DISEASE", ...]}]}

Метки (схема BIO):
B/I-DISEASE   — заболевание, диагноз, синдром (ахалазия кардии, рак мочевого пузыря)
B/I-SYMPTOM   — симптом, жалоба, клинический признак (дисфагия, гематурия, одышка)
B/I-PROCEDURE — процедура, операция, метод лечения (ПОЭМ, ТУР, цистоскопия, ЭКО)
B/I-ANATOMY   — анатомическая структура, орган (пищевод, мочевой пузырь, сфинктер)
B/I-DRUG      — препарат, лекарство, химиотерапия (цисплатин, БЦЖ, пембролизумаб)
B/I-DEVICE    — медицинское устройство, аппарат (эндоскоп, инсуффлятор, ИВЛ)
B/I-LAB       — лабораторный показатель (гемоглобин, СОЭ, тромбоциты, АМГ)
B/I-DOSAGE    — дозировка, режим приёма (50 мг/м2, 2 раза в день, 6 недель)
B/I-ADR       — нежелательная реакция на препарат (тошнота, алопеция, нейтропения)
O             — всё остальное

Правила токенизации:
- Разбивай по пробелам, знаки препинания отдельными токенами
- Многословные сущности: B- для первого слова, I- для каждого следующего
- Сокращения (ПОЭМ, ТУР, ЭКО) — одним токеном с соответствующей меткой
- Дозировки типа "50мг/м2" — один токен B-DOSAGE"""


def automark_sentences_batch(
    sentences: list[str],
    client,
    batch_size: int = 10,
    max_retries: int = 3,
) -> list[dict]:
    """
    Авторазметка NER батчами через Claude API.
    batch_size: сколько предложений в одном запросе (экономия токенов)
    """
    all_results = []
    total_batches = (len(sentences) + batch_size - 1) // batch_size

    for batch_idx in range(0, len(sentences), batch_size):
        batch = sentences[batch_idx:batch_idx + batch_size]
        current_batch = batch_idx // batch_size + 1

        prompt = f"""Разметь {len(batch)} предложений из медицинских протоколов МЗ РК.
Верни ровно {len(batch)} объектов в поле "sentences".

Предложения:
"""
        for i, sent in enumerate(batch, 1):
            prompt += f"{i}. {sent}\n"

        for attempt in range(max_retries):
            try:
                response = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=4096,
                    system=AUTOMARK_SYSTEM,
                    messages=[{"role": "user", "content": prompt}]
                )

                raw = response.content[0].text.strip()
                # Убираем markdown если модель всё же добавила
                raw = re.sub(r"```json\s*|```\s*", "", raw).strip()

                data = json.loads(raw)
                batch_results = data.get("sentences", [])

                # Проверяем что количество совпадает
                if len(batch_results) != len(batch):
                    print(f"  [WARN] Батч {current_batch}: "
                          f"ожидали {len(batch)}, получили {len(batch_results)}")

                # Добавляем метаданные и валидируем
                for sent_text, result in zip(batch, batch_results):
                    tokens = result.get("tokens", [])
                    labels = result.get("labels", [])

                    if not tokens or not labels:
                        continue
                    if len(tokens) != len(labels):
                        # Пробуем выровнять
                        min_len = min(len(tokens), len(labels))
                        tokens  = tokens[:min_len]
                        labels  = labels[:min_len]

                    labels = fix_bio_sequence(tokens, labels)

                    # Проверяем что все метки известны
                    labels = [l if l in LABEL2ID else "O" for l in labels]

                    all_results.append({
                        "tokens":      tokens,
                        "labels":      labels,
                        "source":      "automark_protocol",
                        "source_text": sent_text[:100],
                    })

                print(f"  Батч {current_batch}/{total_batches}: "
                      f"+{len(batch_results)} примеров")
                time.sleep(0.5)  # rate limit
                break

            except json.JSONDecodeError as e:
                print(f"  [ERROR] Батч {current_batch}, попытка {attempt+1}: "
                      f"JSON parse error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
            except Exception as e:
                print(f"  [ERROR] Батч {current_batch}, попытка {attempt+1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

    return all_results


def automark_protocols(
    protocols_json_dir: str,
    client,
    max_protocols: int = None,
    sentences_per_protocol: int = 50,
) -> list[dict]:
    """
    Авторазметка NER по JSON файлам протоколов МЗ РК.
    Берём из каждого протокола до sentences_per_protocol предложений.
    """
    json_dir = Path(protocols_json_dir)
    if not json_dir.exists():
        print(f"[AutoMark] Папка не найдена: {json_dir}")
        print("  Сначала запусти: python scripts/00_parse_protocols.py")
        return []

    protocol_files = sorted(json_dir.glob("*.json"))
    if max_protocols:
        protocol_files = protocol_files[:max_protocols]

    print(f"[AutoMark] Протоколов для разметки: {len(protocol_files)}")

    all_sentences = []
    for pf in protocol_files:
        with open(pf, encoding="utf-8") as f:
            doc = json.load(f)

        sents = sentences_from_protocol_sections(doc)

        # Берём равномерную выборку по секциям
        # чтобы не было перевеса в одну специальность
        if len(sents) > sentences_per_protocol:
            step = len(sents) // sentences_per_protocol
            sents = sents[::step][:sentences_per_protocol]

        all_sentences.extend(sents)

    print(f"[AutoMark] Всего предложений для разметки: {len(all_sentences)}")

    # Дедупликация
    seen = set()
    unique_sentences = []
    for s in all_sentences:
        if s not in seen:
            seen.add(s)
            unique_sentences.append(s)

    print(f"[AutoMark] После дедупликации: {len(unique_sentences)}")

    return automark_sentences_batch(unique_sentences, client)


def automark_synthetic_dialogs(
    dialogs_path: str,
    client,
    sentences_per_dialog: int = 10,
) -> list[dict]:
    """
    Авторазметка NER на синтетических диалогах из скрипта 02.
    Диалоги богаты разговорными медицинскими выражениями —
    важно для NER в диалоговом режиме.
    """
    dialogs_file = Path(dialogs_path)
    if not dialogs_file.exists():
        print(f"[AutoMark Dialogs] Файл не найден: {dialogs_file}")
        print("  Сначала запусти: python scripts/02_generate_synthetic_dialogs.py")
        return []

    with open(dialogs_file, encoding="utf-8") as f:
        dialogs = json.load(f)

    print(f"[AutoMark Dialogs] Диалогов: {len(dialogs)}")

    sentences = []
    for dialog in dialogs:
        turns = dialog.get("turns", [])
        for turn in turns:
            text = turn.get("text", "").strip()
            # Разговорные реплики обычно короткие — берём как есть
            if 20 <= len(text) <= 600:
                sentences.append(text)
            elif len(text) > 600:
                # Длинные реплики разбиваем
                parts = re.split(r"(?<=[.;])\s+", text)
                for part in parts:
                    part = part.strip()
                    if 20 <= len(part) <= 600:
                        sentences.append(part)

    # Ограничиваем общее количество
    max_sents = len(dialogs) * sentences_per_dialog
    if len(sentences) > max_sents:
        # Берём равномерно чтобы охватить все сценарии
        step = len(sentences) // max_sents
        sentences = sentences[::step][:max_sents]

    print(f"[AutoMark Dialogs] Предложений для разметки: {len(sentences)}")

    return automark_sentences_batch(sentences, client)


# ── Разбивка train/val/test ───────────────────────────────────────────────────

def split_dataset(
    data: list[dict],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    # test_ratio = 1 - train - val = 0.10
    seed: int = 42,
) -> tuple[list, list, list]:
    """
    Разбиваем датасет на train/val/test.
    Стратифицируем по источнику чтобы каждый источник попал во все сплиты.
    """
    import random
    random.seed(seed)

    # Группируем по источнику
    by_source: dict[str, list] = {}
    for item in data:
        src = item.get("source", "unknown")
        by_source.setdefault(src, []).append(item)

    train_all, val_all, test_all = [], [], []

    for src, items in by_source.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        train_all.extend(items[:n_train])
        val_all.extend(items[n_train:n_train + n_val])
        test_all.extend(items[n_train + n_val:])

        print(f"  [{src}] total={n}, train={n_train}, "
              f"val={len(items[n_train:n_train+n_val])}, "
              f"test={len(items[n_train+n_val:])}")

    # Перемешиваем итоговые сплиты
    random.shuffle(train_all)
    random.shuffle(val_all)
    random.shuffle(test_all)

    return train_all, val_all, test_all


# ── Статистика датасета ───────────────────────────────────────────────────────

def dataset_stats(data: list[dict], name: str) -> dict:
    """Считаем статистику по датасету."""
    label_counts: dict[str, int] = {}
    total_tokens = 0
    total_sentences = len(data)

    for item in data:
        labels = item.get("labels", [])
        tokens = item.get("tokens", [])
        total_tokens += len(tokens)
        for label in labels:
            if label != "O":
                label_counts[label] = label_counts.get(label, 0) + 1

    print(f"\n[Stats] {name}: {total_sentences} предложений, "
          f"{total_tokens} токенов")
    print(f"  Распределение сущностей:")
    for label in sorted(label_counts.keys()):
        print(f"    {label:<20} {label_counts[label]:>6}")

    return {
        "name":           name,
        "sentences":      total_sentences,
        "total_tokens":   total_tokens,
        "entity_counts":  label_counts,
    }


# ── Главная функция ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Подготовка NER данных для обучения"
    )
    parser.add_argument(
        "--skip-automark", action="store_true",
        help="Пропустить авторазметку через Claude API"
    )
    parser.add_argument(
        "--only-automark", action="store_true",
        help="Только авторазметка (пропустить загрузку внешних датасетов)"
    )
    parser.add_argument(
        "--max-protocols", type=int, default=None,
        help="Ограничить количество протоколов для авторазметки"
    )
    args = parser.parse_args()

    output_dir = Path("data/processed/ner")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_train, all_val, all_test = [], [], []

    # ── 1) Внешние датасеты ──────────────────────────────────────────────────
    if not args.only_automark:

        print("\n=== Загрузка RuDReC ===")
        rudrec_train, rudrec_val, rudrec_test = load_rudrec()
        all_train.extend(rudrec_train)
        all_val.extend(rudrec_val)
        all_test.extend(rudrec_test)

        print("\n=== Загрузка RuMedNER ===")
        rumedner_train, rumedner_val = load_rumedner()
        # RuMedNER не имеет официального test split —
        # откладываем 10% val как test
        n_test = max(1, len(rumedner_val) // 10)
        all_train.extend(rumedner_train)
        all_val.extend(rumedner_val[n_test:])
        all_test.extend(rumedner_val[:n_test])

    # ── 2) Авторазметка ──────────────────────────────────────────────────────
    if not args.skip_automark:
        print("\n=== Авторазметка протоколов МЗ РК ===")
        try:
            import anthropic
            client = anthropic.Anthropic()

            # Протоколы МЗ РК
            protocol_marked = automark_protocols(
                protocols_json_dir="data/processed/protocols/json",
                client=client,
                max_protocols=args.max_protocols,
                sentences_per_protocol=50,
            )

            # Синтетические диалоги
            dialog_marked = automark_synthetic_dialogs(
                dialogs_path="data/synthetic/poem_dialogs_ru.json",
                client=client,
            )

            combined = protocol_marked + dialog_marked
            print(f"\n[AutoMark] Итого размечено: {len(combined)} примеров")

            # Сохраняем сырую авторазметку отдельно (для аудита)
            raw_path = output_dir / "automark_raw.json"
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(combined, f, ensure_ascii=False, indent=2)
            print(f"[AutoMark] Сырые данные сохранены: {raw_path}")

            # Разбиваем авторазметку и добавляем в общий пул
            am_train, am_val, am_test = split_dataset(combined)
            all_train.extend(am_train)
            all_val.extend(am_val)
            all_test.extend(am_test)

        except ImportError:
            print("[AutoMark] anthropic не установлен: pip install anthropic")
        except Exception as e:
            print(f"[AutoMark] Ошибка: {e}")
            print("  Продолжаем без авторазметки")
    else:
        # Проверяем есть ли уже сохранённая авторазметка
        raw_path = output_dir / "automark_raw.json"
        if raw_path.exists():
            print(f"\n=== Загрузка существующей авторазметки: {raw_path} ===")
            with open(raw_path, encoding="utf-8") as f:
                combined = json.load(f)
            am_train, am_val, am_test = split_dataset(combined)
            all_train.extend(am_train)
            all_val.extend(am_val)
            all_test.extend(am_test)
            print(f"  Загружено {len(combined)} примеров")

    # ── 3) Финальная статистика ───────────────────────────────────────────────
    if not all_train:
        print("\n[ERROR] Нет обучающих данных. Проверь источники.")
        return

    print("\n=== Итоговая статистика ===")
    stats = {
        "train": dataset_stats(all_train, "train"),
        "val":   dataset_stats(all_val,   "val"),
        "test":  dataset_stats(all_test,  "test"),
    }

    # ── 4) Сохранение ────────────────────────────────────────────────────────
    for split_name, split_data in [
        ("train", all_train),
        ("val",   all_val),
        ("test",  all_test),
    ]:
        out_path = output_dir / f"{split_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
        print(f"\nСохранено: {out_path} ({len(split_data)} примеров)")

    # Метки
    labels_path = output_dir / "labels.json"
    with open(labels_path, "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)
    print(f"Сохранено: {labels_path}")

    # Статистика
    stats_path = output_dir / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"ИТОГО:")
    print(f"  train: {len(all_train):>6} примеров")
    print(f"  val:   {len(all_val):>6} примеров")
    print(f"  test:  {len(all_test):>6} примеров")
    print(f"  всего: {len(all_train)+len(all_val)+len(all_test):>6} примеров")
    print(f"{'='*60}")
    print(f"\nДалее: python scripts/04_train_ner.py --model xlm")


if __name__ == "__main__":
    main()