# scripts/00_parse_protocols.py
"""
Промышленный парсинг 1000+ PDF протоколов МЗ РК.
Запуск: python scripts/00_parse_protocols.py

Что делает:
  1. Диагностирует каждый PDF (текстовый / сканированный / смешанный)
  2. Извлекает текст оптимальным методом (pdfplumber / OCR)
  3. Парсит структуру протокола по секциям
  4. Сохраняет JSON + plain text + JSONL чанки
  5. Строит FAISS индекс для RAG поиска
  6. Пишет подробный лог с ошибками

Зависимости:
  pip install pdfplumber pypdf pymupdf pytesseract sentence-transformers faiss-cpu tqdm
  apt-get install -y poppler-utils tesseract-ocr tesseract-ocr-rus
"""

import os
import re
import json
import time
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pdfplumber
import fitz
from tqdm import tqdm

    
# ── Пути ────────────────────────────────────────────────────────────────────

ROOT_DIR    = Path(__file__).parent.parent
INPUT_DIR   = ROOT_DIR / "data" / "raw" / "protocols"
OUTPUT_BASE = ROOT_DIR / "data" / "processed" / "protocols"

JSON_DIR   = OUTPUT_BASE / "json"
TEXT_DIR   = OUTPUT_BASE / "text"
CHUNKS_DIR = OUTPUT_BASE / "chunks"
INDEX_DIR  = OUTPUT_BASE / "index"
LOG_DIR    = OUTPUT_BASE / "logs"

# ── Параметры чанкинга ───────────────────────────────────────────────────────
# Уменьшили с 512 до 256 — в 2-4 раза быстрее encode, качество RAG почти не меняется
CHUNK_SIZE    = 256
CHUNK_OVERLAP = 32

# ── Параллельность PDF парсинга ──────────────────────────────────────────────
MAX_WORKERS = 4

# ── Минимум текста чтобы считать страницу текстовой ─────────────────────────
MIN_TEXT_PER_PAGE = 50

# ── Параметры encode ─────────────────────────────────────────────────────────
# multilingual-e5-base вместо large: в 3-6 раз быстрее, RAM в 3-4 раза меньше
# Для RAG на медицинских протоколах разница в качестве минимальна
EMBEDDING_MODEL   = "intfloat/multilingual-e5-base"
EMBEDDING_DEVICE  = "mps"   # cpu стабильнее MPS на Apple Silicon для long sequences
EMBEDDING_MAX_SEQ = 256     # обрезаем длинные последовательности
EMBEDDING_BATCH   = 32      # маленький batch — нет memory thrashing на MPS/CPU

# ── Чёрный список секций ─────────────────────────────────────────────────────

SECTIONS_BLACKLIST = {
    "developers",
    "reviewers",
    "references",
    "abbreviations",
    "revision_conditions",
    "conflict_of_interest",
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

# ── Паттерны секций ──────────────────────────────────────────────────────────

SECTION_PATTERNS = {
    "icd_codes": [
        r"(?:Код[ы]?\s+МКБ|МКБ-10|МКБ\s*[-–]\s*10)",
        r"код\s+(?:заболевания|диагноза)",
    ],
    "abbreviations": [
        r"Сокращени[яе],?\s+используем",
        r"перечень сокращений",
    ],
    "definition": [
        r"Определени[ея]",
        r"1\.6\s+Определени",
        r"1\.7\s+Определени",
    ],
    "classification": [
        r"Классификаци[яи]",
        r"клинич(?:еская)?\s+классификаци",
    ],
    "diagnostics": [
        r"(?:Методы|Подходы|Процедуры)\s+диагностик",
        r"Диагностическ(?:ие|ий)\s+критери",
        r"диагностическ(?:ие|ий)\s+меропри",
        r"Диагностика\b",
        r"2\.\s+(?:Методы|Диагностик)",
    ],
    "complaints": [
        r"Жалоб[ыи]\s+и\s+анамнез",
        r"Сбор жалоб",
    ],
    "lab_tests": [
        r"Лаборатор(?:ные|ная)\s+исследовани",
        r"анализ\s+крови",
    ],
    "instrumental": [
        r"Инструментальн(?:ые|ое)\s+исследовани",
    ],
    "indications": [
        r"Показани[яе]\s+(?:к|для|к\s+процедуре)",
        r"Показани[яе]\s+(?:для\s+)?(?:госпитализаци|проведени|процедур|вмешательств)",
    ],
    "contraindications": [
        r"Противопоказани[яе]",
    ],
    "treatment": [
        r"Тактика\s+лечени",
        r"Медикаментозное\s+лечени",
        r"(?:Хирургическое|Оперативное)\s+(?:лечение|вмешательство)",
        r"5\.\s+Тактика",
        r"Лечени[ея]\b",
    ],
    "medications": [
        r"Перечень\s+(?:основных|дополнительных)?\s+лекарственн",
        r"Медикаментозн(?:ое|ая)\s+терапи",
        r"Схемы?\s+(?:лечения|химиотерапии|терапии)",
    ],
    "surgery": [
        r"Хирургическ(?:ое|ие)\s+(?:лечение|вмешательства?|операции?)",
        r"Оперативн(?:ое|ые)\s+лечени",
    ],
    "complications": [
        r"Осложнени[яе]",
        r"побочн(?:ые|ое)\s+(?:эффект|действи|реакци)",
    ],
    "followup": [
        r"Дальнейшее\s+ведение",
        r"Диспансерн(?:ое|ое)\s+наблюдени",
        r"(?:Сроки|Схема)\s+наблюдени",
        r"наблюдение\s+(?:после|пациент)",
    ],
    "efficacy_indicators": [
        r"Индикатор[ыа]\s+эффективности",
        r"критери[яи]\s+эффективности",
    ],
    "procedure_methodology": [
        r"Методика\s+(?:выполнения|проведения)",
        r"Техника\s+(?:выполнения|операции|проведения)",
        r"(?:Основные\s+)?этапы\s+(?:операции|процедуры|вмешательства)",
    ],
    "preparation": [
        r"Подготовка\s+пациента",
        r"требовани[яе]\s+к\s+подготовке",
        r"предоперационн(?:ая|ое)\s+подготовка",
    ],
    "hospitalization": [
        r"Показани[яе]\s+для\s+госпитализаци",
        r"Госпитализаци[яи]",
    ],
    "developers": [
        r"(?:Список\s+)?(?:разработчиков|авторов)\s+протокола",
        r"Разработчики\b",
    ],
    "references": [
        r"(?:Список\s+)?(?:использованной|использованн\w+)\s+литератур",
        r"Библиографи[яи]",
        r"References\b",
    ],
}


# ── Структура данных ─────────────────────────────────────────────────────────

@dataclass
class ProtocolDocument:
    file_name:       str  = ""
    file_path:       str  = ""
    file_hash:       str  = ""
    page_count:      int  = 0
    char_count:      int  = 0
    is_scanned:      bool = False
    ocr_used:        bool = False
    parse_status:    str  = "ok"
    parse_errors:    list = field(default_factory=list)
    title:           str  = ""
    icd_codes:       list = field(default_factory=list)
    protocol_number: str  = ""
    approval_date:   str  = ""
    revision_date:   str  = ""
    specialty:       str  = ""
    sections:        dict = field(default_factory=dict)
    full_text:       str  = ""


# ── Утилиты ──────────────────────────────────────────────────────────────────

def file_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_blacklisted_section(section_name: str, section_text: str) -> bool:
    if section_name in SECTIONS_BLACKLIST:
        return True
    header = section_text[:200].lower()
    for pat in BLACKLIST_SECTION_HEADER_PATTERNS:
        if re.search(pat, header, re.IGNORECASE):
            return True
    return False


def is_blacklisted_line(line: str) -> tuple:
    line = line.strip()
    if len(line) < 10:
        return True, "короткая строка"
    for pattern, reason in BLACKLIST_LINE_PATTERNS:
        if re.search(pattern, line, re.IGNORECASE):
            return True, reason
    return False, ""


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
        blacklisted, _ = is_blacklisted_line(line)
        if not blacklisted:
            clean.append(line)
    return "\n".join(clean)


def is_scanned_pdf(pdf_path: Path, sample_pages: int = 3) -> bool:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages_to_check = min(sample_pages, len(pdf.pages))
            total_chars = 0
            for i in range(pages_to_check):
                text = pdf.pages[i].extract_text() or ""
                total_chars += len(text.strip())
            avg_chars = total_chars / max(pages_to_check, 1)
            return avg_chars < MIN_TEXT_PER_PAGE
    except Exception:
        return True


def extract_text_pdfplumber(pdf_path: Path) -> tuple:
    pages_text = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
                if text.strip():
                    pages_text.append(f"[Страница {i+1}]\n{text}")
        return "\n\n".join(pages_text), True
    except Exception:
        return "", False


def extract_text_ocr(pdf_path: Path) -> tuple:
    try:
        import pytesseract
        from PIL import Image
        import io

        doc = fitz.open(str(pdf_path))
        pages_text = []

        for i, page in enumerate(doc):
            mat      = fitz.Matrix(150 / 72, 150 / 72)
            pix      = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            img      = Image.open(io.BytesIO(img_bytes))
            ocr_text = pytesseract.image_to_string(img, lang="rus")
            if ocr_text.strip():
                pages_text.append(f"[Страница {i+1}]\n{ocr_text}")

        doc.close()
        return "\n\n".join(pages_text), True

    except ImportError:
        return "", False
    except Exception:
        return "", False


# ── Парсинг метаданных ────────────────────────────────────────────────────────

def extract_title(text: str) -> str:
    patterns = [
        r"КЛИНИЧЕСКИЙ ПРОТОКОЛ[^«»\n]*\n+([^\n]{10,200})",
        r"КЛИНИЧЕСКОГО ПРОТОКОЛА[^«»\n]*\n+([^\n]{10,200})",
        r"(?:ПРОТОКОЛ ДИАГНОСТИКИ|ПРОТОКОЛ ЛЕЧЕНИЯ|ПРОТОКОЛ МЕДИЦИНСКОГО)\s*\n+([^\n]{10,200})",
        r"\n([А-ЯЁA-Z][А-ЯЁA-Z\s\-,()]{9,149})\n",
    ]
    for pat in patterns:
        m = re.search(pat, text[:3000], re.IGNORECASE)
        if m:
            title = re.sub(r"\s+", " ", m.group(1).strip())
            if 10 < len(title) < 200:
                return title
    return ""


def extract_icd_codes(text: str) -> list:
    codes = []
    seen  = set()
    pattern = r"\b([A-Z]\d{2}(?:\.\d{1,2})?)\s{1,4}([А-ЯЁA-Za-zа-яё][^\n]{5,120})"
    for m in re.finditer(pattern, text[:8000]):
        code = m.group(1).strip()
        name = m.group(2).strip()
        if code not in seen and len(name) > 5:
            codes.append({"code": code, "name": name[:150]})
            seen.add(code)
    return codes[:50]


def extract_protocol_number(text: str) -> str:
    m = re.search(r"[Пп]ротокол\s*[№#No\.]*\s*(\d+)", text[:2000])
    return m.group(1) if m else ""


def extract_approval_date(text: str) -> str:
    m = re.search(
        r"от\s+[«\"']?(\d{1,2})[»\"']?\s+([а-яёА-ЯЁ]+)\s+(\d{4})\s+года",
        text[:2000]
    )
    return f"{m.group(1)} {m.group(2)} {m.group(3)}" if m else ""


def extract_specialty(text: str, title: str) -> str:
    combined = (title + " " + text[:500]).lower()
    specialties = {
        "онкология":             ["рак", "опухол", "онкол", "злокачеств", "карцином", "саркома"],
        "кардиология":           ["сердц", "инфаркт", "аритм", "сердечн", "коронар"],
        "гастроэнтерология":     ["желудок", "кишечник", "пищевод", "печень", "поджелудоч", "гастр"],
        "хирургия":              ["операц", "хирург", "резекц", "цистэктом", "миотом"],
        "реабилитация":          ["реабилитац", "восстановител", "физиотерап"],
        "акушерство/гинекология":["беременност", "роды", "матка", "яичник", "гинекол", "акушер"],
        "урология":              ["мочевой пузырь", "почк", "простат", "урол"],
        "эндокринология":        ["диабет", "щитовидн", "гормон", "эндокрин"],
        "неврология":            ["инсульт", "мозг", "нейрол", "нервн"],
        "пульмонология":         ["легк", "пневмон", "бронх", "дыхан"],
        "репродуктология":       ["эко", "бесплодие", "сперм", "эмбрион", "суррогат"],
        "инфекционные":          ["вирус", "инфекц", "COVID", "гепатит"],
    }
    for spec, keywords in specialties.items():
        if any(kw in combined for kw in keywords):
            return spec
    return "общая медицина"


def split_into_sections(text: str) -> dict:
    sections = {}
    anchors  = []

    for section_name, patterns in SECTION_PATTERNS.items():
        for pat in patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                line_start = text.rfind("\n", 0, m.start()) + 1
                anchors.append((line_start, section_name, m.group(0)))
                break

    seen_sections  = set()
    unique_anchors = []
    for pos, name, matched in sorted(anchors):
        if name not in seen_sections:
            unique_anchors.append((pos, name))
            seen_sections.add(name)

    unique_anchors.sort(key=lambda x: x[0])

    for i, (pos, name) in enumerate(unique_anchors):
        end_pos      = unique_anchors[i + 1][0] if i + 1 < len(unique_anchors) else len(text)
        section_text = text[pos:end_pos].strip()
        if len(section_text) > 20:
            sections[name] = section_text

    if len(sections) < 2:
        sections["full_text"] = text

    return sections


# ── Чанкинг ──────────────────────────────────────────────────────────────────

def text_to_chunks(
    text: str,
    doc_id: str,
    section_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list:
    # 1 токен ≈ 4 символа для русского
    char_size    = chunk_size * 4
    char_overlap = overlap * 4
    chunks       = []
    start        = 0
    chunk_idx    = 0

    while start < len(text):
        end = start + char_size

        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary == -1 or boundary < start + char_size // 2:
                boundary = text.rfind(". ", start, end)
            if boundary != -1 and boundary > start + char_size // 2:
                end = boundary + 1

        chunk_text = text[start:end].strip()
        if len(chunk_text) > 50:
            chunks.append({
                "chunk_id":      f"{doc_id}__{section_name}__{chunk_idx:04d}",
                "doc_id":        doc_id,
                "section":       section_name,
                "text":          chunk_text,
                "char_start":    start,
                "char_end":      end,
                "approx_tokens": len(chunk_text) // 4,
            })
            chunk_idx += 1

        start = end - char_overlap
        if start >= len(text):
            break

    return chunks


# ── Парсинг одного PDF ────────────────────────────────────────────────────────

def parse_single_pdf(pdf_path: Path) -> ProtocolDocument:
    doc = ProtocolDocument(
        file_name=pdf_path.name,
        file_path=str(pdf_path),
        file_hash=file_hash(pdf_path),
    )

    try:
        scanned    = is_scanned_pdf(pdf_path)
        doc.is_scanned = scanned

        if not scanned:
            text, ok = extract_text_pdfplumber(pdf_path)
            if not ok or len(text.strip()) < 100:
                text, ok     = extract_text_ocr(pdf_path)
                doc.ocr_used = True
        else:
            text, ok     = extract_text_ocr(pdf_path)
            doc.ocr_used = True

        if not ok or not text.strip():
            doc.parse_status = "failed"
            doc.parse_errors.append("Не удалось извлечь текст")
            return doc

        try:
            with pdfplumber.open(pdf_path) as pdf:
                doc.page_count = len(pdf.pages)
        except Exception:
            doc.page_count = 0

        doc.full_text  = text
        doc.char_count = len(text)

        doc.title           = extract_title(text)
        doc.icd_codes       = extract_icd_codes(text)
        doc.protocol_number = extract_protocol_number(text)
        doc.approval_date   = extract_approval_date(text)
        doc.specialty       = extract_specialty(text, doc.title)
        doc.sections        = split_into_sections(text)

        n_sections = len(doc.sections)
        if n_sections < 2:
            doc.parse_status = "partial"
            doc.parse_errors.append(f"Найдено только {n_sections} секций")
        elif not doc.title:
            doc.parse_status = "partial"
            doc.parse_errors.append("Не удалось определить заголовок")

    except Exception as e:
        doc.parse_status = "failed"
        doc.parse_errors.append(str(e))

    return doc


# ── Построение FAISS индекса ─────────────────────────────────────────────────

def build_rag_index(chunks_jsonl_path: Path, index_dir: Path):
    """
    Строим FAISS индекс из JSONL файла чанков.
    Запускается ПОСЛЕ завершения всех дочерних процессов парсинга.
    Segfault на macOS был из-за конфликта fork + PyTorch в одном процессе.
    """
    try:
        import numpy as np
        import faiss
        import pickle
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print(f"[RAG] Пропускаем построение индекса: {e}")
        print("      pip install faiss-cpu sentence-transformers")
        return

    if not chunks_jsonl_path.exists():
        print(f"[RAG] Файл чанков не найден: {chunks_jsonl_path}")
        return

    # Считаем количество чанков
    total_chunks = 0
    with open(chunks_jsonl_path, encoding="utf-8") as f:
        for _ in f:
            total_chunks += 1

    if total_chunks == 0:
        print("[RAG] Нет чанков для индексации")
        return

    print(f"\n[RAG] Индексируем {total_chunks} чанков...")
    print(f"[RAG] Модель: {EMBEDDING_MODEL}, устройство: {EMBEDDING_DEVICE}")

    # Загружаем модель только здесь — после завершения ProcessPoolExecutor
    # На macOS fork + PyTorch = segfault если модель загружена до fork
    model = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
    model.max_seq_length = EMBEDDING_MAX_SEQ

    # Определяем размерность
    test_emb = model.encode(
        ["тест"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    dim = test_emb.shape[1]
    print(f"[RAG] Размерность: {dim}, max_seq: {EMBEDDING_MAX_SEQ}, batch: {EMBEDDING_BATCH}")

    # FAISS индекс
    index = faiss.IndexFlatIP(dim)

    all_chunk_meta  = []
    all_chunk_texts = []

    index_dir.mkdir(parents=True, exist_ok=True)

    batch_texts = []
    batch_meta  = []

    pbar = tqdm(total=total_chunks, desc="Encoding chunks")

    with open(chunks_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            chunk = json.loads(line)
            text  = chunk.get("text", "")

            batch_texts.append(f"passage: {text}")
            batch_meta.append({k: v for k, v in chunk.items() if k != "text"})
            all_chunk_texts.append(text)

            if len(batch_texts) >= EMBEDDING_BATCH:
                emb = model.encode(
                    batch_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ).astype(np.float32)

                index.add(emb)
                all_chunk_meta.extend(batch_meta)

                batch_texts = []
                batch_meta  = []
                pbar.update(EMBEDDING_BATCH)

    # Последний неполный батч
    if batch_texts:
        emb = model.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        index.add(emb)
        all_chunk_meta.extend(batch_meta)
        pbar.update(len(batch_texts))

    pbar.close()

    # Сохраняем индекс
    faiss.write_index(index, str(index_dir / "protocols.index"))

    with open(index_dir / "chunk_meta.pkl", "wb") as f:
        pickle.dump(all_chunk_meta, f)

    with open(index_dir / "chunk_texts.json", "w", encoding="utf-8") as f:
        json.dump(all_chunk_texts, f, ensure_ascii=False)

    model_config = {
        "model_name":     EMBEDDING_MODEL,
        "device":         EMBEDDING_DEVICE,
        "max_seq_length": EMBEDDING_MAX_SEQ,
        "dimension":      dim,
        "total_chunks":   len(all_chunk_meta),
    }
    with open(index_dir / "model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)

    print(f"\n[RAG] Готово: {len(all_chunk_meta)} чанков, dim={dim}")


def main():
    for d in [JSON_DIR, TEXT_DIR, CHUNKS_DIR, INDEX_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    log_file = LOG_DIR / f"parse_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ]
    )
    logger = logging.getLogger(__name__)

    pdf_files = sorted(INPUT_DIR.rglob("*.pdf"))
    if not pdf_files:
        logger.error(f"PDF файлы не найдены в {INPUT_DIR}")
        return

    logger.info(f"Найдено PDF файлов: {len(pdf_files)}")

    cache_file       = OUTPUT_BASE / "parse_cache.json"
    processed_hashes = set()
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            processed_hashes = set(json.load(f))
        logger.info(f"Уже обработано (из кэша): {len(processed_hashes)} файлов")

    to_process = [p for p in pdf_files if file_hash(p) not in processed_hashes]
    logger.info(f"Нужно обработать: {len(to_process)} файлов")

    stats = {
        "total": len(pdf_files), "processed": 0,
        "ok": 0, "partial": 0, "failed": 0,
        "scanned": 0, "ocr_used": 0,
        "total_pages": 0, "total_chars": 0,
    }

    all_chunks_jsonl     = OUTPUT_BASE / "all_chunks.jsonl"
    total_chunks_written = 0

    # ── БЛОК 1: Парсинг PDF ──────────────────────────────────────────────────
    # ProcessPoolExecutor закрывается ПОЛНОСТЬЮ до запуска encode.
    # Это критично на macOS — fork + PyTorch в одном процессе = segfault.

    chunks_file_handle = open(all_chunks_jsonl, "a", encoding="utf-8")

    try:
        # with-блок гарантирует что все дочерние процессы завершены
        # до того как мы выйдем из него и перейдём к encode
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(parse_single_pdf, p): p for p in to_process}
            pbar    = tqdm(total=len(to_process), desc="Парсинг PDF", unit="файл")

            for future in as_completed(futures):
                pdf_path = futures[future]
                try:
                    doc = future.result(timeout=120)
                except Exception as e:
                    logger.error(f"КРИТИЧЕСКАЯ ОШИБКА {pdf_path.name}: {e}")
                    stats["failed"] += 1
                    pbar.update(1)
                    continue

                stats["processed"] += 1
                stats[doc.parse_status] += 1
                if doc.is_scanned:
                    stats["scanned"] += 1
                if doc.ocr_used:
                    stats["ocr_used"] += 1
                stats["total_pages"] += doc.page_count
                stats["total_chars"] += doc.char_count

                if doc.parse_status == "failed":
                    logger.warning(f"FAILED: {doc.file_name} — {doc.parse_errors}")
                    pbar.update(1)
                    continue

                # Сохраняем JSON метаданных
                doc_dict         = asdict(doc)
                doc_dict_no_text = {k: v for k, v in doc_dict.items() if k != "full_text"}
                json_path        = JSON_DIR / f"{pdf_path.stem}.json"
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(doc_dict_no_text, f, ensure_ascii=False, indent=2)

                # Сохраняем plain text
                if doc.full_text:
                    text_path = TEXT_DIR / f"{pdf_path.stem}.txt"
                    with open(text_path, "w", encoding="utf-8") as f:
                        f.write(doc.full_text)

                # Генерируем чанки → пишем в JSONL сразу
                doc_id     = pdf_path.stem
                doc_chunks = []

                if doc.sections:
                    for sec_name, sec_text in doc.sections.items():
                        if is_blacklisted_section(sec_name, sec_text):
                            continue
                        if len(sec_text) > 100:
                            sec_chunks = text_to_chunks(sec_text, doc_id, sec_name)
                            doc_chunks.extend(sec_chunks)
                elif doc.full_text:
                    doc_chunks = text_to_chunks(doc.full_text, doc_id, "full")

                for ch in doc_chunks:
                    ch["doc_title"]    = doc.title
                    ch["icd_codes"]    = [c["code"] for c in doc.icd_codes]
                    ch["specialty"]    = doc.specialty
                    ch["file_name"]    = doc.file_name
                    ch["protocol_num"] = doc.protocol_number
                    chunks_file_handle.write(
                        json.dumps(ch, ensure_ascii=False) + "\n"
                    )
                    total_chunks_written += 1

                if doc_chunks:
                    chunks_path = CHUNKS_DIR / f"{pdf_path.stem}_chunks.jsonl"
                    with open(chunks_path, "w", encoding="utf-8") as f:
                        for ch in doc_chunks:
                            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

                processed_hashes.add(doc.file_hash)
                with open(cache_file, "w") as f:
                    json.dump(list(processed_hashes), f)

                pbar.set_postfix({
                    "ok":      stats["ok"],
                    "partial": stats["partial"],
                    "failed":  stats["failed"],
                    "chunks":  total_chunks_written,
                })
                pbar.update(1)

            pbar.close()

        # ProcessPoolExecutor здесь уже полностью закрыт —
        # все дочерние процессы завершены, семафоры освобождены

    finally:
        chunks_file_handle.close()

    logger.info(
        f"Всего чанков записано: {total_chunks_written} → {all_chunks_jsonl}"
    )

    # ── БЛОК 2: Encode + FAISS ───────────────────────────────────────────────
    # Запускаем ТОЛЬКО после полного завершения ProcessPoolExecutor.
    # На macOS это обязательно — иначе segfault из-за fork + PyTorch.
    # Небольшая пауза чтобы OS полностью очистила forked процессы.
    
    import subprocess
    import sys

    encode_script = OUTPUT_BASE / "_run_encode.py"
    with open(encode_script, "w", encoding="utf-8") as f:
        f.write(f"""
import sys
sys.path.insert(0, r"{ROOT_DIR}")
from pathlib import Path
from scripts.parse_protocols import build_rag_index, INDEX_DIR, OUTPUT_BASE
all_chunks_jsonl = OUTPUT_BASE / "all_chunks.jsonl"
build_rag_index(all_chunks_jsonl, INDEX_DIR)
""")

    logger.info("Запускаем encode в отдельном процессе...")
    result = subprocess.run(
        [sys.executable, str(encode_script)],
        check=False
    )
    if result.returncode != 0:
        logger.error(f"Encode завершился с ошибкой: код {result.returncode}")
    else:
        logger.info("Encode завершён успешно")

    # Финальный отчёт
    stats_path = OUTPUT_BASE / "parse_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("ИТОГИ ПАРСИНГА:")
    logger.info(f"  Всего файлов:        {stats['total']}")
    logger.info(f"  Обработано:          {stats['processed']}")
    logger.info(f"  Успешно (ok):        {stats['ok']}")
    logger.info(f"  Частично (partial):  {stats['partial']}")
    logger.info(f"  Ошибка (failed):     {stats['failed']}")
    logger.info(f"  Сканированных PDF:   {stats['scanned']}")
    logger.info(f"  Использовали OCR:    {stats['ocr_used']}")
    logger.info(f"  Всего страниц:       {stats['total_pages']}")
    logger.info(f"  Всего символов:      {stats['total_chars']:,}")
    logger.info(f"  Всего чанков (RAG):  {total_chunks_written:,}")
    logger.info(f"  Лог сохранён:        {log_file}")
    logger.info("=" * 60)

# ── RAG поиск (для inference_pipeline.py) ────────────────────────────────────

class ProtocolRAG:
    """
    Поиск по индексу протоколов МЗ РК.
    Используется в inference_pipeline.py.
    """
    def __init__(self, index_dir: str = None):
        import faiss
        import pickle

        if index_dir is None:
            index_dir = str(ROOT_DIR / "data" / "processed" / "protocols" / "index")

        self.index_dir = Path(index_dir)

        self.index = faiss.read_index(str(self.index_dir / "protocols.index"))

        with open(self.index_dir / "chunk_meta.pkl", "rb") as f:
            self.chunk_meta = pickle.load(f)

        with open(self.index_dir / "chunk_texts.json", encoding="utf-8") as f:
            self.chunk_texts = json.load(f)

        # Читаем конфиг модели которая использовалась при построении индекса
        config_path = self.index_dir / "model_config.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            model_name    = config.get("model_name",    EMBEDDING_MODEL)
            device        = config.get("device",        EMBEDDING_DEVICE)
            max_seq       = config.get("max_seq_length", EMBEDDING_MAX_SEQ)
        else:
            model_name = EMBEDDING_MODEL
            device     = EMBEDDING_DEVICE
            max_seq    = EMBEDDING_MAX_SEQ

        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq

        print(f"[RAG] Загружен индекс: {len(self.chunk_meta)} чанков")
        print(f"[RAG] Модель: {model_name}, устройство: {device}")

    def search(self, query: str, top_k: int = 5,
               filter_specialty: str = None) -> list:
        import numpy as np

        query_emb = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        k_search         = top_k * 3 if filter_specialty else top_k
        scores, indices  = self.index.search(query_emb, k_search)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= len(self.chunk_meta):
                continue
            meta          = dict(self.chunk_meta[idx])
            meta["text"]  = self.chunk_texts[idx]
            meta["score"] = float(score)

            if filter_specialty and meta.get("specialty") != filter_specialty:
                continue

            results.append(meta)
            if len(results) >= top_k:
                break

        return results

    def get_protocol_context(self, entities: list, top_k: int = 3) -> str:
        query_parts = [
            e["text"] for e in entities
            if e.get("label") in ("DISEASE", "PROCEDURE", "SYMPTOM")
        ]
        if not query_parts:
            return ""

        query   = " ".join(query_parts[:5])
        results = self.search(query, top_k=top_k)

        context_parts = []
        for r in results:
            section = r.get("section", "")
            title   = r.get("doc_title", "")
            text    = r.get("text", "")[:800]
            context_parts.append(
                f"[Протокол: {title}, Секция: {section}]\n{text}"
            )

        return "\n\n---\n\n".join(context_parts)
    
if __name__ == "__main__":
    # Для macOS spawn безопаснее чем fork с PyTorch
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()