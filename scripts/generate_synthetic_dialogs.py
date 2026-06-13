# scripts/02_generate_synthetic_dialogs.py
"""
Генерирует синтетические диалоги врач-пациент из всех протоколов МЗ РК.
Использует универсальный llm_client (gemini/groq/openrouter/anthropic).
"""
import json
import re
import sys
import time
from pathlib import Path

# Добавляем корень проекта в путь чтобы импортировать llm_client
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.llm_client import call_llm

# ── Пути ────────────────────────────────────────────────────────
PROTOCOLS_JSON_DIR = ROOT_DIR / "data" / "processed" / "protocols" / "json"
OUTPUT_DIR         = ROOT_DIR / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Промпты ──────────────────────────────────────────────────────
DIALOG_SYSTEM_PROMPT = """Ты генератор синтетических медицинских диалогов врач-пациент.
Генерируй ТОЛЬКО JSON без markdown и пояснений.
Формат:
{
  "turns": [
    {"speaker": "Врач", "text": "..."},
    {"speaker": "Пациент", "text": "..."}
  ],
  "structured_note": {
    "chief_complaint": "...",
    "history_of_present_illness": "...",
    "physical_examination": "...",
    "assessment": "...",
    "plan": "...",
    "patient_education": "...",
    "follow_up": "..."
  }
}"""

SCENARIO_DESCRIPTIONS = {
    "initial_consultation": (
        "Первичная консультация. Врач выясняет симптомы, историю болезни, "
        "объясняет диагноз и предлагает лечение согласно протоколу."
    ),
    "pre_op_check": (
        "Предоперационная проверка. Врач уточняет готовность пациента: "
        "анализы, отмена препаратов, подготовка, согласие на вмешательство."
    ),
    "post_op_followup": (
        "Послеоперационный осмотр. Врач оценивает состояние пациента, "
        "интерпретирует результаты контрольных исследований."
    ),
    "complication_management": (
        "Пациент обращается с жалобами после вмешательства. "
        "Врач оценивает возможные осложнения и назначает лечение."
    ),
    "contraindication_discussion": (
        "Врач объясняет пациенту противопоказания к основному методу лечения "
        "и предлагает альтернативу."
    ),
}


def load_protocol_context(protocol_json_path: Path) -> dict:
    """Загружаем структуру протокола из JSON для генерации диалога."""
    with open(protocol_json_path, encoding="utf-8") as f:
        doc = json.load(f)

    # Собираем контекст из нужных секций
    sections = doc.get("sections", {})
    context_parts = {}

    for sec_name in ["indications", "contraindications", "complaints",
                     "definition", "medications", "complications",
                     "procedure_methodology", "preparation"]:
        text = sections.get(sec_name, "")
        if text and len(text) > 50:
            # Берём первые 300 символов секции
            context_parts[sec_name] = text[:300].strip()

    return {
        "title":       doc.get("title", ""),
        "icd_codes":   doc.get("icd_codes", []),
        "specialty":   doc.get("specialty", ""),
        "context":     context_parts,
        "file_name":   doc.get("file_name", ""),
    }


def generate_dialog(protocol: dict, scenario_type: str) -> dict:
    """Генерируем один диалог через llm_client."""
    title    = protocol["title"] or "Медицинский протокол"
    icd_list = ", ".join([c["code"] for c in protocol["icd_codes"][:3]])
    scenario = SCENARIO_DESCRIPTIONS.get(
        scenario_type, SCENARIO_DESCRIPTIONS["initial_consultation"]
    )

    # Контекст из секций протокола
    context_text = ""
    for sec_name, sec_text in protocol["context"].items():
        context_text += f"\n{sec_name}: {sec_text}\n"

    user_prompt = f"""Сгенерируй реалистичный диалог врач-пациент на русском языке.

Протокол: {title}
Коды МКБ: {icd_list}
Специальность: {protocol['specialty']}
Сценарий: {scenario}

Контекст из протокола:{context_text}

Требования:
- 6-10 реплик (строгое чередование Врач/Пациент, начинает Врач)
- Врач использует профессиональные термины но объясняет их пациенту
- Пациент задаёт реалистичные вопросы, выражает беспокойство или непонимание
- Упоминай конкретные детали из контекста протокола
- structured_note заполни строго по итогам диалога
"""

    raw = call_llm(DIALOG_SYSTEM_PROMPT, user_prompt,
               max_tokens=3000, temperature=0.7)

    # Убираем thinking блоки (Qwen3, DeepSeek R1)
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)

    # Убираем markdown если модель добавила
    raw = re.sub(r"```json\s*|```\s*", "", raw).strip()

    # Чиним частые ошибки JSON от моделей
    raw = re.sub(r",\s*}", "}", raw)              # trailing comma перед }
    raw = re.sub(r",\s*]", "]", raw)              # trailing comma перед ]
    raw = re.sub(r"[\x00-\x1f\x7f]", " ", raw)   # control characters

    # Если JSON обрезан — пробуем достроить
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Пробуем найти валидный JSON внутри ответа
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-protocols", type=int, default=None,
        help="Ограничить количество протоколов (для теста)"
    )
    parser.add_argument(
        "--scenarios-per-protocol", type=int, default=2,
        help="Сколько сценариев на один протокол (1-5, default=2)"
    )
    args = parser.parse_args()

    # Проверяем что протоколы спарсены
    if not PROTOCOLS_JSON_DIR.exists():
        print(f"[ERROR] Папка не найдена: {PROTOCOLS_JSON_DIR}")
        print("Сначала запусти: python scripts/00_parse_protocols.py")
        return

    protocol_files = sorted(PROTOCOLS_JSON_DIR.glob("*.json"))
    if args.max_protocols:
        protocol_files = protocol_files[:args.max_protocols]

    print(f"Протоколов для генерации диалогов: {len(protocol_files)}")

    # Какие сценарии использовать
    all_scenarios = list(SCENARIO_DESCRIPTIONS.keys())
    scenarios_to_use = all_scenarios[:args.scenarios_per_protocol]

    all_dialogs = []
    output_path = OUTPUT_DIR / "dialogs_ru.json"

    # Загружаем уже сгенерированные (для возобновления после остановки)
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            all_dialogs = json.load(f)
        print(f"Уже сгенерировано: {len(all_dialogs)} диалогов, продолжаем...")

    already_done = {d.get("source_file", "") + d.get("scenario_type", "")
                    for d in all_dialogs}

    for pf in protocol_files:
        protocol = load_protocol_context(pf)

        if not protocol["title"]:
            print(f"  [SKIP] {pf.name} — нет заголовка")
            continue

        for scenario in scenarios_to_use:
            key = pf.name + scenario
            if key in already_done:
                continue

            try:
                dialog = generate_dialog(protocol, scenario)
                dialog["scenario_type"]  = scenario
                dialog["source_file"]    = pf.name
                dialog["protocol_title"] = protocol["title"]
                dialog["icd_codes"]      = [c["code"] for c in protocol["icd_codes"]]
                dialog["specialty"]      = protocol["specialty"]
                dialog["id"]             = f"{pf.stem}__{scenario}"

                all_dialogs.append(dialog)
                print(f"  [OK] {pf.name[:40]} | {scenario}")

            except json.JSONDecodeError as e:
                print(f"  [WARN] {pf.name} | {scenario}: JSON parse error: {e}")
            except Exception as e:
                print(f"  [ERROR] {pf.name} | {scenario}: {e}")

            # Сохраняем после каждого диалога — защита от падений
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(all_dialogs, f, ensure_ascii=False, indent=2)

            time.sleep(15)  # rate limit

    print(f"\nИтого сгенерировано: {len(all_dialogs)} диалогов")
    print(f"Сохранено в: {output_path}")


if __name__ == "__main__":
    main()