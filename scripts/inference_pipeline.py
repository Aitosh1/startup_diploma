# scripts/11_inference_pipeline.py
"""
Полный пайплайн: аудио → структурированный протокол
"""
import json
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    AutoModelForCausalLM, pipeline
)
from peft import PeftModel
import sys
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Импортируем наши модули
from scripts.icd10_normalization import ICD10Normalizer

NOTE_SECTIONS_RU = {
    "chief_complaint": "Жалобы",
    "history_of_present_illness": "История болезни",
    "physical_examination": "Физикальный осмотр",
    "assessment": "Оценка состояния / Диагноз",
    "plan": "План лечения",
    "patient_education": "Образование пациента",
    "follow_up": "Наблюдение",
}

class MedicalPipeline:
    def __init__(
            self,
            ner_model_path: str = None,
            note_gen_model_path: str = None,
            base_qwen_model: str = "Qwen/Qwen2.5-7B-Instruct",
            use_asr: bool = False
            ):
        if ner_model_path is None:
            ner_model_path = str(
                ROOT_DIR / "models" / "ner_rubio" / "best_model"
                )
        if note_gen_model_path is None:
            note_gen_model_path = str(
                ROOT_DIR / "models" / "qwen_note_gen" / "lora_adapters"
                )
        
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        # NER модель
        print("Loading NER model...")

        self.ner_pipeline = pipeline(
            "ner",
            model=ner_model_path,
            tokenizer=ner_model_path,
            aggregation_strategy="simple",
            device=0 if self.device == "cuda" else -1,
            )

        # ICD-10 нормализатор
        print("Loading ICD-10 normalizer...")

        self.normalizer = ICD10Normalizer()
        self.normalizer.build_index()

        # Note Generation модель
        print("Loading Note Generation model...")

        self.note_tokenizer = AutoTokenizer.from_pretrained(
            note_gen_model_path,
            trust_remote_code=True
            )

        base_model = AutoModelForCausalLM.from_pretrained(
            base_qwen_model,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            )

        self.note_model = PeftModel.from_pretrained(
            base_model,
            note_gen_model_path
            )

        self.note_model.eval()

        # ASR (опционально)
        if use_asr:
            print("Loading ASR + diarization...")
            
            from scripts.diarization import (
                load_asr_pipeline,
                DiarizationPipeline
                )

            self.asr_processor, self.asr_model, _ = load_asr_pipeline(
                str(ROOT_DIR / "models" / "whisper_lora_ru_kz" / "lora_adapters")
                )
    
    def extract_entities(self, text: str) -> list:
        """NER + ICD-10 нормализация."""
        raw_entities = self.ner_pipeline(text)
        entities = [
            {
                "text": e["word"],
                "label": e["entity_group"],
                "score": round(e["score"], 3),
                "start": e["start"],
                "end": e["end"],
            }
            for e in raw_entities if e["score"] > 0.7
        ]
        return self.normalizer.normalize_ner_output(entities)
    
    def generate_note(self, dialogue_turns: list) -> dict:
        """Генерация клинической заметки из диалога."""
        dialogue_text = "\n".join([
            f"{turn.get('role', turn.get('speaker', 'Unknown'))}: {turn['text']}"
            for turn in dialogue_turns
        ])
        
        system_prompt = """Ты медицинский ассистент. По диалогу составь структурированную 
клиническую заметку в JSON формате с ключами: chief_complaint, 
history_of_present_illness, physical_examination, assessment, plan, 
patient_education, follow_up. Отвечай ТОЛЬКО JSON."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Диалог:\n{dialogue_text}"},
        ]
        
        text = self.note_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.note_tokenizer(text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.note_model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.note_tokenizer.eos_token_id,
            )
        
        generated = self.note_tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )
        
        # Парсим JSON
        import re
        generated = re.sub(r"```json\s*|```\s*", "", generated).strip()
        try:
            return json.loads(generated)
        except json.JSONDecodeError:
            return {"raw_output": generated, "parse_error": True}
    
    def validate_note(self, note: dict, entities: list) -> dict:
        """Слой валидации: проверка консистентности и соответствия протоколу."""
        issues = []
        
        # Проверяем наличие всех секций
        for section in NOTE_SECTIONS_RU.keys():
            if section not in note or not note[section]:
                issues.append(f"Пустая секция: {NOTE_SECTIONS_RU[section]}")
        
        # Проверяем что диагноз содержит ICD-10 код
        diseases = [e for e in entities if e.get("label") == "DISEASE" 
                    and "icd10_code" in e]
        if diseases and note.get("assessment"):
            top_disease = diseases[0]
            note["icd10_primary"] = {
                "code": top_disease["icd10_code"],
                "description": top_disease["icd10_description"],
                "confidence": top_disease.get("icd10_confidence", 0),
            }
        elif not diseases:
            issues.append("Не удалось идентифицировать основной диагноз")
        
        return {
            "note": note,
            "validation_passed": len(issues) == 0,
            "issues": issues,
            "entities_count": len(entities),
            "icd10_mapped": len([e for e in entities if "icd10_code" in e]),
        }
    
    def process_dialogue(self, dialogue_turns: list) -> dict:
        """Основной метод: диалог → полный структурированный протокол."""
        full_text = " ".join([t["text"] for t in dialogue_turns])
        
        print("Extracting medical entities...")
        entities = self.extract_entities(full_text)
        
        print("Generating clinical note...")
        note = self.generate_note(dialogue_turns)
        
        print("Validating output...")
        result = self.validate_note(note, entities)
        
        result["entities"] = entities
        result["source_dialogue"] = dialogue_turns
        
        return result

def format_structured_report(result: dict) -> str:
    """Форматирование итогового протокола для вывода."""
    note = result.get("note", {})
    entities = result.get("entities", [])
    validation = result.get("validation_passed", False)
    
    output = ["="*70, "СТРУКТУРИРОВАННЫЙ КЛИНИЧЕСКИЙ ПРОТОКОЛ", "="*70]
    
    for key, label in NOTE_SECTIONS_RU.items():
        content = note.get(key, "—")
        output.append(f"\n{label.upper()}:")
        output.append(content if content else "—")
    
    if "icd10_primary" in note:
        icd = note["icd10_primary"]
        output.append(f"\nОСНОВНОЙ ДИАГНОЗ (ICD-10):")
        output.append(f"  {icd['code']} — {icd['description']}")
        output.append(f"  Уверенность: {icd['confidence']:.2%}")
    
    output.append(f"\nМЕДИЦИНСКИЕ СУЩНОСТИ ({len(entities)}):")
    for e in entities[:10]:
        line = f"  [{e['label']}] {e['text']}"
        if "icd10_code" in e:
            line += f" → {e['icd10_code']}"
        output.append(line)
    
    output.append(f"\nВАЛИДАЦИЯ: {'✓ ПРОШЛА' if validation else '⚠ ЕСТЬ ЗАМЕЧАНИЯ'}")
    if not validation:
        for issue in result.get("issues", []):
            output.append(f"  • {issue}")
    
    return "\n".join(output)

if __name__ == "__main__":
    # Демо с тестовым диалогом
    test_dialogue = [
        {"role": "Пациент", 
         "text": "Доктор, у меня уже год проблемы с глотанием. Еда как будто застревает в горле."},
        {"role": "Врач", 
         "text": "Расскажите подробнее. Это происходит с твёрдой едой, жидкостью, или с обоими?"},
        {"role": "Пациент", 
         "text": "Сначала только с твёрдой, но теперь и с жидкостью тоже. Иногда возвращается обратно."},
        {"role": "Врач", 
         "text": "Это называется дисфагия и регургитация — классические признаки ахалазии кардии. "
                 "Нам нужна эзофагогастроскопия и рентгеноскопия с барием для подтверждения."},
        {"role": "Пациент", 
         "text": "А что потом? Это лечится?"},
        {"role": "Врач", 
         "text": "Да, мы рекомендуем ПОЭМ — пероральную эндоскопическую миотомию. "
                 "Эффективность более 90%. Необходима предоперационная подготовка: "
                 "анализы крови, ЭКГ, отмена антикоагулянтов за 5 дней."},
    ]
    
    print("Initializing pipeline...")
    med_pipeline = MedicalPipeline(use_asr=False)
    
    result = med_pipeline.process_dialogue(test_dialogue)
    report = format_structured_report(result)
    print(report)
    
    # Сохраняем
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "demo_output.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)