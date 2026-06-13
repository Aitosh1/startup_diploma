# scripts/llm_client.py
"""
Универсальный клиент для LLM — переключается через .env
LLM_PROVIDER = gemini | groq | openrouter | anthropic
"""

import os
import re
from pathlib import Path

# Загружаем .env из корня проекта
def _load_dotenv():
    env_path = Path(__file__).parent.parent / ".env"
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

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")


def call_llm(system_prompt: str, user_prompt: str,
             max_tokens: int = 4096, temperature: float = 0.3) -> str:
    if LLM_PROVIDER == "gemini":
        return _call_gemini(system_prompt, user_prompt, max_tokens, temperature)
    elif LLM_PROVIDER == "groq":
        return _call_groq(system_prompt, user_prompt, max_tokens, temperature)
    elif LLM_PROVIDER == "openrouter":
        return _call_openrouter(system_prompt, user_prompt, max_tokens, temperature)
    elif LLM_PROVIDER == "anthropic":
        return _call_anthropic(system_prompt, user_prompt, max_tokens, temperature)
    else:
        raise ValueError(f"Неизвестный провайдер: {LLM_PROVIDER}")


def _call_gemini(system_prompt, user_prompt, max_tokens, temperature):
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel(
        model_name=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
        system_instruction=system_prompt,
    )
    response = model.generate_content(
        user_prompt,
        generation_config=genai.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
    )
    return response.text.strip()


def _call_groq(system_prompt, user_prompt, max_tokens, temperature):
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def _call_openrouter(system_prompt, user_prompt, max_tokens, temperature):
    import time
    from openai import OpenAI
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    models_to_try = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "google/gemma-4-31b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "deepseek/deepseek-v4-flash:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    ]

    for model in models_to_try:
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if not content or not content.strip():
                    print(f"    [EMPTY] {model} вернул пустой ответ, пробуем следующую модель")
                    break  # переходим к следующей модели
                return content.strip()

            except Exception as e:
                err = str(e)
                if "429" in err:
                    if attempt < 2:
                        wait = 35 * (attempt + 1)
                        print(f"    [RATE LIMIT] {model}, ждём {wait}s...")
                        time.sleep(wait)
                    else:
                        print(f"    [SKIP] {model} rate-limited, следующая модель")
                        break  # следующая модель
                elif "404" in err:
                    print(f"    [404] {model} недоступна, следующая модель")
                    break
                else:
                    raise

    raise RuntimeError("Все модели недоступны или вернули пустой ответ")

def _call_anthropic(system_prompt, user_prompt, max_tokens, temperature):
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text.strip()