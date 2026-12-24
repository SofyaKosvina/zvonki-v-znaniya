"""Загрузка промптов и служебные сообщения пользователя."""
from __future__ import annotations

from pathlib import Path

from .config import Settings


def load_prompt(settings: Settings, filename: str) -> str:
    """Читает файл промпта из каталога prompts."""
    p = Path(settings.prompts_dir) / filename
    if not p.exists():
        raise FileNotFoundError(f"Не найден файл промпта: {p}")
    return p.read_text(encoding="utf-8")


def load_extract_prompt(settings: Settings) -> str:
    """Загружает промпт map-этапа: извлечение пар в JSON."""
    return load_prompt(settings, "extract_prompt.txt")


def load_contradictions_prompt(settings: Settings) -> str:
    """Загружает промпт LLM-судьи по кандидатам в противоречия."""
    return load_prompt(settings, "contradictions_prompt.txt")


def load_final_recommendations_prompt(settings: Settings) -> str:
    """Загружает промпт финальной генерации рекомендаций."""
    return load_prompt(settings, "recommendations_prompt.txt")


def build_extract_message(part_i: int, part_n: int, batch_text: str) -> str:
    """Пользовательское сообщение map-этапа с просьбой вернуть JSON-пары."""
    return (
        f"ВХОДНЫЕ ДАННЫЕ: часть {part_i} из {part_n}.\n\n"
        f"{batch_text}\n\n"
        "Извлеки содержательные пары «вопрос — ответ» строго по инструкции и верни один JSON-объект {\"pairs\": [...]} без текста вокруг."
    )
