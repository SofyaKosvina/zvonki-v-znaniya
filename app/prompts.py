"""Загрузка промптов и служебные сообщения пользователя."""
from __future__ import annotations

from pathlib import Path

from .config import Settings


def load_prompt(settings: Settings, filename: str, fallback_file: str | None = None) -> str:
    """Читает файл промпта из каталога prompts (с запасным именем файла)."""
    p = Path(settings.prompts_dir) / filename
    if not p.exists() and fallback_file:
        alt = Path(settings.prompts_dir) / fallback_file
        if alt.exists():
            p = alt
    if not p.exists():
        raise FileNotFoundError(f"Не найден файл промпта: {p}")
    return p.read_text(encoding="utf-8")


def load_system_prompt(settings: Settings) -> str:
    """Загружает системный промпт обработки расшифровок."""
    return load_prompt(settings, "system_prompt.txt")


def load_reduce_prompt(settings: Settings) -> str:
    """Загружает промпт склейки батчей (reduce)."""
    return load_prompt(settings, "reduce_prompt_draft.txt", "reduce_prompt.txt")


def load_reduce_decisions_prompt(settings: Settings) -> str:
    """Загружает промпт компактной склейки решений (reduce только решений)."""
    return load_prompt(settings, "reduce_decisions_prompt.txt")


def load_recommendations_prompt(settings: Settings) -> str:
    """Загружает промпт сведения (дедупликации) рекомендаций после reduce."""
    return load_prompt(settings, "consolidate_recommendations_prompt.txt")


def load_recommendations_group_prompt(settings: Settings) -> str:
    """Загружает промпт частичного (иерархического) сведения рекомендаций на больших корпусах."""
    return load_prompt(settings, "consolidate_recommendations_group_prompt.txt")


def load_v2_extract_prompt(settings: Settings) -> str:
    """Загружает промпт V2 map-этапа: извлечение пар в JSON."""
    return load_prompt(settings, "v2_extract_prompt.txt")


def load_v2_contradictions_prompt(settings: Settings) -> str:
    """Загружает промпт V2 LLM-судьи по кандидатам в противоречия."""
    return load_prompt(settings, "v2_contradictions_prompt.txt")


def load_v2_recommendations_prompt(settings: Settings) -> str:
    """Загружает промпт V2 финальной генерации рекомендаций."""
    return load_prompt(settings, "v2_recommendations_prompt.txt")


def build_v2_corpus_message(part_i: int, part_n: int, batch_text: str) -> str:
    """Пользовательское сообщение V2 map-этапа с просьбой вернуть JSON-пары."""
    return (
        f"ВХОДНЫЕ ДАННЫЕ: часть {part_i} из {part_n}.\n\n"
        f"{batch_text}\n\n"
        "Извлеки содержательные пары «вопрос — ответ» строго по инструкции и верни один JSON-объект {\"pairs\": [...]} без текста вокруг."
    )


def build_corpus_message(part_i: int, part_n: int, batch_text: str) -> str:
    """Формирует пользовательское сообщение с частью корпуса для map-вызова."""
    return (
        f"ВХОДНЫЕ ДАННЫЕ: часть {part_i} из {part_n}.\n\n"
        f"{batch_text}\n\n"
        "Обработай приведённые расшифровки строго по инструкции и верни текстовый пакет из 4 CSV."
    )


def build_reduce_message(packages_text: list[str]) -> str:
    """Формирует сообщение со списком пакетов для reduce-вызова."""
    body = []
    for i, text in enumerate(packages_text, start=1):
        body.append(f"=== ПАКЕТ {i} ===\n{text}\n=== КОНЕЦ ПАКЕТА {i} ===")
    return (
        "ВХОДНЫЕ ДАННЫЕ: результаты обработки частей корпуса (пакеты батчей).\n\n"
        + "\n\n".join(body)
        + "\n\nСведи все пакеты в один итоговый текстовый пакет из 4 CSV по инструкции."
    )


def repair_instruction(errors: list[str]) -> str:
    """Текст ремонтного указания модели со списком ошибок формата."""
    errs = "; ".join(errors[:12])
    return (
        "Твой предыдущий ответ не прошёл проверку формата: "
        f"{errs}. "
        "Верни заново ПОЛНЫЙ текстовый пакет ровно из четырёх файлов: резюме.csv, вопрос-ответ.csv, "
        "противоречия.csv, рекомендации.csv — с маркерами === FILE: имя.csv === и === END FILE ===, "
        "без текста вне файлов, без markdown и без пояснений. Соблюдай точные имена и порядок колонок."
    )
