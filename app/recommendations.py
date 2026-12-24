"""Нормализация и валидация рекомендаций."""
from __future__ import annotations

import json
import re


class RecommendationConsolidationError(Exception):
    """Не удалось получить валидный список итоговых рекомендаций от модели."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _norm(s: str) -> str:
    """Нормализует строку для сравнения тем и действий."""
    return " ".join(str(s or "").replace("\ufeff", "").split()).casefold()


def _norm_action(s: str) -> str:
    """Нормализует действие для точной дедупликации: регистр, ё→е, пунктуация, пробелы."""
    t = str(s or "").casefold().replace("ё", "е")
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def _extract_json(text: str) -> dict:
    """Выделяет JSON-объект из ответа модели, снимая markdown-обёртку."""
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("в ответе не найден JSON-объект")
    obj = json.loads(t[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("ожидался JSON-объект")
    return obj


def _parse_and_validate(text: str, canonical_themes: list[str], max_count: int) -> list[dict]:
    """Разбирает JSON рекомендаций и проверяет схему, темы и лимит количества."""
    try:
        obj = _extract_json(text)
    except Exception as e:
        raise RecommendationConsolidationError(f"некорректный JSON: {e}") from e
    items = obj.get("recommendations")
    if not isinstance(items, list):
        raise RecommendationConsolidationError("поле recommendations должно быть списком")
    themes_norm = {_norm(t): t for t in canonical_themes if str(t).strip()}
    errors: list[str] = []
    parsed: list[dict] = []
    for idx, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            errors.append(f"элемент {idx} не объект")
            continue
        theme = str(it.get("тема") or it.get("theme") or "").strip()
        action = str(it.get("действие") or it.get("action") or "").strip()
        reason = str(it.get("обоснование") or it.get("reason") or "").strip()
        pri_raw = str(it.get("приоритет") or it.get("priority") or "").strip()
        if not theme or not action:
            errors.append(f"элемент {idx}: пустая тема или действие")
            continue
        tn = _norm(theme)
        if themes_norm and tn not in themes_norm:
            errors.append(f"элемент {idx}: тема «{theme}» не из списка канонических")
            continue
        m = re.search(r"[123]", pri_raw)
        pri = m.group(0) if m else "2"
        parsed.append({"theme": themes_norm.get(tn, theme), "action": action, "reason": reason, "priority": pri})
    if not parsed:
        errors.append("пустой список рекомендаций")
    if len(parsed) > max_count:
        errors.append(f"рекомендаций больше лимита: {len(parsed)} > {max_count}")
    if errors:
        raise RecommendationConsolidationError("; ".join(errors[:8]))
    return parsed
