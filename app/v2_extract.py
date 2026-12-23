"""V2 map-этап: модель возвращает только JSON с извлечёнными парами (без CSV и без рекомендаций)."""
from __future__ import annotations

import json
import re

from .config import Settings
from .llm import LLMClient
from .parser import FILES, Package, Table


class V2ParseError(Exception):
    """Ответ модели не соответствует JSON-схеме извлечения пар."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = list(errors)


def _clean(s) -> str:
    """Схлопывает пробелы/переводы строк в значении."""
    return re.sub(r"\s+", " ", str(s or "").replace("\ufeff", "")).strip()


def _extract_json(text: str):
    """Выделяет JSON-объект/массив из ответа модели (снимает markdown и текст вокруг)."""
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    start = t.find("{")
    end = t.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(t[start : end + 1])
        except Exception:
            pass
    start = t.find("[")
    end = t.rfind("]")
    if start >= 0 and end > start:
        try:
            return json.loads(t[start : end + 1])
        except Exception:
            pass
    raise ValueError("в ответе не найден корректный JSON")


def _format_notes(confidence, flags) -> str:
    """Формирует колонку примечаний в стиле проекта: уверенность + флаги."""
    conf_raw = str(confidence).strip().replace(",", ".") if confidence is not None else ""
    conf = ""
    try:
        c = float(conf_raw)
        if 0.0 <= c <= 1.0:
            conf = f"{c:.2f}".rstrip("0").rstrip(".")
    except Exception:
        conf = ""
    if isinstance(flags, str):
        fl = [flags.strip()] if flags.strip() else []
    elif isinstance(flags, list):
        fl = [str(x).strip() for x in flags if str(x).strip()]
    else:
        fl = []
    return f"уверенность={conf or '0.8'}; флаги: {'; '.join(fl) if fl else 'нет'}"


def parse_pairs_json(text: str) -> Package:
    """Разбирает JSON-ответ map и превращает его в пакет с таблицей QA (остальные пустые)."""
    try:
        obj = _extract_json(text)
    except Exception as e:
        raise V2ParseError([f"некорректный JSON: {e}"]) from e
    if isinstance(obj, dict):
        items = obj.get("pairs", obj.get("пары"))
        if items is None:
            items = obj.get("items")
    elif isinstance(obj, list):
        items = obj
    else:
        items = None
    if not isinstance(items, list):
        raise V2ParseError(["ожидался JSON-объект с полем pairs (списком пар)"])

    errors: list[str] = []
    rows: list[list[str]] = []
    for idx, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            errors.append(f"пара {idx} не объект")
            continue
        theme = _clean(it.get("тема") or it.get("theme"))
        question = _clean(it.get("вопрос") or it.get("question"))
        answer = _clean(it.get("ответ") or it.get("answer"))
        source = _clean(it.get("источник") or it.get("source"))
        qq = _clean(it.get("цитата_вопроса") or it.get("question_quote") or it.get("quote_question"))
        qa = _clean(it.get("цитата_ответа") or it.get("answer_quote") or it.get("quote_answer"))
        missing = [
            name
            for name, val in (
                ("тема", theme),
                ("вопрос", question),
                ("ответ", answer),
                ("источник", source),
                ("цитата_вопроса", qq),
                ("цитата_ответа", qa),
            )
            if not val
        ]
        if missing:
            errors.append(f"пара {idx}: пустые поля: {', '.join(missing)}")
            continue
        notes = _clean(it.get("примечания") or it.get("notes"))
        if not notes:
            notes = _format_notes(it.get("уверенность", it.get("confidence")), it.get("флаги", it.get("flags")))
        rows.append([
            f"P{len(rows) + 1:03d}", theme, question, answer, source, qq, qa, notes,
        ])
    if errors:
        raise V2ParseError(errors)
    if not rows:
        # пустой пакет допустим (в звонке нет содержательных пар), но предупреждаем
        pass
    tables = {
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), rows),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), []),
    }
    return Package(tables=tables, warnings=[])


def extract_pairs_v2(
    llm: LLMClient,
    system_prompt: str,
    user_msg: str,
    settings: Settings,
    max_tokens: int,
) -> tuple[Package, list[str]]:
    """Вызывает модель в JSON-режиме, разбирает пары и делает ремонтные попытки по ошибкам схемы."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    last_err: V2ParseError | None = None
    for attempt in range(settings.repair_attempts + 1):
        res = llm.chat(messages, max_tokens=max_tokens, stage="map", json_mode=True)
        try:
            pkg = parse_pairs_json(res.text)
            return pkg, []
        except V2ParseError as e:
            last_err = e
            if attempt < settings.repair_attempts:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_msg
                        + "\n\nТвой предыдущий ответ не прошёл проверку JSON-схемы: "
                        + "; ".join(e.errors[:8])
                        + ". Верни заново ТОЛЬКО валидный JSON-объект вида {\"pairs\": [...]} без markdown и текста вокруг.",
                    },
                ]
                continue
            raise
    raise last_err or V2ParseError(["не удалось разобрать ответ"])
