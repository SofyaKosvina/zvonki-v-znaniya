"""Финальное сведение тем по итоговым таблицам: компактные вызовы LLM + детерминированное применение карты."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

from .config import Settings
from .llm import ContextOverflowError, LLMClient, OutputTruncatedError
from .parser import FILES, Package, Table


class ThemeConsolidationError(Exception):
    """Не удалось получить валидный список канонических тем от модели."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _norm(s: str) -> str:
    """Нормализует название темы для сравнения."""
    return " ".join(str(s or "").replace("\ufeff", "").split()).casefold()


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


def _collect_themes(pkg: Package) -> list[str]:
    """Собирает уникальные названия тем из итоговых таблиц (в порядке появления)."""
    out: list[str] = []
    seen: set[str] = set()
    for key in ("qa", "recommendations", "contradictions"):
        table = pkg.tables.get(key)
        if not table:
            continue
        for r in table.rows:
            if len(r) > 1:
                t = str(r[1]).strip()
                if t and _norm(t) not in seen:
                    seen.add(_norm(t))
                    out.append(t)
    return out


def _max_tokens(llm: LLMClient, settings: Settings, system: str, user: str, cap: int) -> int:
    """Считает доступный лимит ответа: не больше cap, decision_max_tokens и остатка контекста."""
    inp = llm.count_tokens(system) + llm.count_tokens(user) + 32
    mt = min(settings.decision_max_tokens, settings.max_output_tokens, cap, settings.max_model_len - inp - 256)
    if mt < 512:
        raise ThemeConsolidationError("недостаточно контекста для сведения тем")
    return mt


def _request_json(
    llm: LLMClient,
    settings: Settings,
    system: str,
    user: str,
    max_tokens: int,
    validate,
):
    """Вызывает модель, проверяет JSON валидатором и делает ремонтные попытки при ошибке."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last_err: Exception | None = None
    for attempt in range(settings.repair_attempts + 1):
        res = llm.chat(messages, max_tokens=max_tokens, stage="reduce")
        try:
            return validate(res.text)
        except (ValueError, ThemeConsolidationError) as e:
            last_err = e
            if attempt < settings.repair_attempts:
                err_text = getattr(e, "message", str(e))
                messages = [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": user
                        + f"\n\nТвой предыдущий ответ не прошёл проверку: {err_text}. "
                        "Верни заново ТОЛЬКО валидный JSON по схеме, без markdown и текста вокруг.",
                    },
                ]
                continue
            raise ThemeConsolidationError(getattr(e, "message", str(e))) from e
    raise ThemeConsolidationError(getattr(last_err, "message", str(last_err)))


def _validate_canonical(text: str) -> list[str]:
    """Проверяет список канонических тем: 6–12 непустых уникальных названий."""
    try:
        obj = _extract_json(text)
    except Exception as e:
        raise ThemeConsolidationError(f"некорректный JSON: {e}") from e
    raw = obj.get("themes")
    if not isinstance(raw, list):
        raise ThemeConsolidationError("поле themes должно быть списком")
    themes: list[str] = []
    seen: set[str] = set()
    for x in raw:
        t = str(x).strip()
        if t and _norm(t) not in seen:
            seen.add(_norm(t))
            themes.append(t)
    if not (6 <= len(themes) <= 12):
        raise ThemeConsolidationError(f"themes должен содержать 6–12 тем (сейчас {len(themes)})")
    return themes


def _validate_chunk_map(raw_chunk: list[str], canonical: list[str], text: str) -> dict[str, str]:
    """Проверяет карту тем для части исходных тем: размечены все темы, значения — из канонических."""
    try:
        obj = _extract_json(text)
    except Exception as e:
        raise ThemeConsolidationError(f"некорректный JSON: {e}") from e
    tmap_raw = obj.get("theme_map")
    if not isinstance(tmap_raw, dict):
        raise ThemeConsolidationError("поле theme_map должно быть объектом")
    canon_by_norm = {_norm(t): t for t in canonical}
    mapped: dict[str, str] = {}
    for k, v in tmap_raw.items():
        kn, vn = _norm(k), _norm(v)
        if kn and vn in canon_by_norm:
            mapped[kn] = canon_by_norm[vn]
    missing = [t for t in raw_chunk if _norm(t) not in mapped]
    if missing:
        raise ThemeConsolidationError(f"не размечено исходных тем: {len(missing)}")
    return {t: mapped[_norm(t)] for t in raw_chunk if _norm(t) in mapped}


def _closest_theme(theme: str, canonical: list[str]) -> str:
    """Детерминированно подбирает ближайшую каноническую тему (запасной вариант при сбое LLM)."""
    tn = _norm(theme)
    best = canonical[0]
    best_score = -1.0
    for c in canonical:
        cn = _norm(c)
        score = SequenceMatcher(None, tn, cn).ratio()
        tw, cw = set(re.findall(r"\w+", tn)), set(re.findall(r"\w+", cn))
        if tw and cw:
            score = max(score, len(tw & cw) / len(tw | cw))
        if score > best_score:
            best_score = score
            best = c
    return best


def _map_chunk(
    llm: LLMClient,
    settings: Settings,
    canonical: list[str],
    raw_chunk: list[str],
) -> tuple[dict[str, str], bool]:
    """Сопоставляет часть исходных тем каноническим; возвращает карту и флаг детерминированного fallback."""
    system = (
        "Ты — редактор тем базы знаний контакт-центра. Даны КАНОНИЧЕСКИЕ ТЕМЫ (6–12). "
        "Сопоставь каждую исходную тему ровно одной канонической теме из списка. "
        "Верни СТРОГО один JSON-объект без markdown и текста вокруг: "
        "{\"theme_map\": {\"исходная тема\": \"каноническая тема\", ...}}. "
        "Ключи — исходные темы посимвольно, значения — точные названия из КАНОНИЧЕСКИХ ТЕМ."
    )
    user = (
        "КАНОНИЧЕСКИЕ ТЕМЫ:\n"
        + "\n".join(f"- {t}" for t in canonical)
        + "\n\nИСХОДНЫЕ ТЕМЫ (сопоставь все):\n"
        + "\n".join(f"- {t}" for t in raw_chunk)
    )
    max_tokens = _max_tokens(llm, settings, system, user, 4000)
    try:
        tmap = _request_json(
            llm,
            settings,
            system,
            user,
            max_tokens,
            lambda text: _validate_chunk_map(raw_chunk, canonical, text),
        )
        return tmap, False
    except (ThemeConsolidationError, OutputTruncatedError, ContextOverflowError):
        return {t: _closest_theme(t, canonical) for t in raw_chunk}, True


def consolidate_themes(
    llm: LLMClient,
    settings: Settings,
    pkg: Package,
) -> tuple[Package, str | None]:
    """Сводит темы всех итоговых таблиц к 6–12 каноническим; при отказе модели применяет ближайшую каноническую тему."""
    raw_themes = _collect_themes(pkg)
    if len(raw_themes) <= 12:
        return pkg, None

    system = (
        "Ты — редактор тем базы знаний контакт-центра. Сгруппируй исходные темы звонков в 6–12 "
        "укрупнённых канонических тем в терминах предметной области. Не придумывай тем, которых нет "
        "в исходном списке по смыслу. Верни СТРОГО один JSON-объект без markdown и текста вокруг: "
        "{\"themes\": [\"каноническая тема\", ...]}"
    )
    user = "Исходные темы (уникальные):\n" + "\n".join(f"- {t}" for t in raw_themes)
    max_tokens = _max_tokens(llm, settings, system, user, 2000)
    canonical = _request_json(llm, settings, system, user, max_tokens, _validate_canonical)

    # карту строим частями по 60 тем, чтобы модель не пропускала строки в длинном JSON
    chunk_size = 60
    chunks = [raw_themes[i : i + chunk_size] for i in range(0, len(raw_themes), chunk_size)]
    mapping: dict[str, str] = {}
    fallback_chunks = 0
    concurrency = max(1, int(settings.reduce_concurrency))
    if len(chunks) > 1 and concurrency > 1:
        results: list[tuple[dict[str, str], bool] | None] = [None] * len(chunks)
        with ThreadPoolExecutor(
            max_workers=min(concurrency, len(chunks)), thread_name_prefix="theme-map"
        ) as pool:
            futures = {pool.submit(_map_chunk, llm, settings, canonical, ch): i for i, ch in enumerate(chunks)}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
        for item in results:
            if item is None:
                continue
            tmap, used_fallback = item
            mapping.update({_norm(k): v for k, v in tmap.items()})
            fallback_chunks += int(used_fallback)
    else:
        for ch in chunks:
            tmap, used_fallback = _map_chunk(llm, settings, canonical, ch)
            mapping.update({_norm(k): v for k, v in tmap.items()})
            fallback_chunks += int(used_fallback)

    # страховка: любая тема, не попавшая в карту, получает ближайшую каноническую
    for t in raw_themes:
        if _norm(t) not in mapping:
            mapping[_norm(t)] = _closest_theme(t, canonical)
            fallback_chunks += 1

    new_tables: dict[str, Table] = {}
    for key in ("summary", "qa", "contradictions", "recommendations"):
        table = pkg.tables.get(key)
        if not table:
            continue
        cols = list(FILES[key][1])
        rows: list[list[str]] = []
        for r in table.rows:
            row = list(r)
            if key != "summary" and len(row) > 1 and row[1]:
                row[1] = mapping.get(_norm(row[1]), row[1])
            rows.append(row)
        new_tables[key] = Table(cols, rows)
    info = f"темы сведены: {len(raw_themes)} → {len(canonical)}"
    if fallback_chunks:
        info += f" (частей с детерминированной картой: {fallback_chunks})"
    return Package(tables=new_tables, warnings=list(pkg.warnings)), info
