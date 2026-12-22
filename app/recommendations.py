"""Сведение (дедупликация) рекомендаций после reduce: один компактный вызов LLM вместо переписывания всего пакета."""
from __future__ import annotations

import json
import re

from .config import Settings
from .llm import LLMClient
from .parser import FILES, Package, Table


class RecommendationConsolidationError(Exception):
    """Не удалось получить валидный список итоговых рекомендаций от модели."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _norm(s: str) -> str:
    """Нормализует строку для сравнения тем и действий."""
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


def consolidate_recommendations(
    llm: LLMClient,
    settings: Settings,
    pkg: Package,
    prompt: str,
) -> tuple[Package, str | None]:
    """Сводит рекомендации пакета в компактный уникальный список (не более RECOMMENDATIONS_MAX); при ошибке выбрасывает RecommendationConsolidationError."""
    rec_rows = (pkg.tables.get("recommendations") or Table(list(FILES["recommendations"][1]), [])).rows
    before = len(rec_rows)
    if before <= settings.recommendations_max:
        return pkg, None

    canonical: list[str] = []
    seen_t: set[str] = set()
    for key in ("qa", "recommendations", "contradictions"):
        table = pkg.tables.get(key)
        if not table:
            continue
        for r in table.rows:
            if len(r) > 1:
                t = str(r[1]).strip()
                if t and _norm(t) not in seen_t:
                    seen_t.add(_norm(t))
                    canonical.append(t)

    lines = ["КАНОНИЧЕСКИЕ ТЕМЫ:"]
    lines += [f"- {t}" for t in canonical] or ["- (нет)"]
    lines += ["", "ЧЕРНОВЫЕ РЕКОМЕНДАЦИИ (ID; тема; действие; обоснование; приоритет):"]
    for r in rec_rows:
        cells = [str(c or "").strip() for c in (list(r) + [""] * 5)[:5]]
        reason = cells[3][:220]
        lines.append("; ".join([cells[0], cells[1], cells[2], reason, cells[4]]))
    user = "\n".join(lines)

    input_tokens = llm.count_tokens(prompt) + llm.count_tokens(user) + 32
    max_tokens = min(settings.decision_max_tokens, 4000, settings.max_model_len - input_tokens - 256)
    if max_tokens < 512:
        raise RecommendationConsolidationError("недостаточно контекста для сведения рекомендаций")

    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": user}]
    last_err: RecommendationConsolidationError | None = None
    parsed: list[dict] = []
    for attempt in range(settings.repair_attempts + 1):
        res = llm.chat(messages, max_tokens=max_tokens, stage="reduce")
        try:
            parsed = _parse_and_validate(res.text, canonical, settings.recommendations_max)
            break
        except RecommendationConsolidationError as e:
            last_err = e
            if attempt < settings.repair_attempts:
                messages = [
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": user
                        + f"\n\nТвой предыдущий ответ не прошёл проверку: {e.message}. "
                        "Верни заново ТОЛЬКО валидный JSON по схеме, без markdown и текста вокруг.",
                    },
                ]
                continue
            raise
    if not parsed:
        raise last_err or RecommendationConsolidationError("не удалось получить рекомендации")

    rows: list[list[str]] = []
    seen_actions: set[str] = set()
    for it in parsed:
        an = _norm(it["action"])
        if an in seen_actions:
            continue
        seen_actions.add(an)
        rows.append([f"R{len(rows) + 1:02d}", it["theme"], it["action"], it["reason"], it["priority"]])

    tables = dict(pkg.tables)
    tables["recommendations"] = Table(list(FILES["recommendations"][1]), rows)
    new_pkg = Package(tables=tables, warnings=list(pkg.warnings))
    return new_pkg, f"рекомендации сведены: {before} → {len(rows)}"
