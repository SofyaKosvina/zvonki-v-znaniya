"""V2 финальная генерация рекомендаций: один компактный вызов по уже сведённым темам и противоречиям."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .config import Settings
from .llm import LLMClient, OutputTruncatedError
from .parser import FILES, Package, Table
from .recommendations import (
    RecommendationConsolidationError,
    _norm,
    _norm_action,
    _parse_and_validate,
)


def _build_context(pkg: Package) -> tuple[str, list[str]]:
    """Собирает компактный контекст: темы, примеры вопросов по темам и подтверждённые противоречия."""
    qa = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    themes_count: Counter[str] = Counter()
    themes_questions: defaultdict[str, list[str]] = defaultdict(list)
    canonical: list[str] = []
    seen_t: set[str] = set()
    for r in qa:
        theme = str(r[1]).strip() if len(r) > 1 else ""
        if not theme:
            continue
        if _norm(theme) not in seen_t:
            seen_t.add(_norm(theme))
            canonical.append(theme)
        themes_count[theme] += 1
        if len(themes_questions[theme]) < 4:
            q = str(r[2]).strip()
            q = re.sub(r"\s+", " ", q)
            if len(q) > 140:
                q = q[:137].rstrip() + "..."
            if q and q not in themes_questions[theme]:
                themes_questions[theme].append(q)

    lines = [f"ВСЕГО УНИКАЛЬНЫХ ПАР: {len(qa)}", "", "ТЕМЫ (канонические, используй точные названия; в скобках — число пар и примеры вопросов):"]
    for t in canonical:
        lines.append(f"- {t} ({themes_count[t]} пар)")
        for q in themes_questions[t][:3]:
            lines.append(f"    • {q}")

    cons = (pkg.tables.get("contradictions") or Table(list(FILES["contradictions"][1]), [])).rows
    lines += ["", "ПОДТВЕРЖДЁННЫЕ ПРОТИВОРЕЧИЯ (для первоочередной проверки):"]
    if cons:
        for r in cons[:25]:
            r = list(r) + [""] * 11
            cause = str(r[7]).replace("Причина:", "").split("Что проверить:")[0].strip()
            if len(cause) > 160:
                cause = cause[:157].rstrip() + "..."
            lines.append(f"- [{r[8]}, {r[9]}] {r[2][:140]} — {cause}")
    else:
        lines.append("- (подтверждённых противоречий нет)")
    return "\n".join(lines), canonical


def generate_recommendations_v2(
    llm: LLMClient,
    settings: Settings,
    pkg: Package,
    prompt: str,
) -> tuple[Package, str | None, dict]:
    """Один вызов LLM: 15–25 рекомендаций по финальным темам, парам и подтверждённым противоречиям."""
    context, canonical = _build_context(pkg)
    if not canonical:
        tables = dict(pkg.tables)
        tables["recommendations"] = Table(list(FILES["recommendations"][1]), [])
        return Package(tables=tables, warnings=list(pkg.warnings)), "рекомендации: нет тем, пропуск", {
            "recommendations": 0, "calls": 0,
        }
    input_tokens = llm.count_tokens(prompt) + llm.count_tokens(context) + 32
    hard_limit = min(settings.decision_max_tokens, settings.max_output_tokens, settings.max_model_len - input_tokens - 256)
    # рекомендаций 15–25; обычно хватает 4–6k токенов ответа
    max_tokens = min(hard_limit, 6000)
    if max_tokens < 512:
        raise RecommendationConsolidationError("недостаточно контекста для генерации рекомендаций")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": context}]
    last_err: Exception | None = None
    parsed: list[dict] = []
    for attempt in range(settings.repair_attempts + 1):
        try:
            res = llm.chat(messages, max_tokens=max_tokens, stage="reduce", json_mode=True)
        except OutputTruncatedError as e:
            last_err = e
            bigger = min(hard_limit, max(max_tokens * 2, max_tokens + 2000))
            if bigger > max_tokens and attempt < settings.repair_attempts:
                max_tokens = bigger
                continue
            raise RecommendationConsolidationError("ответ оборван по лимиту токенов при генерации рекомендаций") from e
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
                        "content": context
                        + f"\n\nТвой предыдущий ответ не прошёл проверку: {e.message}. "
                        "Верни заново ТОЛЬКО валидный JSON по схеме, без markdown и текста вокруг.",
                    },
                ]
                continue
            raise
    if not parsed:
        raise last_err or RecommendationConsolidationError("не удалось сгенерировать рекомендации")

    rows: list[list[str]] = []
    seen: set[str] = set()
    for it in parsed:
        an = _norm_action(it["action"]) or _norm(it["action"])
        if an in seen:
            continue
        seen.add(an)
        rows.append([f"R{len(rows) + 1:02d}", it["theme"], it["action"], it["reason"], it["priority"]])
    tables = dict(pkg.tables)
    tables["recommendations"] = Table(list(FILES["recommendations"][1]), rows)
    info = f"рекомендации сгенерированы: {len(rows)} (тем: {len({r[1] for r in rows})})"
    return Package(tables=tables, warnings=list(pkg.warnings)), info, {
        "recommendations": len(rows),
        "themes": len({r[1] for r in rows}),
        "calls": 1,
    }
