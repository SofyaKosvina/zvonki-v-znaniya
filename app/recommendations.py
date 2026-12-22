"""Сведение (дедупликация) рекомендаций после reduce: один компактный вызов или иерархическое сведение частями."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import Settings
from .llm import LLMClient, OutputTruncatedError
from .parser import FILES, Package, Table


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


def _canonical_themes(pkg: Package) -> list[str]:
    """Собирает канонические темы из таблиц пакета (в порядке появления, без дублей)."""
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
    return canonical


def _row_cells(r) -> list[str]:
    """Приводит строку рекомендации к 5 строковым колонкам."""
    return [str(c or "").strip() for c in (list(r) + [""] * 5)[:5]]


def _priority(row: list[str]) -> str:
    """Извлекает приоритет 1/2/3 из строки рекомендации (по умолчанию 2)."""
    m = re.search(r"[123]", str(row[4]) if len(row) > 4 else "")
    return m.group(0) if m else "2"


def _dedupe_rows(rows: list[list[str]]) -> list[list[str]]:
    """Точно дедуплицирует рекомендации по нормализованному действию, оставляя лучший приоритет."""
    best: dict[str, list[str]] = {}
    order: list[str] = []
    for raw in rows:
        cells = _row_cells(raw)
        key = _norm_action(cells[2]) or _norm(cells[2]) or f"row-{len(order)}"
        if key not in best:
            best[key] = cells
            order.append(key)
            continue
        existing = best[key]
        if int(_priority(cells)) < int(_priority(existing)):
            existing[4] = _priority(cells)
        if len(cells[3]) > len(existing[3]):
            existing[3] = cells[3]
    return [best[k] for k in order]


def _renumber(rows: list[list[str]]) -> list[list[str]]:
    """Перенумеровывает рекомендации R01, R02, …"""
    out: list[list[str]] = []
    for r in rows:
        cells = _row_cells(r)
        cells[0] = f"R{len(out) + 1:02d}"
        out.append(cells)
    return out


def _rows_from_parsed(parsed: list[dict]) -> list[list[str]]:
    """Преобразует проверенные ответы модели в строки таблицы рекомендаций."""
    rows: list[list[str]] = []
    seen_actions: set[str] = set()
    for it in parsed:
        an = _norm_action(it["action"]) or _norm(it["action"])
        if an in seen_actions:
            continue
        seen_actions.add(an)
        rows.append([f"R{len(rows) + 1:02d}", it["theme"], it["action"], it["reason"], it["priority"]])
    return rows


def _build_user(rows: list[list[str]], canonical: list[str]) -> str:
    """Формирует компактный пользовательский текст: канонические темы + черновые рекомендации."""
    lines = ["КАНОНИЧЕСКИЕ ТЕМЫ:"]
    lines += [f"- {t}" for t in canonical] or ["- (нет)"]
    lines += ["", "ЧЕРНОВЫЕ РЕКОМЕНДАЦИИ (ID; тема; действие; обоснование; приоритет):"]
    for r in rows:
        cells = _row_cells(r)
        reason = cells[3][:220]
        lines.append("; ".join([cells[0], cells[1], cells[2], reason, cells[4]]))
    return "\n".join(lines)


def _available_output_tokens(
    llm: LLMClient, settings: Settings, prompt: str, user: str, cap: int
) -> int:
    """Сколько токенов ответа доступно с учётом контекста, decision_max_tokens и cap."""
    input_tokens = llm.count_tokens(prompt) + llm.count_tokens(user) + 32
    return min(
        settings.decision_max_tokens,
        settings.max_output_tokens,
        cap,
        settings.max_model_len - input_tokens - 256,
    )


def _call_and_parse(
    llm: LLMClient,
    settings: Settings,
    prompt: str,
    user: str,
    canonical: list[str],
    max_count: int,
    cap: int,
) -> list[dict]:
    """Вызывает модель, разбирает список рекомендаций и делает ремонтные попытки."""
    input_tokens = llm.count_tokens(prompt) + llm.count_tokens(user) + 32
    hard_limit = min(
        settings.decision_max_tokens,
        settings.max_output_tokens,
        settings.max_model_len - input_tokens - 256,
    )
    max_tokens = min(hard_limit, cap)
    if max_tokens < 512:
        raise RecommendationConsolidationError("недостаточно контекста для сведения рекомендаций")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": user}]
    last_err: RecommendationConsolidationError | None = None
    for attempt in range(settings.repair_attempts + 1):
        try:
            res = llm.chat(messages, max_tokens=max_tokens, stage="reduce")
        except OutputTruncatedError as e:
            # Модель не уложилась в лимит: если в контексте есть запас — повторяем с большим лимитом ответа
            bigger = min(hard_limit, max(max_tokens * 2, max_tokens + 2000))
            if bigger > max_tokens and attempt < settings.repair_attempts:
                max_tokens = bigger
                continue
            raise RecommendationConsolidationError("ответ оборван по лимиту токенов") from e
        try:
            return _parse_and_validate(res.text, canonical, max_count)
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
    raise last_err or RecommendationConsolidationError("не удалось получить рекомендации")


def _fits_single(llm: LLMClient, settings: Settings, prompt: str, rows: list[list[str]], canonical: list[str]) -> bool:
    """Проверяет, что все рекомендации помещаются в один вызов с достаточным лимитом ответа."""
    user = _build_user(rows, canonical)
    cap = min(settings.decision_max_tokens, 8000)
    return _available_output_tokens(llm, settings, prompt, user, cap) >= 1200


def _chunk_rows(
    llm: LLMClient,
    settings: Settings,
    group_prompt: str,
    rows: list[list[str]],
    canonical: list[str],
    group_size: int,
    group_max: int,
) -> list[list[list[str]]]:
    """Делит черновые рекомендации на части по числу строк и бюджету контекста."""
    system = group_prompt.replace("{max_items}", str(group_max))
    sys_tokens = llm.count_tokens(system)
    canon_tokens = llm.count_tokens("КАНОНИЧЕСКИЕ ТЕМЫ:\n" + "\n".join(f"- {t}" for t in canonical)) + 200
    # запас на JSON-ответ части (~15 рекомендаций)
    output_reserve = min(settings.decision_max_tokens, 6000)
    budget = settings.max_model_len - sys_tokens - canon_tokens - output_reserve - 400
    if budget < 1000:
        raise RecommendationConsolidationError("недостаточно контекста для частичного сведения рекомендаций")
    chunks: list[list[list[str]]] = []
    cur: list[list[str]] = []
    cur_tokens = 0
    for raw in rows:
        cells = _row_cells(raw)
        line = "; ".join([cells[0], cells[1], cells[2], cells[3][:220], cells[4]])
        # консервативная оценка токенов без лишних HTTP-вызовов /tokenize
        est = int(len(line) / 2.3) + 8
        if cur and (len(cur) >= group_size or cur_tokens + est > budget):
            chunks.append(cur)
            cur, cur_tokens = [], 0
        cur.append(cells)
        cur_tokens += est
    if cur:
        chunks.append(cur)
    return chunks


def consolidate_recommendations(
    llm: LLMClient,
    settings: Settings,
    pkg: Package,
    prompt: str,
    group_prompt: str | None = None,
) -> tuple[Package, str | None]:
    """Сводит рекомендации пакета в компактный уникальный список (не более RECOMMENDATIONS_MAX).

    Сначала убирает точные дубли. Если все черновики помещаются в один вызов — сведение одним
    компактным вызовом; иначе — иерархически частями (параллельно), пока итог не поместится
    в финальный вызов. При ошибке выбрасывает RecommendationConsolidationError.
    """
    rec_rows = (pkg.tables.get("recommendations") or Table(list(FILES["recommendations"][1]), [])).rows
    before = len(rec_rows)
    if before <= settings.recommendations_max:
        return pkg, None

    canonical = _canonical_themes(pkg)
    work = _dedupe_rows(rec_rows)
    exact_removed = before - len(work)

    def _replace(rows: list[list[str]]) -> Package:
        tables = dict(pkg.tables)
        tables["recommendations"] = Table(list(FILES["recommendations"][1]), _renumber(rows))
        return Package(tables=tables, warnings=list(pkg.warnings))

    if len(work) <= settings.recommendations_max:
        new_pkg = _replace(work)
        return new_pkg, f"рекомендации сведены: {before} → {len(work)} (убраны точные дубли: {exact_removed})"

    final_cap = min(settings.decision_max_tokens, 8000)
    group_max = max(1, min(15, settings.recommendations_max))
    group_size = max(5, int(settings.recommendations_group_size))
    gp = group_prompt or prompt
    gp = gp.replace("{max_items}", str(group_max))
    rounds = 0
    groups_total = 0

    if not _fits_single(llm, settings, prompt, work, canonical):
        concurrency = max(1, int(settings.reduce_concurrency))
        while not _fits_single(llm, settings, prompt, work, canonical) and rounds < 8:
            chunks = _chunk_rows(llm, settings, gp, work, canonical, group_size, group_max)
            if len(chunks) <= 1 and rounds > 0:
                break
            groups_total += len(chunks)

            def merge_chunk(ch: list[list[str]]) -> list[list[str]]:
                """Сводит одну часть черновиков в не более group_max кандидатов."""
                user = _build_user(ch, canonical)
                parsed = _call_and_parse(
                    llm, settings, gp, user, canonical, group_max, min(settings.decision_max_tokens, 6000)
                )
                return _rows_from_parsed(parsed)

            new_rows: list[list[str]] = []
            if len(chunks) > 1 and concurrency > 1:
                ordered: list[list[list[str]] | None] = [None] * len(chunks)
                with ThreadPoolExecutor(
                    max_workers=min(concurrency, len(chunks)), thread_name_prefix="rec-consolidate"
                ) as pool:
                    futures = {pool.submit(merge_chunk, ch): i for i, ch in enumerate(chunks)}
                    for fut in as_completed(futures):
                        ordered[futures[fut]] = fut.result()
                for part in ordered:
                    if part:
                        new_rows.extend(part)
            else:
                for ch in chunks:
                    new_rows.extend(merge_chunk(ch))
            new_work = _dedupe_rows(new_rows)
            rounds += 1
            if len(new_work) >= len(work):
                work = new_work
                break
            work = new_work

    if _fits_single(llm, settings, prompt, work, canonical):
        user = _build_user(work, canonical)
        parsed = _call_and_parse(llm, settings, prompt, user, canonical, settings.recommendations_max, final_cap)
        rows = _rows_from_parsed(parsed)
    else:
        raise RecommendationConsolidationError("не удалось уместить рекомендации в контекст для финального сведения")

    new_pkg = _replace(rows)
    info = f"рекомендации сведены: {before} → {len(rows)}"
    details: list[str] = []
    if exact_removed:
        details.append(f"точных дублей убрано: {exact_removed}")
    if rounds:
        details.append(f"иерархически: раундов {rounds}, частей {groups_total}")
    if details:
        info += " (" + "; ".join(details) + ")"
    return new_pkg, info


def limit_batch_recommendations(pkg: Package, limit: int) -> Package:
    """Ограничивает число рекомендаций в пакете одного батча map (самые приоритетные)."""
    rec = pkg.tables.get("recommendations")
    if not rec or len(rec.rows) <= limit:
        return pkg
    indexed = list(enumerate(rec.rows))
    indexed.sort(key=lambda ir: (int(_priority(_row_cells(ir[1]))), ir[0]))
    rows = _renumber([_row_cells(r) for _, r in indexed[:limit]])
    tables = dict(pkg.tables)
    tables["recommendations"] = Table(list(FILES["recommendations"][1]), rows)
    return Package(tables=tables, warnings=list(pkg.warnings))
