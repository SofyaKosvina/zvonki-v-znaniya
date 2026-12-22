"""V2 глобальный поиск противоречий: кандидаты по эмбеддингам вопросов + строгий LLM-судья."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import Settings
from .embeddings import Embedder, cosine, norm_text, text_similarity
from .llm import LLMClient, OutputTruncatedError
from .parser import FILES, Package, Table
from .validator import PRIORITY_ALLOWED, SEVERITY_ALLOWED, TYPE_ALLOWED


def _numbers(s: str) -> set[str]:
    """Числа в тексте ответа — различие чисел всегда кандидат в противоречие."""
    return set(re.findall(r"\d+(?:[.,]\d+)?", str(s or "")))


class JudgeParseError(Exception):
    """Ответ LLM-судьи не соответствует ожидаемой JSON-схеме."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = list(errors)


def _extract_json(text: str) -> dict:
    """Выделяет JSON-объект из ответа модели."""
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
        raise JudgeParseError(["в ответе не найден JSON-объект"])
    try:
        obj = json.loads(t[start : end + 1])
    except Exception as e:
        raise JudgeParseError([f"некорректный JSON: {e}"]) from e
    if not isinstance(obj, dict):
        raise JudgeParseError(["ожидался JSON-объект"])
    return obj


def build_candidates(qa_rows: list[list[str]], settings: Settings) -> tuple[list[dict], dict]:
    """Находит кандидатов в противоречия среди пар с близкими по смыслу вопросами и разными ответами."""
    n = len(qa_rows)
    if n < 2:
        return [], {"groups": 0, "candidates_total": 0}
    embs = Embedder().embed_many([r[2] for r in qa_rows])
    qth = max(0.5, min(0.99, settings.v2_contradiction_question_threshold))
    ath = max(0.5, min(0.99, settings.v2_contradiction_answer_threshold))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pair_sims: list[tuple[int, int, float]] = []
    for i in range(n):
        ei = embs[i]
        for j in range(i + 1, n):
            s = cosine(ei, embs[j])
            if s >= qth:
                pair_sims.append((i, j, s))
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    candidates: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                if i > j:
                    i, j = j, i
                if (i, j) in seen_pairs:
                    continue
                r1, r2 = qa_rows[i], qa_rows[j]
                if norm_text(r1[3]) == norm_text(r2[3]):
                    continue
                if _numbers(r1[3]) == _numbers(r2[3]) and text_similarity(r1[3], r2[3]) >= ath:
                    continue
                seen_pairs.add((i, j))
                # сила кандидата: похожесть вопросов + различие ответов
                qsim = cosine(embs[i], embs[j])
                asim = text_similarity(r1[3], r2[3])
                candidates.append({
                    "pair_id": f"c{len(candidates) + 1:03d}",
                    "i": i, "j": j,
                    "qsim": round(qsim, 3), "asim": round(asim, 3),
                    "score": round(qsim - 0.5 * asim, 3),
                })
    total = len(candidates)
    candidates.sort(key=lambda c: (-c["score"], c["pair_id"]))
    max_c = max(1, int(settings.v2_max_contradiction_candidates))
    candidates = candidates[:max_c]
    for k, c in enumerate(candidates, start=1):
        c["pair_id"] = f"c{k:03d}"
    return candidates, {"groups": sum(1 for g in groups.values() if len(g) > 1), "candidates_total": total}


def _build_judge_user(chunk: list[dict], qa_rows: list[list[str]]) -> str:
    """Компактный текст для судьи: вопросы, ответы, источники и ID кандидатов."""
    lines = ["КАНДИДАТЫ В ПРОТИВОРЕЧИЯ:"]
    for c in chunk:
        r1, r2 = qa_rows[c["i"]], qa_rows[c["j"]]
        lines.append(
            f"[{c['pair_id']}]\n"
            f"Вопрос 1: {r1[2]}\nОтвет 1: {r1[3]}\nИсточник 1: {r1[4]}\n"
            f"Вопрос 2: {r2[2]}\nОтвет 2: {r2[3]}\nИсточник 2: {r2[4]}"
        )
    return "\n\n".join(lines)


def _parse_judge(text: str, expected_ids: set[str]) -> dict[str, dict]:
    """Проверяет решения судьи: все кандидаты размечены, значения из допустимых."""
    obj = _extract_json(text)
    items = obj.get("decisions", obj.get("решения"))
    if not isinstance(items, list):
        raise JudgeParseError(["поле decisions должно быть списком"])
    errors: list[str] = []
    out: dict[str, dict] = {}
    for idx, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            errors.append(f"элемент {idx} не объект")
            continue
        cid = str(it.get("id") or it.get("pair_id") or "").strip()
        if cid not in expected_ids:
            errors.append(f"неизвестный id: {cid!r}")
            continue
        flag = it.get("is_contradiction", it.get("противоречие"))
        if isinstance(flag, str):
            flag = flag.strip().lower() in ("true", "да", "1", "yes")
        flag = bool(flag)
        if not flag:
            out[cid] = {"is_contradiction": False}
            continue
        typ = str(it.get("тип") or it.get("type") or "потенциальное").strip().lower()
        typ = next((a for a in TYPE_ALLOWED if a.lower() in typ), "потенциальное")
        sev = str(it.get("серьёзность") or it.get("severity") or "средняя").strip().lower()
        sev = next((a for a in SEVERITY_ALLOWED if a.lower() in sev), "средняя")
        pri_raw = str(it.get("приоритет") or it.get("priority") or "2").strip()
        m = re.search(r"[123]", pri_raw)
        pri = m.group(0) if m else "2"
        reason = str(it.get("причина") or it.get("reason") or "расхождение в ответах").strip()
        out[cid] = {
            "is_contradiction": True,
            "тип": typ,
            "серьёзность": sev,
            "приоритет": pri,
            "причина": reason,
        }
    missing = expected_ids - set(out.keys())
    if missing:
        errors.append(f"не размечено кандидатов: {len(missing)} ({sorted(missing)[:5]})")
    if errors:
        raise JudgeParseError(errors[:10])
    return out


def _judge_batch(
    llm: LLMClient,
    settings: Settings,
    prompt: str,
    chunk: list[dict],
    qa_rows: list[list[str]],
) -> dict[str, dict]:
    """Вызывает LLM-судью для одного батча кандидатов с ремонтными попытками."""
    user = _build_judge_user(chunk, qa_rows)
    expected = {c["pair_id"] for c in chunk}
    input_tokens = llm.count_tokens(prompt) + llm.count_tokens(user) + 32
    hard_limit = min(
        settings.decision_max_tokens,
        settings.max_output_tokens,
        settings.max_model_len - input_tokens - 256,
    )
    max_tokens = min(hard_limit, 4000)
    if max_tokens < 512:
        raise JudgeParseError(["недостаточно контекста для проверки противоречий"])
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": user}]
    last_err: Exception | None = None
    for attempt in range(settings.repair_attempts + 1):
        try:
            res = llm.chat(messages, max_tokens=max_tokens, stage="reduce", json_mode=True)
            return _parse_judge(res.text, expected)
        except OutputTruncatedError as e:
            bigger = min(hard_limit, max(max_tokens * 2, max_tokens + 2000))
            if bigger > max_tokens and attempt < settings.repair_attempts:
                max_tokens = bigger
                last_err = e
                continue
            raise JudgeParseError(["ответ судьи оборван по лимиту токенов"]) from e
        except JudgeParseError as e:
            last_err = e
            if attempt < settings.repair_attempts:
                messages = [
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": user
                        + "\n\nТвой предыдущий ответ не прошёл проверку: "
                        + "; ".join(e.errors[:5])
                        + ". Верни заново ТОЛЬКО валидный JSON по схеме, с решением для каждого id.",
                    },
                ]
                continue
            raise
    raise last_err or JudgeParseError(["не удалось получить решения судьи"])


def find_contradictions_v2(
    llm: LLMClient,
    settings: Settings,
    pkg: Package,
    prompt: str,
) -> tuple[Package, str | None, dict]:
    """Строит противоречия: кандидаты эмбеддингами, подтверждение строгим LLM-судьёй."""
    qa_rows = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    candidates, cand_stats = build_candidates(qa_rows, settings)
    if not candidates:
        tables = dict(pkg.tables)
        tables["contradictions"] = Table(list(FILES["contradictions"][1]), [])
        return Package(tables=tables, warnings=list(pkg.warnings)), "противоречия: кандидатов 0", {
            **cand_stats, "confirmed": 0, "rejected": 0, "failed_batches": 0,
        }

    batch_size = max(1, int(settings.v2_contradiction_batch_size))
    batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]
    decisions: dict[str, dict] = {}
    failed_batches = 0
    concurrency = max(1, int(settings.reduce_concurrency))
    results: list[dict[str, dict] | None] = [None] * len(batches)
    if len(batches) > 1 and concurrency > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(batches)), thread_name_prefix="contr-judge") as pool:
            futs = {pool.submit(_judge_batch, llm, settings, prompt, ch, qa_rows): i for i, ch in enumerate(batches)}
            for fut in as_completed(futs):
                idx = futs[fut]
                try:
                    results[idx] = fut.result()
                except Exception:
                    failed_batches += 1
    else:
        for i, ch in enumerate(batches):
            try:
                results[i] = _judge_batch(llm, settings, prompt, ch, qa_rows)
            except Exception:
                failed_batches += 1
    for part in results:
        if part:
            decisions.update(part)

    # собираем строки противоречий
    rows: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    for c in candidates:
        dec = decisions.get(c["pair_id"])
        if not dec or not dec.get("is_contradiction"):
            continue
        r1, r2 = qa_rows[c["i"]], qa_rows[c["j"]]
        key = tuple(sorted((norm_text(r1[2]), norm_text(r2[2])))) + tuple(sorted((norm_text(r1[3]), norm_text(r2[3]))))
        if key in seen:
            continue
        seen.add(key)
        rows.append([
            f"K{len(rows) + 1:02d}",
            r1[1] or r2[1],
            r1[2],
            f"Вариант 1: {r1[3]} || Вариант 2: {r2[3]}",
            f"1) {r1[4]} || 2) {r2[4]}",
            f"1) {r1[5]} || 2) {r2[5]}",
            f"1) {r1[6]} || 2) {r2[6]}",
            f"Причина: {dec.get('причина', 'расхождение в ответах')}; Что проверить: сверить ответы по источникам",
            dec.get("тип", "потенциальное"),
            dec.get("серьёзность", "средняя"),
            dec.get("приоритет", "2"),
        ])
    tables = dict(pkg.tables)
    tables["contradictions"] = Table(list(FILES["contradictions"][1]), rows)
    stats = {
        **cand_stats,
        "confirmed": len(rows),
        "rejected": max(0, len(candidates) - len(rows) - failed_batches * batch_size),
        "failed_batches": failed_batches,
        "batches": len(batches),
    }
    info = (
        f"противоречия: кандидатов {len(candidates)}, подтверждено {len(rows)}, "
        f"отклонено {max(0, len(candidates) - len(rows))}; судья: батчей {len(batches)}, ошибок {failed_batches}"
    )
    new_pkg = Package(tables=tables, warnings=list(pkg.warnings))
    return new_pkg, info, stats
