"""V2 глобальные детерминированные шаги: дедупликация пар и проверка цитат по исходникам."""
from __future__ import annotations

import re
from collections import defaultdict

from .config import Settings
from .embeddings import Embedder, cosine, norm_text, text_similarity
from .parser import FILES, Package, Table
from .uploads import Document


def _numbers(s: str) -> set[str]:
    """Числа в тексте — чтобы не склеивать ответы про разные суммы/сроки."""
    return set(re.findall(r"\d+(?:[.,]\d+)?", str(s or "")))


def _merge_sources(a: str, b: str) -> str:
    """Объединяет списки источников через «;» без дублей."""
    out: list[str] = []
    for part in re.split(r";\s*", f"{a}; {b}"):
        p = part.strip()
        if p and p not in out:
            out.append(p)
    return "; ".join(out)


def _merge_quotes(a: str, b: str) -> str:
    """Оставляет более длинную/полную цитату (обе относятся к одной паре)."""
    a, b = str(a or "").strip(), str(b or "").strip()
    return a if len(a) >= len(b) else b


def _merge_notes(a: str, b: str) -> str:
    """Объединяет флаги из примечаний, сохраняя уверенность из первой строки."""
    if not b or b == a:
        return a
    if not a:
        return b
    fa = a.split("флаги:", 1)[1].strip() if "флаги:" in a else ""
    fb = b.split("флаги:", 1)[1].strip() if "флаги:" in b else ""
    flags: list[str] = []
    for x in (fa, fb):
        for p in re.split(r";\s*", x):
            p = p.strip()
            if p and p.lower() != "нет" and p not in flags:
                flags.append(p)
    base = a.split("; флаги:", 1)[0].strip()
    return f"{base}; флаги: {'; '.join(flags) if flags else 'нет'}"


def dedupe_pairs(pkg: Package, settings: Settings) -> tuple[Package, list[str], dict]:
    """Точная и близкая дедупликация QA-пар (одинаковый вопрос и совместимый ответ).

    Разные ответы на один вопрос НЕ сливаются — они остаются кандидатами в противоречия.
    """
    qa = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    warnings: list[str] = []
    before = len(qa)

    # 1) точная дедупликация по (нормализованные тема, вопрос, ответ)
    exact: dict[tuple[str, str, str], list] = {}
    order: list[tuple[str, str, str]] = []
    for raw in qa:
        r = [str(c or "").strip() for c in (list(raw) + [""] * 8)[:8]]
        key = (norm_text(r[1]), norm_text(r[2]), norm_text(r[3]))
        if key in exact:
            cur = exact[key]
            cur[4] = _merge_sources(cur[4], r[4])
            cur[5] = _merge_quotes(cur[5], r[5])
            cur[6] = _merge_quotes(cur[6], r[6])
            cur[7] = _merge_notes(cur[7], r[7])
            continue
        r[0] = f"P{len(order) + 1:03d}"
        exact[key] = r
        order.append(key)
    rows = [exact[k] for k in order]
    exact_removed = before - len(rows)

    # 2) близкие дубли: похожий вопрос + похожий ответ + одинаковые числа
    n = len(rows)
    near_removed = 0
    if n > 1:
        embs = Embedder().embed_many([r[2] for r in rows])
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        qth = max(0.5, min(0.99, settings.v2_question_sim_threshold))
        ath = max(0.5, min(0.99, settings.v2_answer_sim_threshold))
        for i in range(n):
            for j in range(i + 1, n):
                if cosine(embs[i], embs[j]) < qth:
                    continue
                if text_similarity(rows[i][3], rows[j][3]) < ath:
                    continue
                if _numbers(rows[i][3]) != _numbers(rows[j][3]):
                    continue
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)
        merged_rows: list[list] = []
        for root in sorted(groups, key=lambda r: min(groups[r])):
            idxs = groups[root]
            rep = rows[idxs[0]]
            for k in idxs[1:]:
                other = rows[k]
                rep[4] = _merge_sources(rep[4], other[4])
                rep[5] = _merge_quotes(rep[5], other[5])
                rep[6] = _merge_quotes(rep[6], other[6])
                rep[7] = _merge_notes(rep[7], other[7])
                near_removed += 1
            merged_rows.append(rep)
        rows = merged_rows

    # 3) перенумерация
    for i, r in enumerate(rows, start=1):
        r[0] = f"P{i:03d}"
    if exact_removed:
        warnings.append(f"вопрос-ответ.csv: объединены точные дубли пар: {exact_removed}")
    if near_removed:
        warnings.append(f"вопрос-ответ.csv: объединены близкие дубли пар: {near_removed}")
    tables = dict(pkg.tables)
    tables["qa"] = Table(list(FILES["qa"][1]), rows)
    new_pkg = Package(tables=tables, warnings=list(pkg.warnings) + warnings)
    return new_pkg, warnings, {"before": before, "after": len(rows), "exact_removed": exact_removed, "near_removed": near_removed}


def _norm_cite(s: str) -> str:
    """Нормализация цитаты/текста для проверки вхождения в источник."""
    t = str(s or "").lower().replace("ё", "е")
    return " ".join(t.split())


def _loose_cite(s: str) -> str:
    """Более мягкая нормализация: без пунктуации и пробелов (для ASR-пунктуации)."""
    t = _norm_cite(s)
    return re.sub(r"[^\w]+", "", t)


def validate_citations(
    pkg: Package,
    docs: list[Document],
    drop_unverified: bool = False,
) -> tuple[Package, list[str], dict]:
    """Проверяет, что цитаты вопросов/ответов реально встречаются в указанном источнике.

    Невалидные цитаты помечаются в примечаниях (или строка удаляется при drop_unverified).
    """
    rows = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    doc_norm = {d.name: _norm_cite(d.text) for d in docs}
    doc_loose = {d.name: _loose_cite(d.text) for d in docs}
    names = sorted(doc_norm.keys(), key=len, reverse=True)

    def resolve_docs(source: str) -> list[str]:
        src = str(source or "")
        found = [n for n in names if n in src]
        if found:
            return found
        # иногда модель пишет имя без расширения/с «фрагмент» — ищем по основам
        low = src.lower()
        for n in names:
            stem = re.sub(r"\.txt$", "", n, flags=re.I)
            if len(stem) >= 4 and stem.lower() in low:
                found.append(n)
        return found[:5]

    def in_docs(quote: str, names_found: list[str]) -> bool:
        qn = _norm_cite(quote)
        if not qn:
            return False
        ql = _loose_cite(quote)
        targets = names_found if names_found else list(doc_norm.keys())
        for nm in targets:
            if qn in doc_norm[nm] or (ql and ql in doc_loose[nm]):
                return True
        return False

    kept: list[list[str]] = []
    bad_q = bad_a = dropped = 0
    for raw in rows:
        r = [str(c or "").strip() for c in (list(raw) + [""] * 8)[:8]]
        found = resolve_docs(r[4])
        q_ok = in_docs(r[5], found)
        a_ok = in_docs(r[6], found)
        if not q_ok:
            bad_q += 1
            r[7] = _merge_notes(r[7], "уверенность=0.8; флаги: цитата_вопроса не найдена в источнике")
        if not a_ok:
            bad_a += 1
            r[7] = _merge_notes(r[7], "уверенность=0.8; флаги: цитата_ответа не найдена в источнике")
        if drop_unverified and (not q_ok or not a_ok):
            dropped += 1
            continue
        kept.append(r)
    for i, r in enumerate(kept, start=1):
        r[0] = f"P{i:03d}"
    warnings: list[str] = []
    if bad_q:
        warnings.append(f"вопрос-ответ.csv: цитата вопроса не найдена в источнике: {bad_q} строк")
    if bad_a:
        warnings.append(f"вопрос-ответ.csv: цитата ответа не найдена в источнике: {bad_a} строк")
    if dropped:
        warnings.append(f"вопрос-ответ.csv: удалено строк с неподтверждёнными цитатами: {dropped}")
    tables = dict(pkg.tables)
    tables["qa"] = Table(list(FILES["qa"][1]), kept)
    return Package(tables=tables, warnings=list(pkg.warnings) + warnings), warnings, {
        "bad_question_quotes": bad_q,
        "bad_answer_quotes": bad_a,
        "dropped": dropped,
        "kept": len(kept),
    }
