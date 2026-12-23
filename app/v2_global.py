"""V3 глобальные детерминированные шаги: фильтр пар, дедупликация и проверка/выравнивание цитат."""
from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher

from .config import Settings
from .embeddings import Embedder, cosine, norm_text, text_similarity, tokens as stem_tokens
from .parser import FILES, Package, Table
from .uploads import Document

_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_QUESTION_WORD_RE = re.compile(
    r"\b(как|какой|какая|какое|какие|каком|какую|что|где|когда|почему|зачем|сколько|кто|чем|можно|"
    r"может|можете|нужно|нужен|нужна|есть|будет|будут|входит|ли|откуда|куда)\b",
    re.I,
)
_OPERATOR_PROMPT_RE = re.compile(
    r"^(уточните|подскажите|скажите|назовите|продиктуйте|можете уточнить|уточните, пожалуйста)\b",
    re.I,
)
_DECLARATIVE_START_RE = re.compile(r"^(я|мне|мы|нас|нам|просто|ну|вот|так|это|надо)\b", re.I)
_STATUS_ANSWER_RE = re.compile(
    r"(находится в работе|в работе у|заявк\w* .*в работе|обращени\w* .*в работе|передал\w* обращени|"
    r"менеджер\w* .*перезвон|перезвон\w*|не могу (сказать|назвать|предоставить|ответить)|уточню|"
    r"ожидайте звонка|свяж(ется|утся) с вами|в течение .* (дн|час))",
    re.I,
)
_STATUS_Q_RE = re.compile(r"(когда|статус|в работе|сроки|почему так долго|заявк|обращени|перезвон)", re.I)
_NO_KNOWLEDGE_ANSWER_RE = re.compile(
    r"(не могу (предоставить|пояснить|сказать|ответить|назвать|подсказать)|"
    r"лучше уточнить|уточнить (у|с) |вам перезвон|перезвонит|только через менеджера|"
    r"нет доступа к включению|передам запрос|передала ваш запрос|менеджер свяжется)",
    re.I,
)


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


def pair_quality_ok(row: list[str]) -> bool:
    """Отсеивает заведомо не-пары: встречные вопросы оператора и реплики-повествования вместо вопроса."""
    r = list(row) + [""] * 8
    q, a = str(r[2]).strip(), str(r[3]).strip()
    if len(q) < 10 or len(a) < 2:
        return False
    if _OPERATOR_PROMPT_RE.search(a) or a.endswith("?"):
        return False
    ql = q.lower()
    # вопрос должен содержать вопросительное слово (отсекает «Нам пока это не актуально?» и подобный мусор)
    if not _QUESTION_WORD_RE.search(ql):
        return False
    if "?" not in q and _DECLARATIVE_START_RE.search(ql):
        return False
    # ответы-отказы и переадресации без знаний («не могу предоставить», «уточните у менеджера», «вам перезвонят»)
    if _NO_KNOWLEDGE_ANSWER_RE.search(a):
        return False
    # статусные ответы-обещания из жалоб («заявка в работе», «менеджер перезвонит») — не знания о продукте
    if _STATUS_ANSWER_RE.search(a) and _STATUS_Q_RE.search(q):
        return False
    return True


def filter_pairs(pkg: Package) -> tuple[Package, list[str], dict]:
    """Детерминированно отбрасывает пары, не похожие на осмысленный вопрос клиента с ответом оператора."""
    rows = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    kept: list[list[str]] = []
    dropped: list[str] = []
    for raw in rows:
        r = [str(c or "").strip() for c in (list(raw) + [""] * 8)[:8]]
        if pair_quality_ok(r):
            kept.append(r)
        else:
            dropped.append(r[2][:80])
    warnings: list[str] = []
    if dropped:
        warnings.append(f"вопрос-ответ.csv: отфильтровано не-пар после map: {len(dropped)}")
    tables = dict(pkg.tables)
    tables["qa"] = Table(list(FILES["qa"][1]), kept)
    stats = {"before": len(rows), "after": len(kept), "dropped": len(dropped), "examples": dropped[:5]}
    return Package(tables=tables, warnings=list(pkg.warnings) + warnings), warnings, stats


def dedupe_pairs(pkg: Package, settings: Settings) -> tuple[Package, list[str], dict]:
    """Точная и близкая дедупликация QA-пар (одинаковый вопрос и совместимый ответ).

    Разные ответы на один вопрос НЕ сливаются — они остаются кандидатами в противоречия.
    """
    qa = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    warnings: list[str] = []
    before = len(qa)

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
                qsim = cosine(embs[i], embs[j])
                if qsim < qth:
                    continue
                asim = text_similarity(rows[i][3], rows[j][3])
                # при почти одинаковом вопросе мягче склеиваем близкие ответы-пересказы
                if qsim >= 0.94:
                    if asim < 0.55:
                        continue
                elif asim < ath:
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
            # представитель — самая полная формулировка ответа
            rep_idx = max(idxs, key=lambda k: (len(rows[k][3]), len(rows[k][6]), -k))
            rep = rows[rep_idx]
            for k in idxs:
                if k == rep_idx:
                    continue
                other = rows[k]
                rep[4] = _merge_sources(rep[4], other[4])
                rep[5] = _merge_quotes(rep[5], other[5])
                rep[6] = _merge_quotes(rep[6], other[6])
                rep[7] = _merge_notes(rep[7], other[7])
                near_removed += 1
            merged_rows.append(rep)
        rows = merged_rows

    for i, r in enumerate(rows, start=1):
        r[0] = f"P{i:03d}"
    if exact_removed:
        warnings.append(f"вопрос-ответ.csv: объединены точные дубли пар: {exact_removed}")
    if near_removed:
        warnings.append(f"вопрос-ответ.csv: объединены близкие дубли пар: {near_removed}")
    tables = dict(pkg.tables)
    tables["qa"] = Table(list(FILES["qa"][1]), rows)
    new_pkg = Package(tables=tables, warnings=list(pkg.warnings) + warnings)
    return new_pkg, warnings, {
        "before": before, "after": len(rows), "exact_removed": exact_removed, "near_removed": near_removed,
    }


def _norm_cite(s: str) -> str:
    """Нормализация цитаты/текста для проверки вхождения в источник."""
    t = str(s or "").lower().replace("ё", "е")
    return " ".join(t.split())


def _loose_cite(s: str) -> str:
    """Более мягкая нормализация: без пунктуации и пробелов."""
    t = _norm_cite(s)
    return re.sub(r"[^\w]+", "", t)


class _DocIndex:
    """Токенизированный документ с координатами слов для быстрого выравнивания цитат."""

    def __init__(self, name: str, text: str):
        self.name = name
        self.text = text
        self.norm = _norm_cite(text)
        self.loose = _loose_cite(text)
        self.tokens: list[str] = []
        self.spans: list[tuple[int, int]] = []
        self.positions: dict[str, list[int]] = defaultdict(list)
        self.stemmed = set(stem_tokens(text))
        for m in _TOKEN_RE.finditer(text):
            tok = m.group(0).lower().replace("ё", "е")
            idx = len(self.tokens)
            self.tokens.append(tok)
            self.spans.append((m.start(), m.end()))
            self.positions[tok].append(idx)


def _tokenize(text: str) -> list[str]:
    """Нормализованные токены текста для выравнивания."""
    return [m.group(0).lower().replace("ё", "е") for m in _TOKEN_RE.finditer(str(text or ""))]


def align_quote_to_source(quote: str, index: _DocIndex) -> tuple[float, str]:
    """Ищет в источнике ближайший по токенам фрагмент к цитате модели.

    Возвращает (похожесть 0..1, найденный дословный фрагмент исходника).
    Нужен для случая, когда модель пересказала/слегка исказила цитату, но факт в звонке есть.
    """
    q = _tokenize(quote)
    m = len(q)
    d = index.tokens
    if m < 2 or not d:
        return 0.0, ""
    anchors: list[tuple[int, int, str, list[int]]] = []
    seen: set[str] = set()
    for qi, tok in enumerate(q):
        if tok in seen:
            continue
        seen.add(tok)
        pos = index.positions.get(tok)
        if pos:
            anchors.append((len(pos), qi, tok, pos))
    if not anchors:
        return 0.0, ""
    anchors.sort(key=lambda x: x[0])
    tried: set[int] = set()
    best_score, best_text = 0.0, ""
    dn = len(d)
    for _freq, qi, _tok, poses in anchors[:4]:
        for pos in poses[:8]:
            base = pos - qi
            for delta in (-1, 0, 1):
                start = base + delta
                if start < 0:
                    start = 0
                if start + m > dn:
                    start = max(0, dn - m)
                if start in tried:
                    continue
                tried.add(start)
                win = d[start : start + m]
                if not win:
                    continue
                r = SequenceMatcher(None, q, win, autojunk=False).ratio()
                if r > best_score:
                    s = index.spans[start][0]
                    e = index.spans[start + len(win) - 1][1]
                    best_score, best_text = r, index.text[s:e]
        if best_score >= 0.9:
            break
    return best_score, best_text


def validate_citations(
    pkg: Package,
    docs: list[Document],
    drop_unverified: bool = False,
    settings: Settings | None = None,
) -> tuple[Package, list[str], dict]:
    """Проверяет цитаты по источникам; при небольшом расхождении выравнивает на реальный фрагмент исходника."""
    rows = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
    indexes = {d.name: _DocIndex(d.name, d.text) for d in docs}
    names = sorted(indexes.keys(), key=len, reverse=True)
    align_th = float(settings.v2_quote_align_threshold) if settings is not None else 0.5
    q_align_th = float(settings.v2_question_align_threshold) if settings is not None else 0.5
    policy = getattr(settings, "v2_quote_policy", "grounded") if settings is not None else "grounded"
    grounding_min = float(getattr(settings, "v2_grounding_min", 0.55)) if settings is not None else 0.55

    def resolve_docs(source: str) -> list[str]:
        src = str(source or "")
        found = [n for n in names if n in src]
        if found:
            return found
        low = src.lower()
        for n in names:
            stem = re.sub(r"\.txt$", "", n, flags=re.I)
            if len(stem) >= 4 and stem.lower() in low:
                found.append(n)
        return found[:5]

    def check_exact(quote: str, targets: list[str]) -> bool:
        qn = _norm_cite(quote)
        if not qn:
            return False
        ql = _loose_cite(quote)
        for nm in targets:
            idx = indexes[nm]
            if qn in idx.norm or (ql and ql in idx.loose):
                return True
        return False

    def check_or_align(quote: str, targets: list[str], threshold: float) -> tuple[bool, str]:
        if check_exact(quote, targets):
            return True, str(quote or "").strip()
        best_score, best_text = 0.0, ""
        for nm in targets:
            score, matched = align_quote_to_source(quote, indexes[nm])
            if score > best_score:
                best_score, best_text = score, matched
            if best_score >= threshold:
                break
        if best_score >= threshold and best_text:
            return True, best_text[:300].strip()
        return False, str(quote or "").strip()

    def grounding_coverage(text: str, targets: list[str]) -> float:
        ans = set(stem_tokens(text))
        if not ans:
            return 0.0
        best = 0.0
        for nm in targets:
            doc_set = indexes[nm].stemmed
            # значимые слова ответа, встречающиеся в документе (по основам слов)
            cov = len(ans & doc_set) / len(ans)
            if cov > best:
                best = cov
        return best

    kept: list[list[str]] = []
    bad_q = bad_a = dropped = aligned_q = aligned_a = grounded_q = grounded_a = 0
    for raw in rows:
        r = [str(c or "").strip() for c in (list(raw) + [""] * 8)[:8]]
        found = resolve_docs(r[4])
        targets = found if found else names
        q_exact = check_exact(r[5], targets)
        a_exact = check_exact(r[6], targets)
        if q_exact:
            q_ok, q_val = True, r[5]
        else:
            q_ok, q_val = check_or_align(r[5], targets, q_align_th)
            if q_ok:
                aligned_q += 1
                r[5] = q_val
            elif policy == "grounded" and grounding_coverage(r[2], targets) >= grounding_min:
                # вопрос реконструирован, но тема/слова вопроса подтверждаются текстом
                q_ok = True
                grounded_q += 1
                r[7] = _merge_notes(r[7], "уверенность=0.8; флаги: цитата_вопроса сводная")
        if a_exact:
            a_ok, a_val = True, r[6]
        else:
            a_ok, a_val = check_or_align(r[6], targets, align_th)
            if a_ok:
                aligned_a += 1
                r[6] = a_val
            elif policy == "grounded" and grounding_coverage(r[3], targets) >= grounding_min:
                # ответ — синтез/пересказ по источнику: проверяем опору по словам/числам
                a_ok = True
                grounded_a += 1
                best_score, best_text = 0.0, ""
                for nm in targets:
                    sc, mt = align_quote_to_source(r[6], indexes[nm])
                    if sc > best_score:
                        best_score, best_text = sc, mt
                if best_text:
                    r[6] = best_text[:300].strip()
                r[7] = _merge_notes(r[7], "уверенность=0.8; флаги: цитата_ответа сводная")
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
    if aligned_q or aligned_a:
        warnings.append(f"вопрос-ответ.csv: выровнено цитат по источнику (вопрос/ответ): {aligned_q}/{aligned_a}")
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
        "aligned_question_quotes": aligned_q,
        "aligned_answer_quotes": aligned_a,
        "grounded_question_quotes": grounded_q,
        "grounded_answer_quotes": grounded_a,
        "dropped": dropped,
        "kept": len(kept),
    }
