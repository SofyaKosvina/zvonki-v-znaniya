"""Компактная склейка результатов батчей: модель возвращает только решения (темы, дубли, противоречия), строки применяет код."""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable

from .config import Settings
from .llm import ContextOverflowError, LLMClient, OutputTruncatedError
from .parser import FILES, Package, Table, concat_packages
from .validator import sanitize_package


class DecisionParseError(Exception):
    """Ответ модели на reduce-решения не является корректным JSON нужной схемы."""

    def __init__(self, errors: list[str] | str):
        if isinstance(errors, str):
            errors = [errors]
        super().__init__("; ".join(errors))
        self.errors = list(errors)


@dataclass
class Decision:
    """Компактные решения reduce: канонические темы, отображение тем, группы дублей и новые противоречия."""
    themes: list[str] = field(default_factory=list)
    theme_map: dict[str, str] = field(default_factory=dict)
    duplicates: list[list[str]] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)


def _extract_json_object(text: str) -> dict:
    """Выделяет JSON-объект из ответа модели (снимает markdown-обёртку и текст вокруг)."""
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
        raise DecisionParseError("в ответе не найден JSON-объект")
    try:
        obj = json.loads(t[start : end + 1])
    except Exception as e:
        raise DecisionParseError(f"некорректный JSON: {e}") from e
    if not isinstance(obj, dict):
        raise DecisionParseError("ожидался JSON-объект")
    return obj


def parse_decisions(text: str) -> Decision:
    """Разбирает и валидирует компактные решения reduce из JSON-ответа модели."""
    obj = _extract_json_object(text)
    errors: list[str] = []
    themes_raw = obj.get("themes", [])
    if not isinstance(themes_raw, list):
        errors.append("themes должен быть списком строк")
        themes_raw = []
    themes = [str(x).strip() for x in themes_raw if str(x).strip()]

    tmap_raw = obj.get("theme_map", {})
    if not isinstance(tmap_raw, dict):
        errors.append("theme_map должен быть объектом {строка: строка}")
        tmap_raw = {}
    theme_map: dict[str, str] = {}
    for k, v in tmap_raw.items():
        ks, vs = str(k).strip(), str(v).strip()
        if ks and vs:
            theme_map[ks] = vs

    dups_raw = obj.get("duplicates", [])
    if dups_raw is None:
        dups_raw = []
    if not isinstance(dups_raw, list):
        errors.append("duplicates должен быть списком списков ID")
        dups_raw = []
    duplicates: list[list[str]] = []
    for grp in dups_raw:
        if not isinstance(grp, list):
            continue
        ids = [str(x).strip() for x in grp if str(x).strip()]
        if len(ids) >= 2:
            duplicates.append(ids)

    contr_raw = obj.get("contradictions", [])
    if contr_raw is None:
        contr_raw = []
    if not isinstance(contr_raw, list):
        errors.append("contradictions должен быть списком объектов")
        contr_raw = []
    contradictions: list[dict] = []
    for item in contr_raw:
        if not isinstance(item, dict):
            continue
        ids = item.get("ids", [])
        if not isinstance(ids, list):
            continue
        ids = [str(x).strip() for x in ids if str(x).strip()]
        if len(ids) < 2:
            continue
        norm_item = {
            "ids": ids,
            "причина": str(item.get("причина") or item.get("reason") or "расхождение в ответах").strip(),
            "тип": str(item.get("тип") or item.get("type") or "потенциальное").strip(),
            "серьёзность": str(item.get("серьёзность") or item.get("severity") or "средняя").strip(),
            "приоритет": str(item.get("приоритет") or item.get("priority") or "2").strip(),
        }
        contradictions.append(norm_item)

    if errors:
        raise DecisionParseError(errors)
    return Decision(themes=themes, theme_map=theme_map, duplicates=duplicates, contradictions=contradictions)


def _norm(s: str) -> str:
    """Нормализует строку для сравнения тем и поиска дублей."""
    return " ".join(str(s or "").replace("\ufeff", "").split()).casefold()


class DecisionReducer:
    """Склейка пакетов батчей в режиме «только решений»: строки QA и рекомендаций не переписываются моделью."""
    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        prompt: str,
        on_progress: Callable[[float], None] | None = None,
    ):
        """Сохраняет клиент LLM, настройки, промпт решений и callback прогресса."""
        self.llm = llm
        self.s = settings
        self.prompt = prompt
        self.on_progress = on_progress
        self.fallback_groups = 0
        self.fallback_warnings: list[str] = []
        self._lock = threading.Lock()

    def _fallback(self, pkgs: list[Package], reason: str) -> Package:
        """Локальный запасной вариант: склеивает пакеты без LLM и запоминает причину."""
        with self._lock:
            self.fallback_groups += 1
            self.fallback_warnings.append(reason)
        return concat_packages(pkgs)

    def _build_working(self, pkgs: list[Package]) -> Package:
        """Собирает рабочий пакет из группы с уникальными ID строк (P…, R…, K…)."""
        qa_cols = FILES["qa"][1]
        rec_cols = FILES["recommendations"][1]
        con_cols = FILES["contradictions"][1]
        sum_cols = FILES["summary"][1]
        qa_rows: list[list[str]] = []
        rec_rows: list[list[str]] = []
        con_rows: list[list[str]] = []
        sum_rows: list[list[str]] = []
        seen_lim: set[tuple[str, str]] = set()
        for p in pkgs:
            for r in (p.tables.get("qa") or Table(list(qa_cols), [])).rows:
                cells = [str(c or "").strip() for c in (list(r) + [""] * len(qa_cols))[: len(qa_cols)]]
                cells[0] = f"P{len(qa_rows) + 1:03d}"
                qa_rows.append(cells)
            for r in (p.tables.get("recommendations") or Table(list(rec_cols), [])).rows:
                cells = [str(c or "").strip() for c in (list(r) + [""] * len(rec_cols))[: len(rec_cols)]]
                cells[0] = f"R{len(rec_rows) + 1:02d}"
                rec_rows.append(cells)
            for r in (p.tables.get("contradictions") or Table(list(con_cols), [])).rows:
                cells = [str(c or "").strip() for c in (list(r) + [""] * len(con_cols))[: len(con_cols)]]
                cells[0] = f"K{len(con_rows) + 1:02d}"
                con_rows.append(cells)
            for r in (p.tables.get("summary") or Table(list(sum_cols), [])).rows:
                cells = [str(c or "").strip() for c in (list(r) + [""] * len(sum_cols))[: len(sum_cols)]]
                if cells and cells[0].lower() == "основные ограничения":
                    key = (cells[1], cells[2])
                    if key not in seen_lim:
                        seen_lim.add(key)
                        sum_rows.append(cells)
        return Package(
            tables={
                "summary": Table(list(sum_cols), sum_rows),
                "qa": Table(list(qa_cols), qa_rows),
                "contradictions": Table(list(con_cols), con_rows),
                "recommendations": Table(list(rec_cols), rec_rows),
            },
            warnings=[],
        )

    def _serialize_working(self, wp: Package) -> str:
        """Готовит компактный текст для LLM: строки с ID без длинных цитат."""
        lines: list[str] = ["ВОПРОСЫ-ОТВЕТЫ (ID; тема; вопрос; ответ; источник):"]
        qa = (wp.tables.get("qa") or Table([], [])).rows
        if qa:
            for r in qa:
                lines.append("; ".join([r[0], r[1], r[2], r[3], r[4]]))
        else:
            lines.append("(нет)")
        lines += ["", "РЕКОМЕНДАЦИИ (ID; тема; действие; обоснование; приоритет):"]
        recs = (wp.tables.get("recommendations") or Table([], [])).rows
        if recs:
            for r in recs:
                lines.append("; ".join([r[0], r[1], r[2], r[3], r[4]]))
        else:
            lines.append("(нет)")
        lines += ["", "ПРОТИВОРЕЧИЯ (ID; тема; вопрос; варианты ответов; источники; причина; тип; серьёзность; приоритет):"]
        cons = (wp.tables.get("contradictions") or Table([], [])).rows
        if cons:
            for r in cons:
                lines.append("; ".join([r[0], r[1], r[2], r[3], r[4], r[7], r[8], r[9], r[10]]))
        else:
            lines.append("(нет)")
        return "\n".join(lines)

    def _request_decisions(self, user: str, max_tokens: int) -> Decision:
        """Вызывает модель для решений, при ошибке формата делает ремонтные попытки."""
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": user},
        ]
        last_err: DecisionParseError | None = None
        for attempt in range(self.s.repair_attempts + 1):
            res = self.llm.chat(messages, max_tokens=max_tokens, stage="reduce")
            try:
                return parse_decisions(res.text)
            except DecisionParseError as e:
                last_err = e
                if attempt < self.s.repair_attempts:
                    messages = [
                        {"role": "system", "content": self.prompt},
                        {
                            "role": "user",
                            "content": user
                            + f"\n\nТвой предыдущий ответ не прошёл проверку: {'; '.join(e.errors)}. "
                            "Верни заново ТОЛЬКО валидный JSON-объект по схеме, без markdown и текста вокруг.",
                        },
                    ]
                    continue
                raise
        raise last_err or DecisionParseError("не удалось разобрать решения reduce")

    def _apply_decisions(self, wp: Package, dec: Decision) -> Package:
        """Применяет решения модели к строкам рабочего пакета детерминированным кодом."""
        tmap = {_norm(k): v.strip() for k, v in dec.theme_map.items() if str(k).strip() and str(v).strip()}

        def map_theme(theme: str) -> str:
            """Возвращает каноническую тему по карте модели (или исходную, если пары нет)."""
            return tmap.get(_norm(theme), theme)

        qa_rows = [list(r) for r in wp.tables["qa"].rows]
        rec_rows = [list(r) for r in wp.tables["recommendations"].rows]
        con_rows = [list(r) for r in wp.tables["contradictions"].rows]
        for rows in (qa_rows, rec_rows, con_rows):
            for r in rows:
                if len(r) > 1 and r[1]:
                    r[1] = map_theme(r[1])

        qa_by_id = {r[0]: r for r in qa_rows}
        rec_by_id = {r[0]: r for r in rec_rows}
        alias: dict[str, str] = {}
        dropped: set[str] = set()

        for grp in dec.duplicates:
            ids_q = [x for x in grp if x in qa_by_id and x not in dropped]
            if len(ids_q) >= 2:
                canon = qa_by_id[ids_q[0]]
                sources: list[str] = []
                for rid in ids_q:
                    row = qa_by_id[rid]
                    for part in re.split(r";\s*", row[4] or ""):
                        part_s = part.strip()
                        if part_s and part_s not in sources:
                            sources.append(part_s)
                    if rid != ids_q[0]:
                        alias[rid] = ids_q[0]
                        dropped.add(rid)
                if sources:
                    canon[4] = "; ".join(sources)
                continue
            ids_r = [x for x in grp if x in rec_by_id and x not in dropped]
            if len(ids_r) >= 2:
                for rid in ids_r[1:]:
                    alias[rid] = ids_r[0]
                    dropped.add(rid)

        def resolve(rid: str) -> str:
            """Разрешает ID с учётом объединённых дублей."""
            seen = set()
            while rid in alias and rid not in seen:
                seen.add(rid)
                rid = alias[rid]
            return rid

        qa_rows = [r for r in qa_rows if r[0] not in dropped]
        rec_rows = [r for r in rec_rows if r[0] not in dropped]
        qa_by_id = {r[0]: r for r in qa_rows}

        existing_keys = {
            (_norm(r[1]), _norm(r[2]), _norm(r[3])) for r in con_rows
        }
        for item in dec.contradictions:
            ids = []
            for x in item.get("ids", []):
                rx = resolve(x)
                if rx in qa_by_id and rx not in ids:
                    ids.append(rx)
            if len(ids) < 2:
                continue
            r1, r2 = qa_by_id[ids[0]], qa_by_id[ids[1]]
            if _norm(r1[3]) == _norm(r2[3]):
                continue
            variants = f"Вариант 1: {r1[3]} || Вариант 2: {r2[3]}"
            key = (_norm(r1[1]), _norm(r1[2]), _norm(variants))
            if key in existing_keys:
                continue
            row = [
                f"K{len(con_rows) + 1:02d}",
                r1[1] or r2[1],
                r1[2],
                variants,
                f"1) {r1[4]} || 2) {r2[4]}",
                r1[5],
                f"1) {r1[6]} || 2) {r2[6]}",
                f"Причина: {str(item.get('причина', '')).strip()}; Что проверить: сверить ответы по источникам",
                str(item.get("тип", "")).strip(),
                str(item.get("серьёзность", "")).strip(),
                str(item.get("приоритет", "")).strip(),
            ]
            con_rows.append(row)
            existing_keys.add(key)

        return Package(
            tables={
                "summary": wp.tables.get("summary") or Table(list(FILES["summary"][1]), []),
                "qa": Table(list(FILES["qa"][1]), qa_rows),
                "contradictions": Table(list(FILES["contradictions"][1]), con_rows),
                "recommendations": Table(list(FILES["recommendations"][1]), rec_rows),
            },
            warnings=[],
        )

    def _try_merge(self, pkgs: list[Package]) -> Package:
        """Одна попытка сведения группы: решения модели + применение кодом."""
        wp = self._build_working(pkgs)
        user = self._serialize_working(wp)
        input_tokens = self.llm.count_tokens(self.prompt) + self.llm.count_tokens(user) + 32
        max_tokens = min(self.s.decision_max_tokens, self.s.max_output_tokens, self.s.max_model_len - input_tokens - 256)
        if max_tokens < 1024:
            raise ContextOverflowError("недостаточно места в контексте для решений reduce")
        dec = self._request_decisions(user, max_tokens)
        return sanitize_package(self._apply_decisions(wp, dec)).package

    def _merge_group(self, pkgs: list[Package], depth: int = 0) -> Package:
        """Сводит группу пакетов компактными решениями; при переполнении/ошибке формата делит группу, на пределе — локальный fallback."""
        if len(pkgs) == 1:
            return pkgs[0]
        try:
            return self._try_merge(pkgs)
        except (ContextOverflowError, OutputTruncatedError, DecisionParseError) as e:
            max_depth = max(2, self.s.max_split_depth)
            if depth >= max_depth:
                return self._fallback(pkgs, f"группа из {len(pkgs)} пакетов: {type(e).__name__}")
            mid = len(pkgs) // 2
            left = self._merge_group(pkgs[:mid], depth + 1)
            right = self._merge_group(pkgs[mid:], depth + 1)
            try:
                return self._try_merge([left, right])
            except (ContextOverflowError, OutputTruncatedError, DecisionParseError) as e2:
                return self._fallback(
                    [left, right], f"итоговая склейка {len(pkgs)} пакетов: {type(e2).__name__}"
                )

    def merge(self, packages: list[Package]) -> Package:
        """Склеивает все пакеты: группирует по компактному бюджету, отправляет группы раунда параллельно, пока не останется один пакет."""
        if len(packages) == 1:
            return sanitize_package(packages[0]).package
        total_steps = max(1, len(packages) - 1)
        done = 0
        current = list(packages)
        safety = 0
        concurrency = max(1, int(self.s.reduce_concurrency))
        group_budget = max(4000, self.s.max_model_len - 11000)
        while len(current) > 1:
            safety += 1
            if safety > 50:
                raise RuntimeError("слишком много итераций склейки")
            chunks: list[list[Package]] = []
            cur: list[Package] = []
            cur_tokens = 0
            for p in current:
                t = self.llm.count_tokens(self._serialize_working(self._build_working([p]))) + 24
                if cur and cur_tokens + t > group_budget:
                    chunks.append(cur)
                    cur, cur_tokens = [], 0
                cur.append(p)
                cur_tokens += t
            if cur:
                chunks.append(cur)
            if all(len(c) == 1 for c in chunks):
                chunks = [current[i : i + 2] for i in range(0, len(current), 2)]
            new_current: list[Package | None] = [ch[0] if len(ch) == 1 else None for ch in chunks]
            merge_chunks = [(idx, ch) for idx, ch in enumerate(chunks) if len(ch) > 1]
            if not merge_chunks:
                raise RuntimeError("склейка не продвинулась")

            def merge_one(idx: int, ch: list[Package]) -> tuple[int, Package]:
                """Сводит один чанк раунда (выполняется в пуле потоков)."""
                merged = self._merge_group(ch, 0)
                return idx, sanitize_package(merged).package

            if concurrency > 1 and len(merge_chunks) > 1:
                with ThreadPoolExecutor(
                    max_workers=min(concurrency, len(merge_chunks)), thread_name_prefix="reduce-decisions"
                ) as pool:
                    futures = [pool.submit(merge_one, idx, ch) for idx, ch in merge_chunks]
                    for fut in as_completed(futures):
                        idx, pkg = fut.result()
                        new_current[idx] = pkg
                        done += 1
                        if self.on_progress:
                            self.on_progress(min(1.0, done / total_steps))
            else:
                for idx, ch in merge_chunks:
                    _, pkg = merge_one(idx, ch)
                    new_current[idx] = pkg
                    done += 1
                    if self.on_progress:
                        self.on_progress(min(1.0, done / total_steps))
            current = [p for p in new_current if p is not None]
        return sanitize_package(current[0]).package
