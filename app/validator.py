"""Валидация и лёгкое автоисправление таблиц после разбора."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parser import FILES, Package, Table

TYPE_ALLOWED = ["фактическое", "контекстное", "потенциальное", "ошибка ASR"]
SEVERITY_ALLOWED = ["низкая", "средняя", "высокая"]
PRIORITY_ALLOWED = ["1", "2", "3"]


@dataclass
class ValidationResult:
    """Результат валидации: очищенный пакет, предупреждения и счётчики исправлений."""
    package: Package
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def _clean(v: str) -> str:
    """Убирает BOM, лишние пробелы и переводы строк в значении ячейки."""
    return re.sub(r"\s+", " ", str(v or "").replace("\ufeff", "")).strip()


def _match_option(value: str, allowed: list[str], default: str) -> tuple[str, bool]:
    """Приводит значение к одному из допустимых вариантов (или к значению по умолчанию)."""
    v = _clean(value).lower()
    for a in allowed:
        if v == a.lower():
            return a, True
    # частичное совпадение (например, «фактическое противоречие»)
    for a in allowed:
        if a.lower() in v:
            return a, True
    return default, False


def sanitize_package(pkg: Package) -> ValidationResult:
    """Проверяет таблицы по чек-листу промпта: удаляет строки без обязательных полей, обрезает цитаты до 300 знаков, нормализует тип/серьёзность/приоритет, чистит пустые строки. Возвращает новый пакет и список предупреждений."""
    warnings: list[str] = list(pkg.warnings)
    counts: dict[str, int] = {}
    tables: dict[str, Table] = {}

    # --- вопрос-ответ ---
    fname, cols = FILES["qa"]
    t = pkg.tables.get("qa") or Table(list(cols), [])
    rows: list[list[str]] = []
    dropped = 0
    truncated = 0
    for r in t.rows:
        cells = [_clean(c) for c in (r + [""] * len(cols))[: len(cols)]]
        theme, question, answer = cells[1], cells[2], cells[3]
        source, q_q, q_a = cells[4], cells[5], cells[6]
        if not all([theme, question, answer, source, q_q, q_a]):
            dropped += 1
            continue
        for idx in (5, 6):
            if len(cells[idx]) > 300:
                cells[idx] = cells[idx][:300].rstrip()
                truncated += 1
        rows.append(cells)
    tables["qa"] = Table(list(cols), rows)
    if dropped:
        warnings.append(f"{fname}: удалено строк с незаполненными обязательными полями: {dropped}")
        counts["qa_dropped"] = dropped
    if truncated:
        warnings.append(f"{fname}: обрезаны цитаты длиннее 300 знаков: {truncated}")
        counts["qa_truncated"] = truncated

    # --- противоречия ---
    fname, cols = FILES["contradictions"]
    t = pkg.tables.get("contradictions") or Table(list(cols), [])
    rows = []
    dropped = 0
    bad_type = 0
    bad_sev = 0
    bad_pri = 0
    min_sources = 0
    for r in t.rows:
        cells = [_clean(c) for c in (r + [""] * len(cols))[: len(cols)]]
        theme, question, variants, sources = cells[1], cells[2], cells[3], cells[4]
        if not all([theme, question, variants, sources]):
            dropped += 1
            continue
        # минимум два источника
        src_markers = len(re.findall(r"(?:^|\|\|)\s*\d+\)", sources)) or (sources.count("||") + 1)
        if "||" not in sources and sources.count(";") < 1:
            min_sources += 1
            continue
        typ, ok = _match_option(cells[8], TYPE_ALLOWED, "потенциальное")
        if not ok:
            bad_type += 1
        cells[8] = typ
        sev, ok = _match_option(cells[9], SEVERITY_ALLOWED, "средняя")
        if not ok:
            bad_sev += 1
        cells[9] = sev
        pri, ok = _match_option(cells[10], PRIORITY_ALLOWED, "2")
        if not ok:
            bad_pri += 1
        cells[10] = pri
        rows.append(cells)
    tables["contradictions"] = Table(list(cols), rows)
    if dropped:
        warnings.append(f"{fname}: удалено строк с незаполненными обязательными полями: {dropped}")
        counts["contradictions_dropped"] = dropped
    if min_sources:
        warnings.append(f"{fname}: удалено строк без двух источников: {min_sources}")
        counts["contradictions_min_sources"] = min_sources
    for n, nm in ((bad_type, "тип"), (bad_sev, "серьёзность"), (bad_pri, "приоритет")):
        if n:
            warnings.append(f"{fname}: исправлено нестандартных значений «{nm}»: {n}")
            counts[f"contradictions_bad_{nm}"] = n

    # --- рекомендации ---
    fname, cols = FILES["recommendations"]
    t = pkg.tables.get("recommendations") or Table(list(cols), [])
    rows = []
    dropped = 0
    bad_pri = 0
    for r in t.rows:
        cells = [_clean(c) for c in (r + [""] * len(cols))[: len(cols)]]
        if not all([cells[1], cells[2]]):
            dropped += 1
            continue
        m = re.search(r"\d+", cells[4])
        if m:
            cells[4] = m.group(0)
        else:
            cells[4] = "3"
            bad_pri += 1
        rows.append(cells)
    tables["recommendations"] = Table(list(cols), rows)
    if dropped:
        warnings.append(f"{fname}: удалено строк с незаполненными темой/действием: {dropped}")
        counts["recommendations_dropped"] = dropped
    if bad_pri:
        warnings.append(f"{fname}: приоритет заменён на 3 в строках: {bad_pri}")
        counts["recommendations_bad_priority"] = bad_pri

    # --- резюме ---
    fname, cols = FILES["summary"]
    t = pkg.tables.get("summary") or Table(list(cols), [])
    rows = []
    for r in t.rows:
        cells = [_clean(c) for c in (r + [""] * len(cols))[: len(cols)]]
        if cells[0]:
            rows.append(cells)
    tables["summary"] = Table(list(cols), rows)

    return ValidationResult(package=Package(tables=tables, warnings=warnings), warnings=warnings, counts=counts)
