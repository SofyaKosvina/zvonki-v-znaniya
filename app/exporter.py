"""Финализация результата: дедупликация, нумерация, резюме, запись CSV и ZIP."""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .parser import FILES, Package, Table


@dataclass
class FinalizeStats:
    """Сводные показатели задания для формирования резюме.csv."""
    files_uploaded: int = 0
    docs_total: int = 0
    duplicates: int = 0
    fragments: int = 0
    coverage_pct: float = 100.0
    partial: bool = False
    batches_total: int = 0
    batches_failed: int = 0
    docs_without_pairs: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    merge_fallback: bool = False
    reduce_fallbacks: int = 0
    model_limitations: str = ""
    failed_batch_notes: list[str] = field(default_factory=list)


SUMMARY_REQUIRED = [
    "Сколько файлов/звонков/фрагментов обработано",
    "Сколько диалогов и сколько уникальных разговоров после объединения дублей",
    "Сколько тем выделено",
    "Сколько уникальных пар получено",
    "Сколько противоречий",
    "Покрытие исходных данных, %",
    "Сколько звонков не дали ни одной содержательной пары и почему",
    "Основные ограничения",
]


def dedupe_and_renumber(pkg: Package) -> tuple[Package, list[str]]:
    """Объединяет смысловые дубли, сортирует строки и перенумеровывает ID (P001…, K01…, R01…)."""
    warnings: list[str] = []
    tables: dict[str, Table] = {}

    # --- вопрос-ответ ---
    cols = FILES["qa"][1]
    src = pkg.tables.get("qa") or Table(list(cols), [])
    seen: dict[tuple, list[str]] = {}
    order: list[tuple] = []
    for r in src.rows:
        row = list((r + [""] * len(cols))[: len(cols)])
        key = (row[1].strip().casefold(), row[2].strip().casefold(), row[3].strip().casefold())
        if key in seen:
            existing = seen[key]
            # объединяем источники
            srcs = [s.strip() for s in re.split(r";\s*", existing[4]) if s.strip()]
            for s in re.split(r";\s*", row[4]):
                s = s.strip()
                if s and s not in srcs:
                    srcs.append(s)
            existing[4] = "; ".join(srcs)
            warnings.append("вопрос-ответ: объединены смысловые дубли")
            continue
        row[0] = ""
        seen[key] = row
        order.append(key)
    rows = [seen[k] for k in order]
    rows.sort(key=lambda r: (r[1].casefold(), r[2].casefold()))
    for i, r in enumerate(rows, start=1):
        r[0] = f"P{i:03d}"
    tables["qa"] = Table(list(cols), rows)

    # --- противоречия ---
    cols = FILES["contradictions"][1]
    src = pkg.tables.get("contradictions") or Table(list(cols), [])
    seen2: dict[tuple, list[str]] = {}
    order2: list[tuple] = []
    for r in src.rows:
        row = list((r + [""] * len(cols))[: len(cols)])
        key = (row[1].strip().casefold(), row[2].strip().casefold(), row[3].strip().casefold())
        if key in seen2:
            warnings.append("противоречия: объединены дубли")
            continue
        row[0] = ""
        seen2[key] = row
        order2.append(key)
    rows2 = [seen2[k] for k in order2]
    rows2.sort(key=lambda r: (r[10], r[1].casefold(), r[2].casefold()))
    for i, r in enumerate(rows2, start=1):
        r[0] = f"K{i:02d}"
    tables["contradictions"] = Table(list(cols), rows2)

    # --- рекомендации ---
    cols = FILES["recommendations"][1]
    src = pkg.tables.get("recommendations") or Table(list(cols), [])
    seen3: dict[tuple, list[str]] = {}
    order3: list[tuple] = []
    for r in src.rows:
        row = list((r + [""] * len(cols))[: len(cols)])
        key = (row[1].strip().casefold(), row[2].strip().casefold())
        if key in seen3:
            warnings.append("рекомендации: объединены дубли")
            continue
        row[0] = ""
        seen3[key] = row
        order3.append(key)
    rows3 = [seen3[k] for k in order3]
    rows3.sort(key=lambda r: (int(re.sub(r"\D", "", r[4]) or 3), r[1].casefold()))
    for i, r in enumerate(rows3, start=1):
        r[0] = f"R{i:02d}"
    tables["recommendations"] = Table(list(cols), rows3)

    tables["summary"] = pkg.tables.get("summary") or Table(list(FILES["summary"][1]), [])
    return Package(tables=tables, warnings=list(pkg.warnings) + warnings), warnings


def _fmt_pct(v: float) -> str:
    """Форматирует процент покрытия (100 без дробной части, иначе до десятых)."""
    if v >= 99.95:
        return "100"
    return f"{v:.1f}".rstrip("0").rstrip(".")


def build_summary(stats: FinalizeStats, pkg: Package) -> Table:
    """Формирует резюме.csv: обязательные показатели считает бэкенд, дополнительные строки берёт из резюме модели, добавляет ограничения и пояснения."""
    cols = FILES["summary"][1]
    themes = {r[1].strip() for r in pkg.tables["qa"].rows if r[1].strip()}
    pairs_n = len(pkg.tables["qa"].rows)
    contr = pkg.tables["contradictions"].rows
    by_type = {t: 0 for t in ("фактическое", "потенциальное", "контекстное", "ошибка ASR")}
    for r in contr:
        by_type[r[8]] = by_type.get(r[8], 0) + 1

    # ограничения
    limits = ["ASR", "дубли", "отсутствие таймкодов"]
    explain_parts: list[str] = []
    if stats.partial or stats.coverage_pct < 99.5:
        limits.append(f"обработано {_fmt_pct(stats.coverage_pct)}% расшифровок")
    if stats.merge_fallback:
        limits.append("склейка батчей выполнена без LLM")
    elif stats.reduce_fallbacks:
        limits.append(f"часть склейки выполнена без LLM (групп: {stats.reduce_fallbacks})")
    if stats.validation_warnings:
        limits.append(f"замечаний валидации: {len(stats.validation_warnings)}")
    if stats.failed_batch_notes:
        explain_parts.append("; ".join(stats.failed_batch_notes[:5]))
    if stats.model_limitations:
        explain_parts.append(stats.model_limitations[:500])

    no_pairs_val = str(len(stats.docs_without_pairs))
    no_pairs_explain = ""
    if stats.docs_without_pairs:
        no_pairs_explain = "не дали содержательных пар: " + ", ".join(stats.docs_without_pairs[:15])
        if len(stats.docs_without_pairs) > 15:
            no_pairs_explain += f" и ещё {len(stats.docs_without_pairs) - 15}"
    if stats.batches_failed:
        no_pairs_explain = (no_pairs_explain + "; " if no_pairs_explain else "") + f"не обработано батчей: {stats.batches_failed}"

    processed_value = f"{stats.files_uploaded} файлов, {stats.docs_total} звонков"
    if stats.fragments:
        processed_value += f", {stats.fragments} фрагментов"
    unique_value = f"{stats.docs_total + stats.duplicates} диалогов, {stats.docs_total} уникальных"

    rows = [
        ["Сколько файлов/звонков/фрагментов обработано", processed_value, f"дублей объединено: {stats.duplicates}" if stats.duplicates else ""],
        ["Сколько диалогов и сколько уникальных разговоров после объединения дублей", unique_value, ""],
        ["Сколько тем выделено", str(len(themes)), ""],
        ["Сколько уникальных пар получено", str(pairs_n), ""],
        [
            "Сколько противоречий",
            str(len(contr)),
            f"фактических — {by_type['фактическое']}, потенциальных — {by_type['потенциальное']}, контекстных — {by_type['контекстное']}, ошибок ASR — {by_type['ошибка ASR']}",
        ],
        ["Покрытие исходных данных, %", _fmt_pct(stats.coverage_pct), "" if stats.coverage_pct >= 99.5 else f"обработано {_fmt_pct(stats.coverage_pct)}% расшифровок"],
        ["Сколько звонков не дали ни одной содержательной пары и почему", no_pairs_val, no_pairs_explain],
        ["Основные ограничения", "; ".join(limits), " ".join(explain_parts).strip()],
    ]

    # дополнительные строки из резюме модели (не дублирующие обязательные показатели)
    extra_rows: list[list[str]] = []
    src: Table = pkg.tables.get("summary") or Table(list(cols), [])
    for r in src.rows[:20]:
        cells = [(c or "").strip() for c in (list(r) + ["", "", ""])[:3]]
        if not cells[0] or cells[0] in SUMMARY_REQUIRED:
            continue
        # пропускаем строки об ошибке-заглушке
        if cells[0].strip().lower() == "ошибка":
            continue
        extra_rows.append(cells)
    return Table(list(cols), rows + extra_rows)


def write_results(pkg: Package, result_dir: Path) -> dict[str, Path]:
    """Пишет четыре CSV в кодировке UTF-8 с BOM и разделителем «;», без переводов строк внутри ячеек."""
    result_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, (fname, cols) in FILES.items():
        t = pkg.tables.get(key) or Table(list(cols), [])
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=";", quoting=csv.QUOTE_MINIMAL, lineterminator="\r\n")
        w.writerow(cols)
        for row in t.rows:
            row2 = [re.sub(r"[\r\n]+", " ", str(c or "")).strip() for c in row[: len(cols)]]
            row2 += [""] * (len(cols) - len(row2))
            w.writerow(row2)
        p = result_dir / fname
        p.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
        paths[key] = p
    return paths


def make_zip(paths: dict[str, Path], zip_path: Path) -> Path:
    """Упаковывает 4 CSV в result.zip."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key in ("summary", "qa", "contradictions", "recommendations"):
            p = paths[key]
            zf.write(p, arcname=FILES[key][0])
    return zip_path


def read_preview(csv_path: Path) -> dict:
    """Читает CSV для предпросмотра в браузере: колонки и строки."""
    text = csv_path.read_text(encoding="utf-8-sig")
    reader = csv.reader(io.StringIO(text), delimiter=";")
    rows = list(reader)
    if not rows:
        return {"columns": [], "rows": []}
    return {"columns": rows[0], "rows": rows[1:]}
