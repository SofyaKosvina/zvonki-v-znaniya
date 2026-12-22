"""Разбор текстового пакета модели (4 CSV с маркерами) в таблицы."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

# Ключ -> (имя файла, колонки)
FILES: dict[str, tuple[str, list[str]]] = {
    "summary": ("резюме.csv", ["показатель", "значение", "пояснение"]),
    "qa": (
        "вопрос-ответ.csv",
        ["ID", "тема", "вопрос", "ответ", "источник", "цитата_вопроса", "цитата_ответа", "примечания"],
    ),
    "contradictions": (
        "противоречия.csv",
        [
            "ID",
            "тема",
            "вопрос",
            "варианты ответов",
            "источники",
            "цитата_вопроса",
            "цитаты_ответов",
            "причина и что проверить",
            "тип",
            "серьёзность",
            "приоритет",
        ],
    ),
    "recommendations": ("рекомендации.csv", ["ID", "тема", "действие", "обоснование", "приоритет"]),
}


@dataclass
class Table:
    """Плоская таблица CSV: колонки и строки (список списков строк)."""
    columns: list[str]
    rows: list[list[str]] = field(default_factory=list)

    def as_dicts(self) -> list[dict[str, str]]:
        """Возвращает строки как словари {колонка: значение}."""
        return [dict(zip(self.columns, r)) for r in self.rows]

    def to_dict(self) -> dict:
        """Сериализует таблицу в словарь (для чекпоинта parsed.json)."""
        return {"columns": self.columns, "rows": self.rows}

    @classmethod
    def from_dict(cls, d: dict) -> "Table":
        """Восстанавливает таблицу из словаря чекпоинта."""
        return cls(columns=list(d["columns"]), rows=[list(r) for r in d["rows"]])


@dataclass
class Package:
    """Результат ответа модели: 4 таблицы + предупреждения парсера."""
    tables: dict[str, Table]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Сериализует пакет (все таблицы и предупреждения) в словарь."""
        return {"tables": {k: t.to_dict() for k, t in self.tables.items()}, "warnings": self.warnings}

    @classmethod
    def from_dict(cls, d: dict) -> "Package":
        """Восстанавливает пакет из словаря чекпоинта."""
        return cls(tables={k: Table.from_dict(v) for k, v in d["tables"].items()}, warnings=list(d.get("warnings", [])))


def concat_packages(packages: list[Package]) -> Package:
    """Детерминированная склейка пакетов без LLM (запасной вариант, если reduce не удался).

    Для резюме сохраняются только строки «Основные ограничения» (без служебных строк
    отдельных батчей вроде «часть 1 из 13»); итоговое резюме собирает бэкенд.
    """
    tables: dict[str, Table] = {}
    warnings: list[str] = []
    for key, (_, cols) in FILES.items():
        rows: list[list[str]] = []
        seen_limitations: set[tuple[str, str]] = set()
        for p in packages:
            t = p.tables.get(key)
            if not t:
                continue
            if key == "summary":
                for r in t.rows:
                    cells = list((r + ["", "", ""])[:3])
                    if cells[0].strip().lower() != "основные ограничения":
                        continue
                    k = (cells[1].strip(), cells[2].strip())
                    if k not in seen_limitations:
                        seen_limitations.add(k)
                        rows.append(cells)
            else:
                rows.extend(t.rows)
        tables[key] = Table(list(cols), rows)
    return Package(tables=tables, warnings=warnings)


class PackageParseError(Exception):
    """Ошибка формата ответа модели: содержит список конкретных замечаний."""
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


MARKER_RE = re.compile(r"===\s*(FILE|CONTINUE|END FILE)\s*(?::\s*(.*?)\s*)?===", re.IGNORECASE)

_NAME_ALIASES = {
    "резюме.csv": "summary",
    "вопрос-ответ.csv": "qa",
    "противоречия.csv": "contradictions",
    "рекомендации.csv": "recommendations",
}


def _norm_name(name: str) -> str:
    """Нормализует имя файла из маркера (регистр, кавычки, путь, ё→е)."""
    n = (name or "").strip().strip("`'\"*_ ").lower().replace("ё", "е")
    if "/" in n or "\\" in n:
        n = n.replace("\\", "/").split("/")[-1]
    return n


def _lookup_key(name: str) -> str | None:
    """Сопоставляет имя файла из ответа с одним из четырёх ожидаемых ключей."""
    n = _norm_name(name)
    if n in _NAME_ALIASES:
        return _NAME_ALIASES[n]
    # терпимость к вариантам имени без .csv
    if not n.endswith(".csv"):
        n2 = n + ".csv"
        if n2 in _NAME_ALIASES:
            return _NAME_ALIASES[n2]
    return None


def _extract_blocks(text: str) -> list[tuple[str, str]]:
    """Возвращает [(имя_файла, содержимое)] по маркерам FILE/CONTINUE/END FILE."""
    blocks: list[tuple[str, list[str]]] = []
    cur_name: str | None = None
    cur_lines: list[str] = []
    pos = 0
    for m in MARKER_RE.finditer(text):
        if cur_name is not None:
            cur_lines.append(text[pos : m.start()])
        kind = m.group(1).upper()
        name = (m.group(2) or "").strip()
        if kind in ("FILE", "CONTINUE"):
            if cur_name is not None:
                # предыдущий блок не был закрыт END FILE — тоже засчитываем
                blocks.append((cur_name, cur_lines))
            cur_name = name
            cur_lines = []
        else:  # END FILE
            if cur_name is not None:
                blocks.append((cur_name, cur_lines))
                cur_name = None
                cur_lines = []
        pos = m.end()
    if cur_name is not None:
        blocks.append((cur_name, cur_lines))
    return [(n, "".join(parts)) for n, parts in blocks]


def _parse_csv_block(content: str, expected: list[str], filename: str) -> tuple[Table, list[str]]:
    """Разбирает один CSV-блок: проверяет заголовок, склеивает лишние разделители, дополняет недостающие колонки, убирает переводы строк внутри ячеек."""
    warnings: list[str] = []
    text = content.lstrip("\ufeff").strip("\r\n")
    # убираем возможные code fence строки внутри блока
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
    # пропускаем ведущие пустые строки
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        raise PackageParseError([f"{filename}: пустой блок"])
    text = "\n".join(lines)
    try:
        reader = csv.reader(io.StringIO(text), delimiter=";")
        raw_rows = [r for r in reader]
    except csv.Error as e:
        raise PackageParseError([f"{filename}: ошибка CSV ({e})"])
    if not raw_rows:
        raise PackageParseError([f"{filename}: нет строк"])
    header = [c.strip().lstrip("\ufeff") for c in raw_rows[0]]
    # убираем возможные пустые хвостовые колонки заголовка
    while header and header[-1] == "":
        header.pop()
    if header != expected:
        raise PackageParseError(
            [f"{filename}: заголовок не совпадает (получено {len(header)} колонок: {header[:11]}; ожидалось {len(expected)}: {expected})"]
        )
    ncols = len(expected)
    rows: list[list[str]] = []
    for r_i, r in enumerate(raw_rows[1:], start=2):
        if not any((c or "").strip() for c in r):
            continue  # пустая строка — пропускаем
        cells = [re.sub(r"\s+", " ", (c or "").replace("\ufeff", "")).strip() for c in r]
        if len(cells) > ncols:
            extra = "; ".join(c for c in cells[ncols - 1 :] if c)
            cells = cells[: ncols - 1] + [extra]
            warnings.append(f"{filename}: строка {r_i} содержала лишние разделители (склеено в последнюю колонку)")
        elif len(cells) < ncols:
            cells += [""] * (ncols - len(cells))
            warnings.append(f"{filename}: строка {r_i} содержала меньше колонок (дополнено пустыми)")
        rows.append(cells)
    return Table(columns=list(expected), rows=rows), warnings


def parse_package(text: str) -> Package:
    """Парсит ответ модели. Бросает PackageParseError со списком замечаний."""
    if not text or not text.strip():
        raise PackageParseError(["пустой ответ модели"])
    # убираем внешние code fence, если модель обернула весь ответ
    cleaned = text
    if "```" in cleaned:
        cleaned = re.sub(r"^\s*```[a-zA-Z]*\s*$", "", cleaned, flags=re.M)
        cleaned = re.sub(r"^\s*```\s*$", "", cleaned, flags=re.M)

    blocks = _extract_blocks(cleaned)
    if not blocks:
        raise PackageParseError(["не найдены маркеры === FILE: имя.csv === / === END FILE ==="])

    by_key: dict[str, str] = {}
    errors: list[str] = []
    for name, content in blocks:
        key = _lookup_key(name)
        if key is None:
            errors.append(f"неизвестное имя файла в маркере: {name!r}")
            continue
        if key in by_key:
            # повторный блок: если первый пустой — заменяем, иначе считаем ошибкой
            if by_key[key].strip():
                errors.append(f"{FILES[key][0]}: файл встречается несколько раз")
                continue
        by_key[key] = content

    warnings: list[str] = []
    tables: dict[str, Table] = {}
    for key, (fname, expected) in FILES.items():
        if key not in by_key:
            errors.append(f"{fname}: файл отсутствует")
            continue
        try:
            table, w = _parse_csv_block(by_key[key], expected, fname)
            tables[key] = table
            warnings.extend(w)
        except PackageParseError as e:
            errors.extend(e.errors)
    if errors:
        raise PackageParseError(errors)
    return Package(tables=tables, warnings=warnings)


def package_to_text(pkg: Package) -> str:
    """Сериализация пакета в текстовый формат с маркерами (для reduce)."""
    parts: list[str] = []
    for key in ("summary", "qa", "contradictions", "recommendations"):
        fname, cols = FILES[key]
        t = pkg.tables.get(key) or Table(columns=list(cols), rows=[])
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=";", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(cols)
        for row in t.rows:
            row2 = [re.sub(r"[\r\n]+", " ", str(c or "")) for c in row[: len(cols)]]
            row2 += [""] * (len(cols) - len(row2))
            w.writerow(row2)
        parts.append(f"=== FILE: {fname} ===\n{buf.getvalue().strip()}\n=== END FILE ===")
    return "\n".join(parts)


def tables_rows_text(pkg: Package) -> int:
    """Сколько всего строк данных в пакете (для логов/отладки)."""
    return sum(len(t.rows) for t in pkg.tables.values())
