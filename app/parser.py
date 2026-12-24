"""Структуры таблиц и пакета результата (4 CSV)."""
from __future__ import annotations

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
    """Пакет результата: 4 таблицы + предупреждения."""
    tables: dict[str, Table]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Сериализует пакет (все таблицы и предупреждения) в словарь."""
        return {"tables": {k: t.to_dict() for k, t in self.tables.items()}, "warnings": self.warnings}

    @classmethod
    def from_dict(cls, d: dict) -> "Package":
        """Восстанавливает пакет из словаря чекпоинта."""
        return cls(tables={k: Table.from_dict(v) for k, v in d["tables"].items()}, warnings=list(d.get("warnings", [])))
