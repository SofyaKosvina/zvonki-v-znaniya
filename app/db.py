"""SQLite-хранилище заданий."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    coverage REAL,
    partial INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    error TEXT,
    uploads_meta TEXT,
    stats TEXT
)
"""


def _db_path() -> Path:
    """Возвращает путь к файлу SQLite (создаёт каталог данных при необходимости)."""
    settings.ensure_dirs()
    return settings.data_dir / "app.db"


def connect() -> sqlite3.Connection:
    """Открывает новое соединение SQLite с WAL-режимом и доступом к колонкам по имени."""
    conn = sqlite3.connect(str(_db_path()), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    """Создаёт таблицу заданий, если её ещё нет."""
    with connect() as conn:
        conn.execute(SCHEMA)


def create_job(job_id: str, uploads_meta: dict[str, Any]) -> None:
    """Добавляет новое задание в статусе queued и сохраняет метаданные загруженных файлов."""
    with connect() as conn:
        conn.execute(
            "INSERT INTO jobs (id, status, progress, created_at, uploads_meta) VALUES (?, 'queued', 0, ?, ?)",
            (job_id, time.time(), json.dumps(uploads_meta, ensure_ascii=False)),
        )


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    """Возвращает задание по id (JSON-поля раскладываются в Python-объекты) или None."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    for k in ("uploads_meta", "stats"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                d[k] = None
    d["partial"] = bool(d.get("partial"))
    return d


def update_job(job_id: str, **fields: Any) -> None:
    """Обновляет переданные поля задания (словари метаданных сериализуются в JSON)."""
    if not fields:
        return
    for k in ("uploads_meta", "stats"):
        if k in fields and fields[k] is not None and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], ensure_ascii=False)
    if "partial" in fields:
        fields["partial"] = 1 if fields["partial"] else 0
    cols = ", ".join(f"{k} = ?" for k in fields)
    vals = list(fields.values()) + [job_id]
    with connect() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", vals)


def count_queued() -> int:
    """Сколько заданий сейчас в очереди (статус queued)."""
    with connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM jobs WHERE status = 'queued'").fetchone()
    return int(row["c"]) if row else 0


def jobs_to_recover() -> list[str]:
    """Список заданий, которые нужно перезапустить после рестарта приложения (queued/running)."""
    with connect() as conn:
        rows = conn.execute("SELECT id FROM jobs WHERE status IN ('queued','running') ORDER BY created_at").fetchall()
    return [r["id"] for r in rows]


def old_jobs(retention_days: int) -> list[str]:
    """Возвращает id заданий старше срока хранения (для автоочистки)."""
    cutoff = time.time() - retention_days * 86400
    with connect() as conn:
        rows = conn.execute("SELECT id FROM jobs WHERE created_at < ?", (cutoff,)).fetchall()
    return [r["id"] for r in rows]


def delete_job(job_id: str) -> None:
    """Удаляет запись о задании из БД."""
    with connect() as conn:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
