"""Фоновый воркер: очередь заданий, восстановление после перезапуска, очистка старых данных."""
from __future__ import annotations

import queue
import shutil
import threading

from . import db, metrics
from .config import settings
from .pipeline_base import job_dir
from .pipeline_v2 import run_job_v2

_q: "queue.Queue[str]" = queue.Queue()
_thread: threading.Thread | None = None
_stop = threading.Event()


def enqueue(job_id: str) -> None:
    """Добавляет задание в очередь и обновляет метрику размера очереди."""
    _q.put(job_id)
    metrics.JOBS_IN_QUEUE.set(_q.qsize())


def queue_size() -> int:
    """Текущий размер очереди."""
    return _q.qsize()


def _cleanup_old() -> None:
    """Удаляет задания и их каталоги старше срока хранения."""
    try:
        for jid in db.old_jobs(settings.retention_days):
            try:
                db.delete_job(jid)
            except Exception:
                pass
            shutil.rmtree(job_dir(jid), ignore_errors=True)
    except Exception:
        pass


def _loop() -> None:
    """Цикл воркера: берёт задания из очереди и выполняет их по одному."""
    while not _stop.is_set():
        try:
            job_id = _q.get(timeout=0.5)
        except queue.Empty:
            continue
        metrics.JOBS_IN_QUEUE.set(_q.qsize())
        metrics.JOBS_RUNNING.set(1)
        try:
            run_job_v2(job_id)
        finally:
            metrics.JOBS_RUNNING.set(0)
            _cleanup_old()
            _q.task_done()


def start_worker() -> None:
    """Запускает фоновый поток-воркер и возвращает в очередь незавершённые задания (после рестарта)."""
    global _thread
    if _thread and _thread.is_alive():
        return
    settings.ensure_dirs()
    db.init_db()
    for jid in db.jobs_to_recover():
        _q.put(jid)
    metrics.JOBS_IN_QUEUE.set(_q.qsize())
    _cleanup_old()
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="kb-worker", daemon=True)
    _thread.start()


def stop_worker() -> None:
    """Останавливает воркер (используется при завершении приложения)."""
    _stop.set()
    if _thread:
        _thread.join(timeout=5)
