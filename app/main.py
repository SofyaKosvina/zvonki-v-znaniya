"""FastAPI-приложение «Звонки в знания»: API, страница, метрики."""
from __future__ import annotations

import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app

from . import db, metrics, worker
from .config import settings
from .exporter import read_preview
from .parser import FILES
from .pipeline_base import job_dir
from .uploads import UploadError, ingest_uploads

STATIC_DIR = Path(__file__).resolve().parent / "static"
GENERIC_ERROR = "Сервис временно недоступен. Попробуйте повторить позже."


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Жизненный цикл приложения: инициализация БД/метрик/воркера при старте и остановка при выходе."""
    settings.ensure_dirs()
    db.init_db()
    metrics.init_metrics(settings.price_per_hour_rub)
    worker.start_worker()
    yield
    worker.stop_worker()


app = FastAPI(title="Звонки в знания", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/metrics", make_asgi_app())


@app.get("/healthz")
def healthz():
    """Проверка живости приложения для healthcheck Docker."""
    return {"status": "ok"}


@app.get("/")
def index():
    """Отдаёт главную страницу веб-интерфейса."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(...)):
    """Принимает multipart-загрузку: читает файлы с ограничением размера, проверяет и создаёт задание, ставит его в очередь. Возвращает id задания."""
    if len(files) > settings.max_files:
        raise HTTPException(status_code=422, detail=f"Слишком много файлов: {len(files)} (максимум {settings.max_files}).")
    if db.count_queued() + worker.queue_size() >= settings.max_queue:
        raise HTTPException(status_code=429, detail=GENERIC_ERROR)

    items: list[dict] = []
    for uf in files:
        name = uf.filename or "file"
        ext = os.path.splitext(name.lower())[1]
        limit = settings.max_zip_size if ext == ".zip" else settings.max_file_size
        data = await uf.read(limit + 1)
        await uf.close()
        items.append({"filename": name, "data": data, "too_large": len(data) > limit})

    job_id = uuid.uuid4().hex[:12]
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    try:
        res = ingest_uploads(items, jdir, settings)
    except UploadError as e:
        shutil.rmtree(jdir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=e.message)
    except Exception:
        shutil.rmtree(jdir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR)

    meta = {
        "docs": [{"name": d.name, "stored": d.stored} for d in res.docs],
        "stats": res.stats,
    }
    db.create_job(job_id, meta)
    metrics.JOBS_STARTED.inc()
    worker.enqueue(job_id)
    return {"id": job_id, "status": "queued"}


def _job_or_404(job_id: str) -> dict:
    """Возвращает задание из БД или 404."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Задание не найдено")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    """Статус задания для polling из браузера: статус, прогресс, покрытие, готовность результата."""
    job = _job_or_404(job_id)
    zip_path = job_dir(job_id) / "result" / "result.zip"
    result_ready = job["status"] == "done" and zip_path.exists()
    return {
        "id": job["id"],
        "status": job["status"],
        "progress": int(job["progress"] or 0),
        "coverage": job["coverage"],
        "partial": bool(job["partial"]),
        "result_ready": result_ready,
        "stats": job.get("stats") or {},
    }


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """Перезапускает упавшее задание с теми же загруженными файлами (очищает батчи и результат)."""
    job = _job_or_404(job_id)
    if job["status"] == "failed":
        if db.count_queued() + worker.queue_size() >= settings.max_queue:
            raise HTTPException(status_code=429, detail=GENERIC_ERROR)
        jdir = job_dir(job_id)
        shutil.rmtree(jdir / "batches", ignore_errors=True)
        shutil.rmtree(jdir / "result", ignore_errors=True)
        try:
            (jdir / "logs.txt").unlink(missing_ok=True)
        except Exception:
            pass
        db.update_job(job_id, status="queued", progress=0, error=None, coverage=None, partial=False, stats=None,
                      started_at=None, finished_at=None)
        metrics.JOBS_STARTED.inc()
        worker.enqueue(job_id)
    return {"id": job_id, "status": "queued" if job["status"] == "failed" else job["status"]}


def _require_done(job_id: str) -> dict:
    """Проверяет, что задание завершено, иначе 404."""
    job = _job_or_404(job_id)
    if job["status"] != "done":
        raise HTTPException(status_code=404, detail="Результат ещё не готов")
    return job


@app.get("/api/jobs/{job_id}/result.zip")
def download_zip(job_id: str):
    """Отдаёт result.zip с четырьмя CSV (Content-Disposition для автозагрузки)."""
    _require_done(job_id)
    p = job_dir(job_id) / "result" / "result.zip"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Результат не найден")
    return FileResponse(str(p), media_type="application/zip", filename=f"результат_{job_id}.zip")


@app.get("/api/jobs/{job_id}/files/{key}")
def download_file(job_id: str, key: str):
    """Отдаёт один CSV из результата."""
    _require_done(job_id)
    if key not in FILES:
        raise HTTPException(status_code=404, detail="Файл не найден")
    p = job_dir(job_id) / "result" / FILES[key][0]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Файл не найден")
    return FileResponse(str(p), media_type="text/csv; charset=utf-8", filename=FILES[key][0])


@app.get("/api/jobs/{job_id}/preview/{key}")
def preview_file(job_id: str, key: str):
    """Возвращает JSON с колонками и строками CSV для предпросмотра в браузере."""
    _require_done(job_id)
    if key not in FILES:
        raise HTTPException(status_code=404, detail="Файл не найден")
    p = job_dir(job_id) / "result" / FILES[key][0]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Файл не найден")
    data = read_preview(p)
    return JSONResponse({"name": FILES[key][0], "columns": data["columns"], "rows": data["rows"]})
