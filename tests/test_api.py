"""Интеграционный тест HTTP API через TestClient с заглушкой LLM."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app import pipeline
from app.config import settings

from .helpers import FakeV2LLM


def test_api_job_lifecycle(tmp_path, monkeypatch):
    from app import pipeline_v2

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline_mode", "v2")
    monkeypatch.setattr(pipeline_v2, "LLMClient", lambda s: FakeV2LLM())

    from app.main import app

    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/").status_code == 200

        # 422 при пустом/нечитаемом файле
        r = client.post("/api/jobs", files=[("files", ("empty.txt", b"   ", "text/plain"))])
        assert r.status_code == 422
        assert "Файлы не приняты" in r.json()["detail"]

        # нормальное задание
        content = "Клиент: Как пополнить лицевой счёт? Оператор: В личном кабинете или по счёту.".encode("utf-8")
        r = client.post("/api/jobs", files=[("files", ("call_1.txt", content, "text/plain"))])
        assert r.status_code == 200, r.text
        job_id = r.json()["id"]

        job = None
        for _ in range(100):
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            job = r.json()
            if job["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert job and job["status"] == "done", job
        assert job["result_ready"] is True
        assert job["progress"] == 100

        rz = client.get(f"/api/jobs/{job_id}/result.zip")
        assert rz.status_code == 200
        assert rz.headers["content-type"].startswith("application/zip")
        assert len(rz.content) > 100

        prev = client.get(f"/api/jobs/{job_id}/preview/qa")
        assert prev.status_code == 200
        data = prev.json()
        assert data["columns"][0] == "ID"
        assert len(data["rows"]) == 1

        one = client.get(f"/api/jobs/{job_id}/files/summary")
        assert one.status_code == 200
        assert "Сколько уникальных пар получено" in one.content.decode("utf-8-sig")

        assert client.get("/api/jobs/unknown").status_code == 404
        assert client.get("/api/jobs/unknown/result.zip").status_code == 404
