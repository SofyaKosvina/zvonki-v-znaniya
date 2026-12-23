"""Интеграционные тесты пайплайна с заглушкой LLM."""
from __future__ import annotations

import json
import zipfile

import pytest

from app import db, pipeline
from app.config import settings
from app.pipeline import job_dir
from app.uploads import ingest_uploads

from .helpers import FakeLLM


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline_mode", "legacy")
    monkeypatch.setattr(settings, "batch_doc_tokens", 20000)
    monkeypatch.setattr(settings, "merge_input_tokens", 14000)
    db.init_db()
    return tmp_path


def make_job(fake, files: list[tuple[str, bytes]], job_id: str = "job1") -> str:
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    items = [{"filename": n, "data": d, "too_large": False} for n, d in files]
    res = ingest_uploads(items, jdir, settings)
    meta = {"docs": [{"name": d.name, "stored": d.stored} for d in res.docs], "stats": res.stats}
    db.create_job(job_id, meta)
    return job_id


def test_single_batch_pipeline(env, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    job_id = make_job(fake, [
        ("call_1.txt", "Клиент: Здравствуйте, как пополнить лицевой счёт? Оператор: В личном кабинете или по счёту.".encode()),
        ("call_2.txt", "Клиент: Когда включат связь? Оператор: Обещали в течение пяти минут.".encode()),
    ])
    stats = pipeline._run(job_id)
    assert stats["coverage_pct"] == 100.0
    assert stats["partial"] is False
    assert stats["pairs"] == 2
    assert stats["merge_fallback"] is False
    assert [c[0] for c in fake.calls] == ["map"]  # один батч — без reduce
    job = db.get_job(job_id)
    assert job["status"] == "done" and job["progress"] == 100
    res_dir = job_dir(job_id) / "result"
    names = {"резюме.csv", "вопрос-ответ.csv", "противоречия.csv", "рекомендации.csv"}
    for n in names:
        assert (res_dir / n).exists()
    with zipfile.ZipFile(res_dir / "result.zip") as zf:
        assert set(zf.namelist()) == names
    # резюме: числа посчитаны бэкендом
    summary = (res_dir / "резюме.csv").read_text(encoding="utf-8-sig")
    assert "Сколько уникальных пар получено;2" in summary
    assert "Покрытие исходных данных, %;100" in summary


def test_multi_batch_reduce(env, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    monkeypatch.setattr(settings, "batch_doc_tokens", 120)
    long1 = ("Клиент: Вопрос про оплату и лимиты. Оператор: Ответ про оплату. " * 12).encode()
    long2 = ("Клиент: Вопрос про настройку услуг. Оператор: Ответ про настройку. " * 12).encode()
    job_id = make_job(fake, [("call_1.txt", long1), ("call_2.txt", long2)])
    stats = pipeline._run(job_id)
    stages = [c[0] for c in fake.calls]
    assert stages.count("map") >= 2
    assert "reduce" in stages
    assert stats["merge_fallback"] is False
    assert stats["batches_total"] >= 2
    assert stats["partial"] is False
    assert stats["coverage_pct"] == 100.0


def test_local_reduce_fallback_keeps_result(env, monkeypatch):
    from app.llm import OutputTruncatedError

    class ReduceTruncLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            if stage == "reduce":
                self.calls.append((stage, messages[-1]["content"]))
                raise OutputTruncatedError("ответ оборван по лимиту токенов")
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    fake = ReduceTruncLLM()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    monkeypatch.setattr(settings, "batch_doc_tokens", 120)
    long1 = ("Клиент: Вопрос про оплату и лимиты. Оператор: Ответ про оплату. " * 12).encode()
    long2 = ("Клиент: Вопрос про настройку услуг. Оператор: Ответ про настройку. " * 12).encode()
    job_id = make_job(fake, [("call_1.txt", long1), ("call_2.txt", long2)])
    stats = pipeline._run(job_id)
    job = db.get_job(job_id)
    assert job["status"] == "done"
    assert stats["pairs"] >= 2
    assert stats["merge_fallback"] is False
    assert stats["reduce_fallbacks"] >= 1
    assert stats["partial"] is True
    summary = (job_dir(job_id) / "result" / "резюме.csv").read_text(encoding="utf-8-sig")
    assert "часть склейки выполнена без LLM" in summary


def test_pipeline_decisions_mode(env, monkeypatch):
    import json
    from app.llm import ChatResult

    class DecisionFake(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            if stage == "reduce":
                self.calls.append((stage, messages[-1]["content"]))
                decision = {"themes": ["Оплата и лимиты"], "theme_map": {}, "duplicates": [], "contradictions": []}
                return ChatResult(text=json.dumps(decision, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    fake = DecisionFake()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    monkeypatch.setattr(settings, "batch_doc_tokens", 120)
    monkeypatch.setattr(settings, "reduce_mode", "decisions")
    monkeypatch.setattr(settings, "reduce_concurrency", 1)
    long1 = ("Клиент: Вопрос про оплату и лимиты. Оператор: Ответ про оплату. " * 12).encode()
    long2 = ("Клиент: Вопрос про настройку услуг. Оператор: Ответ про настройку. " * 12).encode()
    job_id = make_job(fake, [("call_1.txt", long1), ("call_2.txt", long2)])
    stats = pipeline._run(job_id)
    assert any(st == "reduce" for st, _ in fake.calls)
    assert stats["partial"] is False
    assert stats["merge_fallback"] is False
    assert stats["pairs"] >= 2


def test_map_runs_batches_in_parallel(env, monkeypatch):
    import threading
    import time

    class SlowLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self._lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            if stage == "map":
                with self._lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                time.sleep(0.15)
                try:
                    return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)
                finally:
                    with self._lock:
                        self.active -= 1
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    fake = SlowLLM()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    monkeypatch.setattr(settings, "batch_doc_tokens", 120)
    monkeypatch.setattr(settings, "map_concurrency", 3)
    docs = [(f"call_{i}.txt", ("Клиент: Вопрос про оплату и тарифы. Оператор: Ответ про оплату. " * 8).encode()) for i in range(4)]
    job_id = make_job(fake, docs)
    stats = pipeline._run(job_id)
    assert stats["pairs"] >= 1
    assert stats["batches_total"] >= 2
    assert sum(1 for st, _ in fake.calls if st == "map") >= 2
    assert fake.max_active >= 2
    assert stats["batches_failed"] == 0


def test_partial_result_on_transport_error(env, monkeypatch):
    fake = FakeLLM(fail_keyword="bad.txt")
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    monkeypatch.setattr(settings, "batch_doc_tokens", 120)
    good = ("Клиент: Вопрос про оплату. Оператор: Ответ про оплату. " * 10).encode()
    bad = ("Клиент: Вопрос про сбой. Оператор: Ответ про сбой. " * 10).encode()
    job_id = make_job(fake, [("good.txt", good), ("bad.txt", bad)])
    stats = pipeline._run(job_id)
    job = db.get_job(job_id)
    assert job["status"] == "done"
    assert job["partial"] is True
    assert 0 < stats["coverage_pct"] < 100
    res_dir = job_dir(job_id) / "result"
    summary = (res_dir / "резюме.csv").read_text(encoding="utf-8-sig")
    assert "Сколько уникальных пар получено;1" in summary
    assert "Покрытие исходных данных, %" in summary
    assert "Основные ограничения" in summary


def test_all_failed_marks_job_failed(env, monkeypatch):
    fake = FakeLLM(fail_keyword="ЗВОНОК:")
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    job_id = make_job(fake, [("call_1.txt", "Клиент: Вопрос. Оператор: Ответ. ".encode() * 5)])
    with pytest.raises(pipeline.PipelineError):
        pipeline._run(job_id)
    # run_job перехватывает ошибку и помечает задание failed
    pipeline.run_job(job_id)
    job = db.get_job(job_id)
    assert job["status"] == "failed"
    assert job["error"]


def test_parse_repair_cycle(env, monkeypatch):
    class RepairLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.attempts += 1
            if self.attempts == 1:
                from app.llm import ChatResult
                return ChatResult(text="упс, забыл маркеры", prompt_tokens=10, completion_tokens=5)
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    fake = RepairLLM()
    monkeypatch.setattr(pipeline, "LLMClient", lambda s: fake)
    job_id = make_job(fake, [("call_1.txt", "Клиент: Вопрос про тарифы? Оператор: Ответ про тарифы.".encode())])
    stats = pipeline._run(job_id)
    assert fake.attempts >= 2
    assert stats["pairs"] == 1
