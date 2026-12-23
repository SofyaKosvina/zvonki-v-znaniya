"""Тесты V2: JSON-извлечение, проверка цитат, дедупликация, судья противоречий, рекомендации, пайплайн."""
from __future__ import annotations

import json
import zipfile

import pytest

from app.config import Settings
from app.llm import ChatResult
from app.parser import FILES, Package, Table
from app.uploads import Document

from .helpers import FakeLLM, FakeV2LLM


def _pkg(qa_rows, cons_rows=None, rec_rows=None):
    return Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), qa_rows),
        "contradictions": Table(list(FILES["contradictions"][1]), cons_rows or []),
        "recommendations": Table(list(FILES["recommendations"][1]), rec_rows or []),
    }, warnings=[])


def test_v2_extract_json_and_repair():
    from app.v2_extract import extract_pairs_v2

    class Repair(FakeLLM):
        def __init__(self):
            super().__init__()
            self.n = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False):
            self.n += 1
            if self.n == 1:
                return ChatResult(text="вот ответ без json", prompt_tokens=10, completion_tokens=5)
            out = {"pairs": [{
                "тема": "Оплата",
                "вопрос": "Как пополнить счёт?",
                "ответ": "В личном кабинете.",
                "источник": "call_1.txt (10:00)",
                "цитата_вопроса": "Как пополнить счёт?",
                "цитата_ответа": "В личном кабинете.",
                "уверенность": 0.9,
                "флаги": ["вопрос реконструирован"],
            }]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(max_output_tokens=6000, max_model_len=16384, repair_attempts=2)
    fake = Repair()
    pkg, warns = extract_pairs_v2(fake, "system", "user", s, 4000)
    assert fake.n == 2
    rows = pkg.tables["qa"].rows
    assert len(rows) == 1
    assert rows[0][1] == "Оплата" and rows[0][2] == "Как пополнить счёт?"
    assert "уверенность=0.9" in rows[0][7] and "вопрос реконструирован" in rows[0][7]


def test_v2_dedupe_and_citations():
    from app.v2_global import dedupe_pairs, validate_citations

    s = Settings()
    docs = [
        Document("a.txt", "Клиент: Сколько стоит тариф? Оператор: 1000 рублей в месяц.", "a.txt"),
        Document("b.txt", "Клиент: Как подключить номер? Оператор: Через личный кабинет.", "b.txt"),
    ]
    rows = [
        ["P001", "Тарифы", "Сколько стоит тариф?", "1000 рублей в месяц", "a.txt (10:00)",
         "Сколько стоит тариф?", "1000 рублей в месяц", "уверенность=0.9; флаги: нет"],
        ["P002", "Тарифы", "Сколько стоит тариф", "1000 рублей в месяц", "a.txt (10:01)",
         "Сколько стоит тариф?", "1000 рублей в месяц", "уверенность=0.8; флаги: ответ неполный"],
        ["P003", "Подключение", "Как подключить номер?", "Через личный кабинет.", "b.txt (11:00)",
         "фраза, которой нет в тексте", "Через личный кабинет.", "уверенность=0.8; флаги: нет"],
    ]
    pkg = _pkg(rows)
    pkg2, warns, dstats = dedupe_pairs(pkg, s)
    assert len(pkg2.tables["qa"].rows) == 2
    merged = pkg2.tables["qa"].rows[0]
    assert "a.txt (10:00)" in merged[4] and "a.txt (10:01)" in merged[4]
    assert dstats["exact_removed"] == 1

    strict = Settings(v2_quote_policy="strict")
    pkg3, cwarns, cstats = validate_citations(pkg2, docs, settings=strict)
    assert cstats["bad_question_quotes"] == 1
    assert cstats["bad_answer_quotes"] == 0
    bad_row = [r for r in pkg3.tables["qa"].rows if r[4].startswith("b.txt")][0]
    assert "цитата_вопроса не найдена" in bad_row[7]
    assert any("цитата вопроса не найдена" in w for w in cwarns)

    pkg4, cwarns4, cstats4 = validate_citations(pkg2, docs, drop_unverified=True, settings=strict)
    assert cstats4["dropped"] == 1 and cstats4["kept"] == 1
    assert all(not r[4].startswith("b.txt") for r in pkg4.tables["qa"].rows)
    assert any("удалено строк с неподтверждёнными цитатами" in w for w in cwarns4)


def test_v2_contradictions_judge_and_numbers():
    from app.v2_contradictions import find_contradictions_v2

    rows = [
        ["P001", "Тарифы", "Сколько стоит тариф?", "1000 рублей в месяц", "a.txt (10:00)",
         "Сколько стоит тариф?", "1000 рублей в месяц", "уверенность=0.9; флаги: нет"],
        ["P002", "Тарифы", "Сколько стоит тариф?", "1500 рублей в месяц", "b.txt (10:05)",
         "Сколько стоит тариф?", "1500 рублей в месяц", "уверенность=0.9; флаги: нет"],
    ]
    pkg = _pkg(rows)

    class JudgeLLM(FakeLLM):
        def __init__(self, answer=True):
            super().__init__()
            self.answer = answer

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False):
            user = messages[-1]["content"]
            ids = __import__("re").findall(r"\[(c\d+)\]", user)
            decs = []
            for cid in ids:
                if self.answer:
                    decs.append({"id": cid, "is_contradiction": True, "тип": "фактическое",
                                 "серьёзность": "высокая", "приоритет": "1", "причина": "разные суммы"})
                else:
                    decs.append({"id": cid, "is_contradiction": False})
            return ChatResult(text=json.dumps({"decisions": decs}, ensure_ascii=False),
                              prompt_tokens=10, completion_tokens=20)

    s = Settings(reduce_concurrency=1, max_output_tokens=6000, max_model_len=16384)
    out, info, stats = find_contradictions_v2(JudgeLLM(True), s, pkg, "prompt")
    assert stats["confirmed"] == 1
    con = out.tables["contradictions"].rows
    assert len(con) == 1
    assert "1000 рублей" in con[0][3] and "1500 рублей" in con[0][3]
    assert con[0][8] == "фактическое" and con[0][10] == "1"
    out2, info2, stats2 = find_contradictions_v2(JudgeLLM(False), s, pkg, "prompt")
    assert stats2["confirmed"] == 0 and out2.tables["contradictions"].rows == []


def test_v2_recommendations_generation():
    from app.v2_recommendations import generate_recommendations_v2

    rows = [
        ["P001", "Оплата и лимиты", "Сколько стоит тариф?", "1000 рублей", "a.txt (10:00)",
         "Сколько стоит тариф?", "1000 рублей", "уверенность=0.9; флаги: нет"],
        ["P002", "Подключение", "Как подключить номер?", "Через ЛК", "b.txt (10:00)",
         "Как подключить номер?", "Через ЛК", "уверенность=0.9; флаги: нет"],
    ]

    class RecLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False):
            out = {"recommendations": [
                {"тема": "Оплата и лимиты", "действие": "Актуализировать прайс", "обоснование": "Расхождения", "приоритет": "1"},
                {"тема": "Подключение", "действие": "Дополнить инструкцию", "обоснование": "Пробел", "приоритет": "2"},
            ]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(recommendations_max=25, max_output_tokens=6000, max_model_len=16384, decision_max_tokens=4000)
    pkg, info, stats = generate_recommendations_v2(RecLLM(), s, _pkg(rows), "prompt")
    recs = pkg.tables["recommendations"].rows
    assert len(recs) == 2 and recs[0][1] == "Оплата и лимиты"
    assert stats["themes"] == 2


def test_v2_pipeline_end_to_end(tmp_path, monkeypatch):
    from app import db, pipeline_v2
    from app.pipeline import job_dir
    from app.uploads import ingest_uploads

    settings = pipeline_v2.settings
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline_mode", "v2")
    monkeypatch.setattr(settings, "batch_doc_tokens", 20000)
    monkeypatch.setattr(settings, "reduce_concurrency", 1)
    monkeypatch.setattr(pipeline_v2, "LLMClient", lambda s: FakeV2LLM())
    db.init_db()

    job_id = "v2job"
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    items = [
        {"filename": "call_1.txt", "data": "Клиент: Как пополнить лицевой счёт? Оператор: В личном кабинете или по счёту.".encode(), "too_large": False},
        {"filename": "call_2.txt", "data": "Клиент: Когда включат связь? Оператор: Обещали в течение пяти минут.".encode(), "too_large": False},
    ]
    res = ingest_uploads(items, jdir, settings)
    meta = {"docs": [{"name": d.name, "stored": d.stored} for d in res.docs], "stats": res.stats}
    db.create_job(job_id, meta)

    stats = pipeline_v2._run_v2(job_id)
    assert stats["pipeline"] == "v2"
    assert stats["pairs"] == 2
    assert stats["coverage_pct"] == 100.0
    assert stats["partial"] is False
    assert stats["recommendations"] == 1
    assert stats["themes"] == 1
    res_dir = job_dir(job_id) / "result"
    for n in {"резюме.csv", "вопрос-ответ.csv", "противоречия.csv", "рекомендации.csv"}:
        assert (res_dir / n).exists()
    with zipfile.ZipFile(res_dir / "result.zip") as zf:
        assert len(zf.namelist()) == 4
    job = db.get_job(job_id)
    assert job["status"] == "done" and job["progress"] == 100

def test_v2_llm_json_mode_and_seed(monkeypatch):
    from app.llm import LLMClient

    s = Settings(seed=42, json_mode=True, temperature=0.0)
    llm = LLMClient(s)
    seen = []

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def fake_post(url, **kwargs):
        seen.append(kwargs.get("json", {}))
        return Resp()

    monkeypatch.setattr(llm._http, "post", fake_post)
    res = llm.chat([{"role": "user", "content": "x"}], max_tokens=100, json_mode=True)
    assert res.text == "{}"
    assert seen[0]["seed"] == 42
    assert seen[0]["response_format"] == {"type": "json_object"}
    llm.close()

def test_v3_filter_pairs_drops_declarative_and_operator_questions():
    from app.v2_global import filter_pairs

    rows = [
        ["P001", "тест", "Можно ли подключить телефонию с одним номером?", "Можно подключить.", "a.txt", "q", "a", "уверенность=0.9; флаги: нет"],
        ["P002", "тест", "Я просто его заведу, я закину, то пару тройку звонков проведу и по воронкам посмотрю, как оно работает.", "Исходящий обзвон, да.", "a.txt", "q", "a", "уверенность=0.8; флаги: нет"],
        ["P003", "тест", "Какую ошибку выдаёт приложение?", "Уточните, какую ошибку выдаёт приложение конкретно.", "a.txt", "q", "a", "уверенность=0.8; флаги: нет"],
    ]
    pkg, warns, stats = filter_pairs(_pkg(rows))
    assert stats["before"] == 3 and stats["after"] == 1 and stats["dropped"] == 2
    assert pkg.tables["qa"].rows[0][2] == "Можно ли подключить телефонию с одним номером?"


def test_v3_alignment_recovers_paraphrased_quote_and_rejects_fabricated():
    from app.v2_global import validate_citations

    docs = [Document("a.txt", "Сотрудник, 11:16:19 , Про аудиофайл нет записи ролика в студии.\nКлиент, 11:16:42 , Хорошо.", "a.txt")]
    rows = [
        ["P001", "аудиоролик", "Можно ли сделать аудиоролик?", "Запись ролика в студии не входит.", "a.txt",
         "Про аудиофайл нет записи ролика в студии.", "Про аудиофайл нет запись ролика в студии", "уверенность=0.9; флаги: нет"],
        ["P002", "уведомление", "Как я узнаю о выполнении?", "Вам придёт уведомление на почту.", "a.txt",
         "Как я узнаю о выполнении?", "Вам придет уведомление на почту или вам позвонят.", "уверенность=0.8; флаги: нет"],
    ]
    s = Settings()
    pkg, warns, stats = validate_citations(_pkg(rows), docs, drop_unverified=False, settings=s)
    assert stats["aligned_answer_quotes"] >= 1
    kept = pkg.tables["qa"].rows[0]
    assert "записи ролика в студии" in kept[6]
    assert "не найдена" not in kept[7]
    pkg2, _, stats2 = validate_citations(_pkg(rows), docs, drop_unverified=True, settings=s)
    assert stats2["dropped"] == 1 and len(pkg2.tables["qa"].rows) == 1

def test_v3_map_retry_recovers_doc_missed_in_mixed_batch(tmp_path, monkeypatch):
    from app import db, pipeline_v2
    from app.llm import ChatResult
    from app.pipeline import job_dir
    from app.uploads import ingest_uploads
    from .helpers import FakeV2LLM

    class MixedBatchFake(FakeV2LLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False):
            system = messages[0]["content"]
            user = messages[-1]["content"]
            if "Извлеки из них содержательные пары" in system:
                blocks = __import__("re").findall(r"=== ЗВОНОК: (.+?) ===\n(.*?)\n=== КОНЕЦ ЗВОНКА ===", user, flags=__import__("re").S)
                if len(blocks) > 1:
                    # имитируем пропуск всех блоков в смешанном батче
                    return ChatResult(text=json.dumps({"pairs": []}, ensure_ascii=False), prompt_tokens=10, completion_tokens=5)
                label, text = blocks[0]
                quote = text.strip()[:120]
                out = {"pairs": [{
                    "тема": "Оплата", "вопрос": f"Можно ли получить ответ из {label}?", "ответ": f"Ответ по {label}.",
                    "источник": label, "цитата_вопроса": quote, "цитата_ответа": quote,
                    "уверенность": 0.9, "флаги": [],
                }]}
                return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage, json_mode=json_mode)

    settings = pipeline_v2.settings
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline_mode", "v3")
    monkeypatch.setattr(settings, "batch_doc_tokens", 20000)
    monkeypatch.setattr(settings, "reduce_concurrency", 1)
    monkeypatch.setattr(pipeline_v2, "LLMClient", lambda s: MixedBatchFake())
    db.init_db()
    job_id = "v3retry"
    jdir = job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    items = [
        {"filename": "call_1.txt", "data": "Клиент: Как пополнить счёт? Оператор: В личном кабинете.".encode(), "too_large": False},
        {"filename": "call_2.txt", "data": "Клиент: Когда включат связь? Оператор: В течение пяти минут.".encode(), "too_large": False},
    ]
    res = ingest_uploads(items, jdir, settings)
    meta = {"docs": [{"name": d.name, "stored": d.stored} for d in res.docs], "stats": res.stats}
    db.create_job(job_id, meta)
    stats = pipeline_v2._run_v2(job_id)
    assert stats["pairs"] == 2
    assert stats["v2"]["retry"]["recovered_docs"] == 2
    assert stats["v2"]["retry"]["added_pairs"] == 2

