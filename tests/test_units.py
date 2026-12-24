"""Юнит-тесты: батчер, экспорт, загрузки, валидатор, темы."""
from __future__ import annotations

import io
import json
import zipfile

import pytest

from app.batcher import build_batches, split_document
from app.exporter import build_summary, dedupe_and_renumber, make_zip, read_preview, write_results, FinalizeStats
from app.parser import FILES, Package, Table
from app.uploads import Document, UploadError, ingest_uploads
from app.validator import sanitize_package

from .helpers import FakeLLM


def _pkg(qa_rows=None, contra_rows=None, rec_rows=None) -> Package:
    return Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), qa_rows or []),
        "contradictions": Table(list(FILES["contradictions"][1]), contra_rows or []),
        "recommendations": Table(list(FILES["recommendations"][1]), rec_rows or []),
    }, warnings=[])


def test_sanitize_drops_invalid_rows_and_normalizes():
    qa_rows = [
        ["P001", "Оплата", "Как пополнить счёт?", "В личном кабинете.", "call.txt", "Как пополнить счёт?", "В личном кабинете.", "уверенность=0.9, флаги: нет"],
        ["P002", "Оплата", "", "Ответ", "call.txt", "Цитата", "Цитата", "уверенность=0.5, флаги: нет"],
    ]
    contra = ["K01", "Оплата", "Вопрос", "Вариант 1: а || Вариант 2: б", "1) a (1) || 2) b (2)", "Цитата", "1) а || 2) б", "Причина: x; Что проверить: y", "странный тип", "очень высокая", "9"]
    recs = [["R01", "Оплата", "Обновить инструкцию", "Не хватает данных", "2"]]
    vr = sanitize_package(_pkg(qa_rows, [contra], recs))
    assert len(vr.package.tables["qa"].rows) == 1
    row = vr.package.tables["contradictions"].rows[0]
    assert row[8] == "потенциальное"
    assert row[9] == "высокая"
    assert row[10] == "2"
    assert any("удалено строк" in w for w in vr.warnings)


def test_batcher_packs_and_splits():
    docs = [Document("a.txt", "А" * 500), Document("b.txt", "Б" * 500)]
    batches = build_batches(docs, lambda t: max(1, len(t) // 10), budget=100)
    assert len(batches) >= 2
    assert all(b.tokens <= 110 for b in batches)
    big = Document("long.txt", "\n".join(["строка " + "x" * 80 for _ in range(100)]))
    frags = split_document(big, lambda t: max(1, len(t) // 10), budget=80)
    assert len(frags) > 1
    assert all("фрагмент" in f[0] for f in frags)


def test_export_roundtrip_and_zip(tmp_path):
    qa = [["P001", "Оплата", "Как пополнить счёт?", "В личном кабинете.", "call.txt", "Как пополнить счёт?", "В личном кабинете.", "уверенность=0.9, флаги: нет"]]
    rec = [["R01", "Оплата", "Обновить инструкцию", "Не хватает данных", "2"]]
    pkg = sanitize_package(_pkg(qa, [], rec)).package
    pkg, warns = dedupe_and_renumber(pkg)
    assert pkg.tables["qa"].rows[0][0] == "P001"
    assert pkg.tables["recommendations"].rows[0][0] == "R01"
    stats = FinalizeStats(files_uploaded=1, docs_total=1, coverage_pct=100.0, partial=False)
    pkg.tables["summary"] = build_summary(stats, pkg)
    assert pkg.tables["summary"].rows[0][0] == "Сколько файлов/звонков/фрагментов обработано"
    paths = write_results(pkg, tmp_path / "result")
    raw = paths["qa"].read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw
    prev = read_preview(paths["qa"])
    assert prev["columns"][0] == "ID" and len(prev["rows"]) == 1
    zp = make_zip(paths, tmp_path / "result" / "result.zip")
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
    assert names == {"резюме.csv", "вопрос-ответ.csv", "противоречия.csv", "рекомендации.csv"}


def test_llm_count_tokens_uses_root_tokenize(monkeypatch):
    from app.config import Settings
    from app.llm import LLMClient

    llm = LLMClient(Settings(vllm_base_url="http://vllm:8000/v1"))
    seen = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"count": 7}

    def fake_post(url, **kwargs):
        seen["url"] = url
        return Resp()

    monkeypatch.setattr(llm._http, "post", fake_post)
    assert llm.count_tokens("привет, мир") == 7
    assert seen["url"] == "http://vllm:8000/tokenize"
    llm.close()


def test_ingest_txt_json_cp1251_zip_and_rejects(tmp_path):
    from app.config import Settings
    s = Settings()
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("inner/good.txt", "Алло, добрый день. У меня вопрос по счёту. Подскажите, как пополнить?")
        zf.writestr("inner/__MACOSX/._x", "ignored")
        zf.writestr("bad.bin", "x")
    items = [
        {"filename": "c1.txt", "data": "Здравствуйте! Вопрос клиента про подключение услуги и тарифы, ответ оператора.".encode("cp1251"), "too_large": False},
        {"filename": "c2.json", "data": '{"messages":[{"role":"Клиент","text":"Сколько стоит подключение?"},{"role":"Оператор","text":"Тысяча рублей."}]}'.encode(), "too_large": False},
        {"filename": "dup.txt", "data": "Здравствуйте! Вопрос клиента про подключение услуги и тарифы, ответ оператора.".encode("cp1251"), "too_large": False},
        {"filename": "empty.txt", "data": b"   ", "too_large": False},
        {"filename": "img.png", "data": b"\x89PNG....", "too_large": False},
        {"filename": "arc.zip", "data": zip_buf.getvalue(), "too_large": False},
    ]
    res = ingest_uploads(items, tmp_path, s)
    names = [d.name for d in res.docs]
    assert "c1.txt" in names and "c2.json" in names and "good.txt" in names
    assert res.duplicates == 1
    reasons = {r["file"]: r["reason"] for r in res.rejected}
    assert reasons["empty.txt"] == "no_text"
    assert reasons["img.png"] == "unsupported_format"
    with pytest.raises(UploadError):
        ingest_uploads([{"filename": "x.txt", "data": b"", "too_large": False}], tmp_path / "job2", s)


def test_themes_consolidation_and_fallback():
    from app.config import Settings
    from app.llm import ChatResult
    from app.themes import consolidate_themes

    themes = [f"Тема номер {i}" for i in range(1, 16)]
    qa_rows = [[f"P{i:03d}", t, f"Вопрос {i}?", "Ответ.", "call.txt"] for i, t in enumerate(themes, 1)]
    pkg = _pkg(qa_rows)

    class ThemeLLM(FakeLLM):
        def __init__(self, bad_map=False):
            super().__init__()
            self.bad_map = bad_map

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            system, user = messages[0]["content"], messages[-1]["content"]
            if "Сгруппируй исходные темы" in system:
                out = {"themes": [f"Канон {i}" for i in range(1, 7)]}
            elif self.bad_map:
                out = {"theme_map": {}}
            else:
                canon_part, raw_part = user.split("ИСХОДНЫЕ ТЕМЫ (сопоставь все):")
                canon = [ln[2:].strip() for ln in canon_part.splitlines() if ln.startswith("- ")]
                raw = [ln[2:].strip() for ln in raw_part.splitlines() if ln.startswith("- ")]
                out = {"theme_map": {t: canon[i % len(canon)] for i, t in enumerate(raw)}}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(max_model_len=16384, max_output_tokens=6000, decision_max_tokens=4000, llm_concurrency=2)
    fake = ThemeLLM()
    new_pkg, info = consolidate_themes(fake, s, pkg)
    assert len(new_pkg.tables["qa"].rows) == 15
    assert {r[1] for r in new_pkg.tables["qa"].rows} == {f"Канон {i}" for i in range(1, 7)}
    assert info and "15 → 6" in info and "детерминированной" not in info

    new_pkg2, info2 = consolidate_themes(ThemeLLM(bad_map=True), s, pkg)
    got = {r[1] for r in new_pkg2.tables["qa"].rows}
    assert got <= {f"Канон {i}" for i in range(1, 7)} and got
    assert info2 and "детерминированной" in info2
