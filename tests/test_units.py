"""Юнит-тесты: парсер, валидатор, батчер, экспорт, загрузки."""
from __future__ import annotations

import io
import zipfile

import pytest

from app.batcher import build_batches, split_document
from app.exporter import build_summary, dedupe_and_renumber, make_zip, read_preview, write_results, FinalizeStats
from app.parser import PackageParseError, concat_packages, parse_package, package_to_text
from app.uploads import Document, UploadError, ingest_uploads
from app.validator import sanitize_package

from .helpers import FakeLLM, sample_pkg_text


def test_parse_valid_package():
    pkg = parse_package(sample_pkg_text())
    assert set(pkg.tables) == {"summary", "qa", "contradictions", "recommendations"}
    assert len(pkg.tables["qa"].rows) == 1
    assert pkg.tables["qa"].rows[0][1] == "Оплата, лимиты и блокировка связи"
    assert pkg.tables["qa"].columns[0] == "ID"


def test_parse_requires_markers():
    with pytest.raises(PackageParseError) as e:
        parse_package("просто текст без маркеров")
    assert any("маркер" in m.lower() for m in e.value.errors)


def test_parse_missing_file_and_bad_header():
    txt = sample_pkg_text().replace("=== FILE: рекомендации.csv ===", "=== FILE: лишнее.csv ===")
    with pytest.raises(PackageParseError) as e:
        parse_package(txt)
    joined = " ".join(e.value.errors)
    assert "рекомендации.csv" in joined
    assert "неизвестное имя" in joined

    bad = sample_pkg_text().replace(
        "ID;тема;вопрос;ответ;источник;цитата_вопроса;цитата_ответа;примечания",
        "ID;тема;вопрос",
    )
    with pytest.raises(PackageParseError) as e2:
        parse_package(bad)
    assert any("заголовок" in m for m in e2.value.errors)


def test_parse_tolerates_extra_semicolon_and_code_fences():
    txt = "```\n" + sample_pkg_text().replace("уверенность=0.9, флаги: нет", "уверенность=0.9; флаги: ;") + "\n```"
    pkg = parse_package(txt)
    assert len(pkg.tables["qa"].rows) == 1
    assert pkg.warnings  # склеено в последнюю колонку


def test_sanitize_drops_invalid_rows_and_normalizes():
    contra = "K01;Оплата;Вопрос;Вариант 1: а || Вариант 2: б;1) a (1) || 2) b (2);Цитата;1) а || 2) б;Причина: x; Что проверить: y;странный тип;очень высокая;9"
    bad_qa = "P002;Оплата;;Ответ;call.txt;Цитата;Цитата;уверенность=0.5, флаги: нет"
    pkg = parse_package(sample_pkg_text(contra_row=contra, extra_qa=[bad_qa]))
    vr = sanitize_package(pkg)
    assert len(vr.package.tables["qa"].rows) == 1  # строка без вопроса удалена
    row = vr.package.tables["contradictions"].rows[0]
    assert row[8] == "потенциальное"  # тип нормализован
    assert row[9] == "средняя"
    assert row[10] == "2"
    assert any("удалено строк" in w for w in vr.warnings)


def test_batcher_packs_and_splits():
    docs = [Document("a.txt", "А" * 500), Document("b.txt", "Б" * 500)]
    batches = build_batches(docs, lambda t: max(1, len(t) // 10), budget=100)
    assert len(batches) >= 2
    assert all(b.tokens <= 110 for b in batches)
    # длинный документ режется на фрагменты
    big = Document("long.txt", "\n".join(["строка " + "x" * 80 for _ in range(100)]))
    frags = split_document(big, lambda t: max(1, len(t) // 10), budget=80)
    assert len(frags) > 1
    assert all("фрагмент" in f[0] for f in frags)


def test_export_roundtrip_and_zip(tmp_path):
    pkg = parse_package(sample_pkg_text(theme="Оплата"))
    pkg = sanitize_package(pkg).package
    pkg, warns = dedupe_and_renumber(pkg)
    assert pkg.tables["qa"].rows[0][0] == "P001"
    assert pkg.tables["recommendations"].rows[0][0] == "R01"
    stats = FinalizeStats(files_uploaded=1, docs_total=1, coverage_pct=100.0, partial=False)
    pkg.tables["summary"] = build_summary(stats, pkg)
    assert pkg.tables["summary"].rows[0][0] == "Сколько файлов/звонков/фрагментов обработано"
    paths = write_results(pkg, tmp_path / "result")
    raw = paths["qa"].read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM
    assert b"\r\n" in raw
    prev = read_preview(paths["qa"])
    assert prev["columns"][0] == "ID" and len(prev["rows"]) == 1
    zp = make_zip(paths, tmp_path / "result" / "result.zip")
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
    assert names == {"резюме.csv", "вопрос-ответ.csv", "противоречия.csv", "рекомендации.csv"}


def test_package_to_text_roundtrip():
    pkg = parse_package(sample_pkg_text())
    pkg2 = parse_package(package_to_text(pkg))
    assert pkg2.tables["qa"].rows == pkg.tables["qa"].rows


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


def test_concat_packages_keeps_only_limitations_from_summary():
    p1 = parse_package(sample_pkg_text())
    p2 = parse_package(sample_pkg_text(q="Второй вопрос?", a="Второй ответ."))
    p1.tables["summary"].rows += [
        ["Обработано файлов/фрагментов", "1", "часть 1 из 2"],
        ["Основные ограничения", "ASR", "общие ограничения"],
    ]
    p2.tables["summary"].rows += [
        ["Обработано фрагментов", "1", "из 2"],
        ["Основные ограничения", "ASR", "общие ограничения"],
    ]
    merged = concat_packages([p1, p2])
    assert len(merged.tables["qa"].rows) == 2
    summary_rows = merged.tables["summary"].rows
    assert [r[0] for r in summary_rows] == ["Основные ограничения"]
    assert len(summary_rows) == 1


def test_reducer_local_fallback_on_truncated_output():
    from app.config import Settings
    from app.llm import OutputTruncatedError
    from app.reduce import Reducer

    s = Settings(max_output_tokens=6000, max_model_len=16384, max_split_depth=2, merge_input_tokens=14000)
    p1 = parse_package(sample_pkg_text())
    p2 = parse_package(sample_pkg_text(q="Второй вопрос?", a="Второй ответ."))

    class TruncLLM:
        def __init__(self):
            self.calls = 0

        def count_tokens(self, text):
            return max(1, len(text) // 2 + 4)

        def close(self):
            pass

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls += 1
            raise OutputTruncatedError("ответ оборван по лимиту токенов")

    fake = TruncLLM()
    reducer = Reducer(fake, s, "reduce prompt")
    merged = reducer.merge([p1, p2])
    assert fake.calls >= 1
    assert reducer.fallback_groups >= 1
    assert reducer.fallback_warnings
    assert len(merged.tables["qa"].rows) == 2


def test_reducer_runs_chunks_in_parallel():
    import threading
    import time
    from app.config import Settings
    from app.reduce import Reducer

    class SlowReduceLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self._lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            if stage == "reduce":
                with self._lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                time.sleep(0.08)
                try:
                    return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)
                finally:
                    with self._lock:
                        self.active -= 1
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    s = Settings(merge_input_tokens=400, reduce_concurrency=2, max_output_tokens=6000, max_model_len=16384)
    pkgs = [parse_package(sample_pkg_text(q=f"Вопрос {i}?", a=f"Ответ {i}.")) for i in range(6)]
    fake = SlowReduceLLM()
    reducer = Reducer(fake, s, "reduce prompt")
    merged = reducer.merge(pkgs)
    assert fake.max_active >= 2
    assert len(merged.tables["qa"].rows) >= 1


def test_reducer_skips_hopeless_recombine():
    from app.config import Settings
    from app.llm import OutputTruncatedError
    from app.reduce import Reducer

    class TruncOnceLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self.reduce_calls = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            if stage == "reduce":
                self.reduce_calls += 1
                raise OutputTruncatedError("ответ оборван по лимиту токенов")
            return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)

    s = Settings(max_output_tokens=1024, max_model_len=16384, merge_input_tokens=14000, reduce_concurrency=1)
    p1 = parse_package(sample_pkg_text(q="Вопрос 1?", a="Ответ 1."))
    p2 = parse_package(sample_pkg_text(q="Вопрос 2?", a="Ответ 2."))
    p1.tables["qa"].rows[0][3] = "Очень длинный ответ. " * 80
    p2.tables["qa"].rows[0][3] = "Очень длинный ответ. " * 80
    fake = TruncOnceLLM()
    reducer = Reducer(fake, s, "reduce prompt")
    merged = reducer._merge_group([p1, p2], 0)
    assert fake.reduce_calls == 1  # повторный вызов на склейку половин не тратился
    assert reducer.fallback_groups == 1
    assert len(merged.tables["qa"].rows) == 2


def test_decision_reduce_applies_theme_map_and_duplicates():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.reduce_decisions import DecisionReducer

    p1 = parse_package(sample_pkg_text(theme="Оплата", q="Как пополнить счёт?", a="В личном кабинете.",
                                       source="call1.txt", qa="Пополните в личном кабинете."))
    p2 = parse_package(sample_pkg_text(theme="Платежи", q="Как пополнить лицевой счёт?", a="Через личный кабинет.",
                                       source="call2.txt", qa="Пополните в ЛК."))

    class DecisionLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls.append((stage, messages[-1]["content"]))
            decision = {
                "themes": ["Оплата и платежи"],
                "theme_map": {"Оплата": "Оплата и платежи", "Платежи": "Оплата и платежи"},
                "duplicates": [["P001", "P002"]],
                "contradictions": [],
            }
            return ChatResult(text=json.dumps(decision, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(reduce_mode="decisions", reduce_concurrency=1, max_output_tokens=6000, max_model_len=16384)
    fake = DecisionLLM()
    reducer = DecisionReducer(fake, s, "prompt")
    merged = reducer.merge([p1, p2])
    assert len(merged.tables["qa"].rows) == 1
    row = merged.tables["qa"].rows[0]
    assert row[1] == "Оплата и платежи"
    assert "call1.txt" in row[4] and "call2.txt" in row[4]
    assert reducer.fallback_groups == 0


def test_decision_reduce_builds_cross_batch_contradiction():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.reduce_decisions import DecisionReducer

    p1 = parse_package(sample_pkg_text(theme="Тарифы", q="Сколько стоит?", a="1000 рублей.",
                                       source="call1.txt", qq="Сколько стоит?", qa="Тысяча рублей."))
    p2 = parse_package(sample_pkg_text(theme="Цены", q="Сколько стоит?", a="1400 рублей.",
                                       source="call2.txt", qq="Сколько стоит?", qa="Тысяча четыреста."))

    class DecisionLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls.append((stage, messages[-1]["content"]))
            decision = {
                "themes": ["Тарифы и стоимость"],
                "theme_map": {"Тарифы": "Тарифы и стоимость", "Цены": "Тарифы и стоимость"},
                "duplicates": [],
                "contradictions": [{"ids": ["P001", "P002"], "причина": "разная цена", "тип": "фактическое",
                                    "серьёзность": "высокая", "приоритет": "1"}],
            }
            return ChatResult(text=json.dumps(decision, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(reduce_mode="decisions", reduce_concurrency=1, max_output_tokens=6000, max_model_len=16384)
    merged = DecisionReducer(DecisionLLM(), s, "prompt").merge([p1, p2])
    assert len(merged.tables["qa"].rows) == 2
    assert merged.tables["qa"].rows[0][1] == "Тарифы и стоимость"
    cons = merged.tables["contradictions"].rows
    assert len(cons) == 1
    row = cons[0]
    assert row[2] == "Сколько стоит?"
    assert "1000 рублей" in row[3] and "1400 рублей" in row[3]
    assert row[4].startswith("1) call1.txt") and "|| 2) call2.txt" in row[4]
    assert row[8] == "фактическое"


def test_decision_reduce_rejects_false_duplicates():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.reduce_decisions import DecisionReducer

    p1 = parse_package(sample_pkg_text(theme="Тарифы", q="Сколько номеров в базовом тарифе?", a="До 5 номеров."))
    p2 = parse_package(sample_pkg_text(theme="Тарифы", q="Сколько номеров в расширенном тарифе?", a="До 15 номеров."))

    class DupLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls.append((stage, messages[-1]["content"]))
            dec = {
                "themes": ["Т1", "Т2", "Т3", "Т4", "Т5", "Тарифы"],
                "theme_map": {"Тарифы": "Тарифы"},
                "duplicates": [["P001", "P002"]],
                "contradictions": [],
            }
            return ChatResult(text=json.dumps(dec, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(reduce_mode="decisions", reduce_concurrency=1, max_output_tokens=6000, max_model_len=16384)
    merged = DecisionReducer(DupLLM(), s, "prompt").merge([p1, p2])
    assert len(merged.tables["qa"].rows) == 2  # разные тарифы — не дубли


def test_decision_reduce_separate_theme_normalization():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.reduce_decisions import DecisionReducer

    p1 = parse_package(sample_pkg_text(theme="Оплата", q="Как пополнить счёт?", a="В личном кабинете."))
    p2 = parse_package(sample_pkg_text(theme="Платежи", q="Как пополнить лицевой счёт?", a="Через личный кабинет."))

    class ThemeLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self.theme_calls = 0

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls.append((stage, messages[-1]["content"]))
            if "Исходные темы" in messages[-1]["content"]:
                self.theme_calls += 1
                out = {
                    "themes": ["Оплата и платежи", "Тарифы", "Доставка", "Поддержка", "Документы", "Оборудование"],
                    "theme_map": {"Оплата": "Оплата и платежи", "Платежи": "Оплата и платежи"},
                }
            else:
                out = {"duplicates": [], "contradictions": []}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(reduce_mode="decisions", reduce_concurrency=1, max_output_tokens=6000, max_model_len=16384)
    fake = ThemeLLM()
    merged = DecisionReducer(fake, s, "prompt").merge([p1, p2])
    assert fake.theme_calls >= 1
    assert {r[1] for r in merged.tables["qa"].rows} == {"Оплата и платежи"}


def test_recommendations_consolidation():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.parser import FILES, Package, Table
    from app.recommendations import consolidate_recommendations

    recs = [[f"R{i:02d}", "Тема А" if i % 2 else "Тема Б", f"Действие {i}", "Обоснование", str(i % 3 + 1)] for i in range(1, 31)]
    pkg = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), recs),
    })

    class RecLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.calls.append((stage, messages[-1]["content"]))
            out = {"recommendations": [
                {"тема": "Тема А", "действие": "Обновить прайс", "обоснование": "Расхождения в ценах", "приоритет": "1"},
                {"тема": "Тема Б", "действие": "Дополнить инструкцию", "обоснование": "Не хватает данных", "приоритет": "2"},
            ]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(recommendations_max=25, max_output_tokens=6000, max_model_len=16384)
    fake = RecLLM()
    new_pkg, info = consolidate_recommendations(fake, s, pkg, "prompt")
    assert len(pkg.tables["recommendations"].rows) == 30
    assert len(new_pkg.tables["recommendations"].rows) == 2
    assert new_pkg.tables["recommendations"].rows[0][1] == "Тема А"
    assert len(fake.calls) == 1 and "ЧЕРНОВЫЕ РЕКОМЕНДАЦИИ" in fake.calls[0][1]
    assert info and "30 → 2" in info


def test_recommendations_consolidation_skips_small_and_rejects_bad():
    from app.config import Settings
    from app.llm import ChatResult
    from app.parser import FILES, Package, Table
    from app.recommendations import RecommendationConsolidationError, consolidate_recommendations

    s = Settings(recommendations_max=25, max_output_tokens=6000, max_model_len=16384)
    small = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), [["R01", "Тема", "Действие", "Причина", "1"]]),
    })
    fake = FakeLLM()
    out, info = consolidate_recommendations(fake, s, small, "prompt")
    assert out is small and info is None and fake.calls == []

    big = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), [
            [f"R{i:02d}", "Тема", f"Действие {i}", "Причина", "1"] for i in range(1, 31)
        ]),
    })

    class BadLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            return ChatResult(text="не JSON", prompt_tokens=1, completion_tokens=1)

    with pytest.raises(RecommendationConsolidationError):
        consolidate_recommendations(BadLLM(), s, big, "prompt")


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
    assert "good" in res.docs[1].text or "Клиент" in res.docs[1].text
    # все отклонены
    with pytest.raises(UploadError):
        ingest_uploads([{"filename": "x.txt", "data": b"", "too_large": False}], tmp_path / "job2", s)


def test_themes_consolidation_and_fallback():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.parser import FILES, Package, Table
    from app.themes import consolidate_themes

    themes = [f"Тема номер {i}" for i in range(1, 16)]
    qa_rows = [[f"P{i:03d}", t, f"Вопрос {i}?", "Ответ.", "call.txt"] for i, t in enumerate(themes, 1)]
    pkg = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), qa_rows),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), []),
    }, warnings=[])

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

    s = Settings(max_model_len=16384, max_output_tokens=6000, decision_max_tokens=4000, reduce_concurrency=2)
    fake = ThemeLLM()
    new_pkg, info = consolidate_themes(fake, s, pkg)
    assert len(new_pkg.tables["qa"].rows) == 15
    assert {r[1] for r in new_pkg.tables["qa"].rows} == {f"Канон {i}" for i in range(1, 7)}
    assert info and "15 → 6" in info and "детерминированной" not in info

    new_pkg2, info2 = consolidate_themes(ThemeLLM(bad_map=True), s, pkg)
    got = {r[1] for r in new_pkg2.tables["qa"].rows}
    assert got <= {f"Канон {i}" for i in range(1, 7)} and got
    assert info2 and "детерминированной" in info2


def test_recommendations_hierarchical_consolidation():
    import json
    from app.config import Settings
    from app.llm import ChatResult
    from app.parser import FILES, Package, Table
    from app.recommendations import consolidate_recommendations

    recs = [
        [f"R{i:03d}", "Тема А" if i % 2 else "Тема Б", f"Действие номер {i} сделать полезное", "Длинное обоснование " * 4, str(i % 3 + 1)]
        for i in range(1, 251)
    ]
    pkg = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), recs),
    })

    class HierLLM(FakeLLM):
        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            system, user = messages[0]["content"], messages[-1]["content"]
            self.calls.append((stage, user))
            if "уникальных кандидатов" in system:
                first = user.split("ЧЕРНОВЫЕ РЕКОМЕНДАЦИИ (ID; тема; действие; обоснование; приоритет):\n")[1].splitlines()[0]
                action = "Свести " + first.split(";")[2]
                out = {"recommendations": [
                    {"тема": "Тема А", "действие": action, "обоснование": "причина", "приоритет": "1"},
                    {"тема": "Тема Б", "действие": action + " 2", "обоснование": "причина", "приоритет": "2"},
                ]}
            else:
                out = {"recommendations": [
                    {"тема": "Тема А", "действие": "Итоговое действие 1", "обоснование": "причина", "приоритет": "1"},
                    {"тема": "Тема Б", "действие": "Итоговое действие 2", "обоснование": "причина", "приоритет": "2"},
                ]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(recommendations_max=25, recommendations_group_size=40, reduce_concurrency=2,
                 max_model_len=8192, max_output_tokens=6000, decision_max_tokens=4000, repair_attempts=0)
    fake = HierLLM()
    new_pkg, info = consolidate_recommendations(fake, s, pkg, "итоговый промпт", group_prompt="сведи в не более {max_items} уникальных кандидатов")
    rows = new_pkg.tables["recommendations"].rows
    assert len(rows) == 2
    assert info and "250 → 2" in info and "иерархически" in info
    assert len(fake.calls) >= 2


def test_limit_batch_recommendations_keeps_priority():
    from app.parser import FILES, Package, Table
    from app.recommendations import limit_batch_recommendations

    recs = [
        ["R01", "Тема", "Действие 1", "причина", "3"],
        ["R02", "Тема", "Действие 2", "причина", "1"],
        ["R03", "Тема", "Действие 3", "причина", "2"],
        ["R04", "Тема", "Действие 4", "причина", "1"],
    ]
    pkg = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), recs),
    })
    out = limit_batch_recommendations(pkg, 2)
    rows = out.tables["recommendations"].rows
    assert [r[0] for r in rows] == ["R01", "R02"]
    assert {r[2] for r in rows} == {"Действие 2", "Действие 4"}


def test_recommendations_retry_on_truncated_output():
    import json
    from app.config import Settings
    from app.llm import ChatResult, OutputTruncatedError
    from app.parser import FILES, Package, Table
    from app.recommendations import consolidate_recommendations

    recs = [[f"R{i:02d}", "Тема А", f"Действие {i}", "Обоснование", "1"] for i in range(1, 31)]
    pkg = Package(tables={
        "summary": Table(list(FILES["summary"][1]), []),
        "qa": Table(list(FILES["qa"][1]), []),
        "contradictions": Table(list(FILES["contradictions"][1]), []),
        "recommendations": Table(list(FILES["recommendations"][1]), recs),
    })

    class TruncThenOk(FakeLLM):
        def __init__(self):
            super().__init__()
            self.limits = []

        def chat(self, messages, *, max_tokens=None, temperature=None, stage="map"):
            self.limits.append(max_tokens)
            if len(self.limits) == 1:
                raise OutputTruncatedError("ответ оборван")
            out = {"recommendations": [
                {"тема": "Тема А", "действие": "Итог", "обоснование": "причина", "приоритет": "1"},
            ]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=10, completion_tokens=20)

    s = Settings(recommendations_max=25, max_model_len=16384, max_output_tokens=16000,
                 decision_max_tokens=12000, repair_attempts=2)
    fake = TruncThenOk()
    new_pkg, info = consolidate_recommendations(fake, s, pkg, "prompt")
    assert len(new_pkg.tables["recommendations"].rows) == 1
    assert len(fake.limits) == 2 and fake.limits[1] > fake.limits[0]
    assert info and "30 → 1" in info

