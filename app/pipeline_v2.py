"""V2 оркестрация: map извлекает только JSON-пары; темы, противоречия и рекомендации — в глобальном слое."""
from __future__ import annotations

import json
import re
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from . import db, metrics
from .batcher import build_batches
from .config import settings
from .embeddings import norm_text
from .exporter import FinalizeStats, build_summary, dedupe_and_renumber, make_zip, write_results
from .llm import ContextOverflowError, LLMClient, LLMTransportError, OutputTruncatedError
from .parser import FILES, Package, Table
from .pipeline import PipelineError, _split_queue_item, _update_progress, job_dir
from .prompts import (
    build_v2_corpus_message,
    load_v2_contradictions_prompt,
    load_v2_extract_prompt,
    load_v2_recommendations_prompt,
)
from .themes import consolidate_themes
from .uploads import Document
from .v2_contradictions import find_contradictions_v2
from .v2_extract import V2ParseError, extract_pairs_v2
from .v2_global import dedupe_pairs, filter_pairs, validate_citations
from .v2_recommendations import generate_recommendations_v2
from .validator import sanitize_package


def _process_map_item_v2(llm: LLMClient, item: dict, system_prompt: str, n_initial: int, settings) -> dict:
    """Обрабатывает один батч map V2 в потоке: вызов модели в JSON-режиме и разбор пар."""
    user_msg = build_v2_corpus_message(item["part_i"], n_initial, item["text"])
    input_tokens = llm.count_tokens(system_prompt) + llm.count_tokens(user_msg) + 32
    max_tokens = min(settings.max_output_tokens, settings.max_model_len - input_tokens - 256)
    try:
        if max_tokens < 1024:
            raise ContextOverflowError("недостаточно места в контексте для ответа")
        pkg, warns = extract_pairs_v2(llm, system_prompt, user_msg, settings, max_tokens)
        return {"kind": "ok", "item": item, "user_msg": user_msg, "pkg": pkg, "warnings": warns}
    except (ContextOverflowError, OutputTruncatedError) as e:
        children = _split_queue_item(item, llm, settings)
        if children:
            return {"kind": "split", "item": item, "reason": type(e).__name__, "children": children}
        return {"kind": "failed", "item": item, "note": f"{item['ckpt']}: {type(e).__name__}"}
    except V2ParseError as e:
        children = _split_queue_item(item, llm, settings)
        if children:
            return {
                "kind": "split",
                "item": item,
                "reason": "parse_error",
                "children": children,
                "parse_errors": e.errors[:5],
            }
        return {
            "kind": "failed",
            "item": item,
            "note": f"{item['ckpt']}: ошибка JSON-схемы",
            "parse_errors": e.errors[:5],
        }
    except LLMTransportError as e:
        return {"kind": "transport", "item": item, "error": str(e)}


def _empty_table(key: str) -> Table:
    """Пустая таблица с колонками из FILES."""
    return Table(list(FILES[key][1]), [])


def _concat_qa(packages: list[Package]) -> Package:
    """Собирает все QA-строки пакетов батчей в один пакет без LLM."""
    rows: list[list[str]] = []
    for pkg in packages:
        t = pkg.tables.get("qa")
        if t:
            rows.extend([list(r) for r in t.rows])
    return Package(
        tables={
            "summary": _empty_table("summary"),
            "qa": Table(list(FILES["qa"][1]), rows),
            "contradictions": _empty_table("contradictions"),
            "recommendations": _empty_table("recommendations"),
        },
        warnings=[],
    )


def _run_v2(job_id: str) -> dict:
    """Основной сценарий V2: map JSON-пар → дедуп/цитаты → темы → противоречия-судья → рекомендации → экспорт."""
    t_start = time.time()
    jdir = job_dir(job_id)
    job = db.get_job(job_id)
    if not job:
        raise PipelineError("задание не найдено")
    meta = job.get("uploads_meta") or {}
    docs: list[Document] = []
    for d in meta.get("docs", []):
        p = jdir / d["stored"]
        docs.append(Document(name=d["name"], text=p.read_text(encoding="utf-8"), stored=d["stored"]))
    if not docs:
        raise PipelineError("нет документов для обработки")

    db.update_job(job_id, status="running", started_at=time.time(), progress=1, error=None)
    last_progress = [1]
    llm = LLMClient(settings)

    def log_line(text: str) -> None:
        """Дописывает строку в logs.txt задания."""
        with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
            lf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")

    try:
        system_prompt = load_v2_extract_prompt(settings)
        doc_tokens = [llm.count_tokens(d.text) for d in docs]
        total_tokens = sum(doc_tokens)
        batches = build_batches(docs, llm.count_tokens, settings.batch_doc_tokens)
        n_initial = len(batches)
        fragments_count = sum(
            1 for b in batches for (label, _base, _t) in b.fragments if "фрагмент" in label
        )
        batch_docs: dict[int, list[str]] = {
            b.index: sorted({base for _label, base, _t in b.fragments}) for b in batches
        }

        results: list[tuple[int, Package]] = []
        warnings_all: list[str] = []
        processed_tokens = 0
        attempted_tokens = 0
        failed_batches = 0
        failed_notes: list[str] = []
        map_transport_failed = False

        queue: deque[dict] = deque(
            {
                "ckpt": f"batch_{b.index:03d}",
                "part_i": b.index,
                "text": b.text,
                "tokens": b.tokens,
                "depth": 0,
            }
            for b in batches
        )
        batches_dir = jdir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)

        def record_progress(tokens: int) -> None:
            """Учитывает обработанные/попыточные токены и обновляет прогресс map (0..70%)."""
            nonlocal processed_tokens, attempted_tokens
            processed_tokens += tokens
            attempted_tokens = min(total_tokens, attempted_tokens + tokens)
            _update_progress(job_id, 70 * attempted_tokens / max(1, total_tokens), last_progress)

        def mark_failed(item: dict, note: str | None = None, parse_errors: list[str] | None = None) -> None:
            """Фиксирует неуспешный батч map."""
            nonlocal failed_batches, attempted_tokens
            failed_batches += 1
            if note:
                failed_notes.append(note)
            metrics.BATCHES_TOTAL.labels(stage="map", status="failed").inc()
            if parse_errors:
                log_line(f"{item['ckpt']} parse error: {parse_errors}")
            attempted_tokens = min(total_tokens, attempted_tokens + item["tokens"])
            _update_progress(job_id, 70 * attempted_tokens / max(1, total_tokens), last_progress)

        concurrency = max(1, int(settings.map_concurrency))
        next_seq = 0
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="map-v2") as pool:
            pending: dict[Future, tuple[int, dict]] = {}

            def submit_next() -> None:
                """Заполняет свободные слоты пула батчами из очереди (чекпоинты читаются без модели)."""
                nonlocal next_seq
                while queue and len(pending) < concurrency and not map_transport_failed:
                    item = queue.popleft()
                    parsed_path = batches_dir / item["ckpt"] / "parsed.json"
                    if parsed_path.exists():
                        try:
                            saved = json.loads(parsed_path.read_text(encoding="utf-8"))
                            pkg = Package.from_dict(saved["package"])
                            results.append((next_seq, pkg, item["part_i"]))
                            next_seq += 1
                            warnings_all.extend(saved.get("warnings", []))
                            record_progress(int(saved.get("tokens", item["tokens"])))
                            continue
                        except Exception:
                            pass  # битый чекпоинт — пересчитаем
                    seq = next_seq
                    next_seq += 1
                    fut = pool.submit(_process_map_item_v2, llm, item, system_prompt, n_initial, settings)
                    pending[fut] = (seq, item)

            while pending or queue:
                if time.time() - t_start > settings.max_job_seconds:
                    raise PipelineError("превышено максимальное время обработки задания")
                submit_next()
                if not pending:
                    break
                done, _ = wait(list(pending.keys()), timeout=1.0, return_when=FIRST_COMPLETED)
                for fut in done:
                    seq, item = pending.pop(fut)
                    out = fut.result()
                    kind = out["kind"]
                    if kind == "ok":
                        pkg, warns, user_msg = out["pkg"], out["warnings"], out["user_msg"]
                        ckpt_dir = batches_dir / item["ckpt"]
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        (ckpt_dir / "raw.txt").write_text(user_msg, encoding="utf-8")
                        (ckpt_dir / "parsed.json").write_text(
                            json.dumps(
                                {"package": pkg.to_dict(), "tokens": item["tokens"], "warnings": warns},
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                        results.append((seq, pkg, item["part_i"]))
                        warnings_all.extend(warns)
                        metrics.BATCHES_TOTAL.labels(stage="map", status="ok").inc()
                        record_progress(item["tokens"])
                    elif kind == "split":
                        if map_transport_failed:
                            mark_failed(item, f"{item['ckpt']}: {out['reason']}")
                        else:
                            metrics.BATCHES_TOTAL.labels(stage="map", status="split").inc()
                            log_line(f"{item['ckpt']} split ({out['reason']})")
                            if out.get("parse_errors"):
                                log_line(f"{item['ckpt']} parse error: {out['parse_errors']}")
                            for child in reversed(out["children"]):
                                queue.appendleft(child)
                    elif kind == "failed":
                        if out.get("parse_errors"):
                            metrics.PARSE_ERRORS.labels(kind="v2_schema").inc()
                        mark_failed(item, out.get("note"), out.get("parse_errors"))
                    elif kind == "transport":
                        failed_notes.append("сервер модели недоступен")
                        metrics.BATCHES_TOTAL.labels(stage="map", status="failed").inc()
                        log_line(f"transport error: {out['error']}")
                        failed_batches += 1 + len(queue)
                        queue.clear()
                        map_transport_failed = True
                        attempted_tokens = total_tokens
                        _update_progress(job_id, 70, last_progress)

        sorted_results = sorted(results, key=lambda x: x[0])
        packages = [pkg for _seq, pkg, _part in sorted_results]

        # Общий fallback: если в смешанном батче часть документов не дала ни одной пары — пробуем каждый такой документ отдельно
        doc_names = sorted([d.name for d in docs], key=len, reverse=True)

        def _doc_of_source(src: str) -> str:
            s = str(src or "")
            for nm in doc_names:
                if nm in s:
                    return nm
            return ""

        docs_with_pairs: set[str] = set()
        for pkg in packages:
            for r in (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows:
                if len(r) > 4:
                    dn = _doc_of_source(r[4])
                    if dn:
                        docs_with_pairs.add(dn)
        retry_docs: list[str] = []
        seen_retry: set[str] = set()
        tokens_by_name = {d.name: tok for d, tok in zip(docs, doc_tokens)}
        for _seq, _pkg, part_i in sorted_results:
            names_in_batch = batch_docs.get(part_i, [])
            if len(names_in_batch) <= 1:
                continue
            for nm in names_in_batch:
                if nm in docs_with_pairs or nm in seen_retry:
                    continue
                if tokens_by_name.get(nm, 10**9) <= settings.batch_doc_tokens:
                    seen_retry.add(nm)
                    retry_docs.append(nm)
        retry_stats = {"candidates": retry_docs, "recovered_docs": 0, "added_pairs": 0}
        if retry_docs:
            log_line(f"v3 retry отдельных документов из смешанных батчей: {retry_docs}")
            docs_by_name = {d.name: d for d in docs}
            retry_items = []
            for k, nm in enumerate(retry_docs):
                d = docs_by_name[nm]
                block = f"=== ЗВОНОК: {d.name} ===\n{d.text}\n=== КОНЕЦ ЗВОНКА ==="
                retry_items.append({"ckpt": f"retry_{k:02d}", "part_i": n_initial + k + 1,
                                    "text": block, "tokens": tokens_by_name.get(nm, 0), "depth": 0})
            max_retry_conc = max(1, min(settings.map_concurrency, len(retry_items)))
            with ThreadPoolExecutor(max_workers=max_retry_conc, thread_name_prefix="map-v3-retry") as rpool:
                rfuts = {rpool.submit(_process_map_item_v2, llm, it, system_prompt, n_initial, settings): it
                         for it in retry_items}
                for rfut in rfuts:
                    it = rfuts[rfut]
                    try:
                        out = rfut.result()
                    except Exception as exc:
                        log_line(f"retry {it['ckpt']} error: {exc}")
                        continue
                    if out.get("kind") == "ok":
                        pkg = out["pkg"]
                        qa_rows = (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows
                        metrics.BATCHES_TOTAL.labels(stage="map", status="retry").inc()
                        if qa_rows:
                            retry_stats["recovered_docs"] += 1
                            retry_stats["added_pairs"] += len(qa_rows)
                            packages.append(pkg)
                            warnings_all.extend(out.get("warnings", []))
                    else:
                        log_line(f"retry {it['ckpt']} failed: {out.get('kind')}")

        # Дополнительный проход по каждому батчу: просим найти пары, пропущенные в первом чтении
        supplement_stats = {"batches": 0, "added_pairs": 0, "failed": 0}
        if settings.v2_supplement_pass and sorted_results:
            batches_by_part = {b.index: b for b in batches}
            part_ids: list[int] = []
            for _seq, _pkg, part_i in sorted_results:
                if part_i not in part_ids and part_i in batches_by_part:
                    part_ids.append(part_i)

            def supplement_one(part_i: int):
                batch = batches_by_part[part_i]
                existing = []
                for _seq, pkg, pi in sorted_results:
                    if pi != part_i:
                        continue
                    for r in (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows:
                        if len(r) > 2:
                            existing.append(str(r[2])[:180])
                base_user = build_v2_corpus_message(part_i, n_initial, batch.text)
                if existing:
                    q_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(existing[:40], start=1))
                    user = (
                        base_user
                        + "\n\nУЖЕ ИЗВЛЕЧЁННЫЕ ПАРЫ (НЕ ПОВТОРЯЙ И НЕ ПЕРЕФОРМУЛИРУЙ; вопрос):\n"
                        + q_lines
                        + "\n\nНайди в тексте ПРОПУЩЕННЫЕ содержательные пары «вопрос клиента — ответ оператора» "
                        "(сроки, стоимость, функции, интеграции, условия, документы, короткие подтверждения). "
                        "Верни ТОЛЬКО новые пары в JSON {\"pairs\": [...]} по той же схеме; если пропущенных нет — {\"pairs\": []}."
                    )
                else:
                    user = base_user
                input_tokens = llm.count_tokens(system_prompt) + llm.count_tokens(user) + 32
                max_tokens = min(settings.max_output_tokens, settings.max_model_len - input_tokens - 256)
                if max_tokens < 1024:
                    return None
                pkg, _warns = extract_pairs_v2(llm, system_prompt, user, settings, max_tokens)
                return pkg

            max_sup_conc = max(1, min(settings.map_concurrency, len(part_ids)))
            with ThreadPoolExecutor(max_workers=max_sup_conc, thread_name_prefix="map-v3-supplement") as spool:
                sfuts = {spool.submit(supplement_one, pi): pi for pi in part_ids}
                for sfut in sfuts:
                    pi = sfuts[sfut]
                    try:
                        pkg = sfut.result()
                    except Exception as exc:
                        supplement_stats["failed"] += 1
                        log_line(f"supplement batch {pi} error: {exc}")
                        continue
                    supplement_stats["batches"] += 1
                    if pkg is not None:
                        qa_rows = [list(r) for r in (pkg.tables.get("qa") or Table(list(FILES["qa"][1]), [])).rows]

                        def _conf(row):
                            m = re.search(r"уверенность=([0-9.]+)", str(row[7] if len(row) > 7 else ""))
                            return float(m.group(1)) if m else 0.8

                        if qa_rows:
                            limit = max(1, int(settings.v2_supplement_max_pairs))
                            qa_rows.sort(key=lambda r: (-_conf(r), -len(str(r[3] if len(r) > 3 else ""))))
                            qa_rows = qa_rows[:limit]
                            tables = dict(pkg.tables)
                            tables["qa"] = Table(list(FILES["qa"][1]), qa_rows)
                            pkg = Package(tables=tables, warnings=list(pkg.warnings))
                            supplement_stats["added_pairs"] += len(qa_rows)
                            packages.append(pkg)
                            metrics.BATCHES_TOTAL.labels(stage="map_supplement", status="ok").inc()
            log_line(
                f"v3 supplement: батчей {supplement_stats['batches']}, добавлено пар {supplement_stats['added_pairs']}, "
                f"ошибок {supplement_stats['failed']}"
            )

        if not packages:
            raise PipelineError("ни один батч не удалось обработать")

        merged = _concat_qa(packages)
        raw_pairs = len(merged.tables["qa"].rows)
        global_errors = 0

        # 0) фильтр заведомо не-пар (встречные вопросы оператора, повествование вместо вопроса)
        merged, filter_warns, filter_stats = filter_pairs(merged)
        warnings_all.extend(filter_warns)
        log_line(
            f"v3 пары: извлечено {raw_pairs}, отфильтровано не-пар {filter_stats['dropped']} "
            f"(примеры: {filter_stats['examples'][:3]})"
        )

        # 1) детерминированная дедупликация пар (без LLM)
        merged, dedupe_warns, dedupe_stats = dedupe_pairs(merged, settings)
        warnings_all.extend(dedupe_warns)
        log_line(
            f"v3 пары: после фильтра {filter_stats['after']}, после дедупликации {len(merged.tables['qa'].rows)} "
            f"(точных дублей: {dedupe_stats['exact_removed']}, близких: {dedupe_stats['near_removed']})"
        )
        _update_progress(job_id, 73, last_progress)

        # 2) проверка цитат по исходным расшифровкам (с выравниванием слегка искажённых цитат)
        merged, cite_warns, cite_stats = validate_citations(
            merged, docs, drop_unverified=settings.v2_drop_unverified_quotes, settings=settings
        )
        warnings_all.extend(cite_warns)
        log_line(
            f"v3 цитаты: проверено пар {len(merged.tables['qa'].rows) + cite_stats['dropped']}, "
            f"выровнено (вопрос/ответ): {cite_stats.get('aligned_question_quotes', 0)}/{cite_stats.get('aligned_answer_quotes', 0)}, "
            f"подтверждено по смыслу: {cite_stats.get('grounded_question_quotes', 0)}/{cite_stats.get('grounded_answer_quotes', 0)}, "
            f"не найдена цитата вопроса: {cite_stats['bad_question_quotes']}, ответа: {cite_stats['bad_answer_quotes']}, "
            f"удалено строк: {cite_stats['dropped']}"
        )
        _update_progress(job_id, 76, last_progress)

        # 3) финальное сведение тем (постфактум, после прочтения всего корпуса)
        try:
            merged, theme_info = consolidate_themes(llm, settings, merged)
            if theme_info:
                log_line(theme_info)
        except Exception as e:
            global_errors += 1
            warnings_all.append(f"сведение тем пропущено: {e}")
            failed_notes.append("сведение тем пропущено")
            log_line(f"themes consolidation skipped: {e}")
        _update_progress(job_id, 80, last_progress)

        # 4) глобальный поиск противоречий: кандидаты эмбеддингами + строгий LLM-судья
        try:
            con_prompt = load_v2_contradictions_prompt(settings)
            merged, con_info, con_stats = find_contradictions_v2(llm, settings, merged, con_prompt)
            if con_info:
                log_line(con_info)
            if con_stats.get("failed_batches"):
                global_errors += int(con_stats["failed_batches"])
                warnings_all.append(
                    f"часть кандидатов в противоречия не проверена судьёй (батчей: {con_stats['failed_batches']})"
                )
                failed_notes.append("проверка части противоречий судьёй не выполнена")
        except Exception as e:
            global_errors += 1
            warnings_all.append(f"поиск противоречий пропущен: {e}")
            failed_notes.append("поиск противоречий пропущен")
            log_line(f"contradictions skipped: {e}")
        _update_progress(job_id, 90, last_progress)

        # 5) финальная генерация рекомендаций (один компактный вызов)
        try:
            rec_prompt = load_v2_recommendations_prompt(settings)
            merged, rec_info, rec_stats = generate_recommendations_v2(llm, settings, merged, rec_prompt)
            if rec_info:
                log_line(rec_info)
        except Exception as e:
            global_errors += 1
            warnings_all.append(f"генерация рекомендаций пропущена: {e}")
            failed_notes.append("генерация рекомендаций пропущена")
            log_line(f"recommendations generation skipped: {e}")
            tables = dict(merged.tables)
            tables["recommendations"] = _empty_table("recommendations")
            merged = Package(tables=tables, warnings=list(merged.warnings))
        _update_progress(job_id, 94, last_progress)

        # 6) финализация
        merged, dedupe_warns2 = dedupe_and_renumber(merged)
        warnings_all.extend(dedupe_warns2)
        vr = sanitize_package(merged)
        merged = vr.package
        warnings_all.extend([w for w in vr.warnings if w not in warnings_all])

        all_sources = "\n".join(r[4] for r in merged.tables["qa"].rows)
        docs_without = [d.name for d in docs if d.name not in all_sources]
        coverage = 100.0 if total_tokens <= 0 else 100.0 * processed_tokens / total_tokens
        if coverage >= 99.95:
            coverage = 100.0
        partial = coverage < 99.5 or failed_batches > 0 or global_errors > 0
        stats = FinalizeStats(
            files_uploaded=int(meta.get("stats", {}).get("files_uploaded", len(docs))),
            docs_total=len(docs),
            duplicates=int(meta.get("stats", {}).get("duplicates", 0)),
            fragments=fragments_count,
            coverage_pct=coverage,
            partial=partial,
            batches_total=n_initial,
            batches_failed=failed_batches,
            docs_without_pairs=docs_without,
            validation_warnings=warnings_all,
            merge_fallback=False,
            reduce_fallbacks=0,
            model_limitations="",
            failed_batch_notes=failed_notes,
        )
        summary_table = build_summary(stats, merged)
        final_pkg = Package(
            tables={
                "summary": summary_table,
                "qa": merged.tables["qa"],
                "contradictions": merged.tables["contradictions"],
                "recommendations": merged.tables["recommendations"],
            },
            warnings=warnings_all,
        )
        _update_progress(job_id, 97, last_progress)
        paths = write_results(final_pkg, jdir / "result")
        make_zip(paths, jdir / "result" / "result.zip")
        duration = time.time() - t_start

        themes = {r[1] for r in final_pkg.tables["qa"].rows if r[1]}
        contrad = final_pkg.tables["contradictions"].rows
        by_type: dict[str, int] = {}
        for r in contrad:
            by_type[r[8]] = by_type.get(r[8], 0) + 1
        job_stats = {
            "pipeline": settings.pipeline_mode,
            "files_uploaded": stats.files_uploaded,
            "docs": stats.docs_total,
            "duplicates": stats.duplicates,
            "fragments": stats.fragments,
            "pairs": len(final_pkg.tables["qa"].rows),
            "contradictions": len(contrad),
            "recommendations": len(final_pkg.tables["recommendations"].rows),
            "themes": len(themes),
            "batches_total": n_initial,
            "batches_failed": failed_batches,
            "coverage_pct": round(coverage, 1),
            "partial": partial,
            "merge_fallback": False,
            "reduce_fallbacks": 0,
            "duration_s": round(duration, 1),
            "warnings": warnings_all[:50],
            "v2": {
                "raw_pairs": raw_pairs,
                "retry": retry_stats,
                "supplement": supplement_stats,
                "filter": filter_stats,
                "dedupe": dedupe_stats,
                "citations": cite_stats,
                "contradictions": con_stats if "con_stats" in locals() else {},
                "recommendations": rec_stats if "rec_stats" in locals() else {},
            },
        }
        db.update_job(
            job_id,
            status="done",
            progress=100,
            coverage=round(coverage, 1),
            partial=partial,
            finished_at=time.time(),
            stats=job_stats,
        )
        metrics.JOBS_FINISHED.labels(status="partial" if partial else "done").inc()
        metrics.JOB_DURATION.labels(stage="total").observe(duration)
        metrics.JOB_COVERAGE.observe(max(0.0, min(1.0, coverage / 100.0)))
        metrics.JOB_COVERAGE_GAUGE.set(max(0.0, min(1.0, coverage / 100.0)))
        metrics.CALLS_TOTAL.inc(stats.docs_total)
        metrics.CALLS_WITHOUT_PAIRS.inc(len(docs_without))
        metrics.TOPICS_COUNT.observe(len(themes))
        metrics.RESULT_ROWS.labels(kind="pairs").observe(len(final_pkg.tables["qa"].rows))
        metrics.RESULT_ROWS.labels(kind="contradictions").observe(len(contrad))
        metrics.RESULT_ROWS.labels(kind="recommendations").observe(len(final_pkg.tables["recommendations"].rows))
        for t, n in by_type.items():
            metrics.CONTRADICTIONS_TOTAL.labels(type=t).inc(n)
        metrics.GPU_COST_ESTIMATE.inc(duration / 3600.0 * settings.price_per_hour_rub)
        return job_stats
    finally:
        llm.close()


def run_job_v2(job_id: str) -> None:
    """Точка входа воркера V2: выполняет задание и фиксирует ошибки в БД."""
    t_start = time.time()
    try:
        _run_v2(job_id)
    except Exception as e:
        tb = traceback.format_exc()
        try:
            (job_dir(job_id) / "logs.txt").open("a", encoding="utf-8").write(f"FATAL: {e}\n{tb}\n")
        except Exception:
            pass
        metrics.JOBS_FINISHED.labels(status="failed").inc()
        metrics.JOB_DURATION.labels(stage="total").observe(time.time() - t_start)
        try:
            db.update_job(job_id, status="failed", error=str(e)[:1000], finished_at=time.time())
        except Exception:
            pass
