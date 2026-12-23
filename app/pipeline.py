"""Оркестрация обработки задания: загрузки → батчи → map → reduce → экспорт."""
from __future__ import annotations

import json
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from . import db, metrics
from .batcher import build_batches
from .chatflow import generate_package
from .config import settings
from .exporter import FinalizeStats, build_summary, dedupe_and_renumber, make_zip, write_results
from .llm import ContextOverflowError, LLMClient, LLMTransportError, OutputTruncatedError
from .parser import Package, PackageParseError, concat_packages
from .prompts import (
    build_corpus_message,
    load_recommendations_group_prompt,
    load_recommendations_prompt,
    load_reduce_decisions_prompt,
    load_reduce_prompt,
    load_system_prompt,
)
from .recommendations import consolidate_recommendations, limit_batch_recommendations
from .reduce import Reducer
from .reduce_decisions import DecisionReducer
from .themes import consolidate_themes
from .uploads import Document


class PipelineError(Exception):
    """Неисправимая ошибка обработки задания (задание помечается failed)."""
    pass


def job_dir(job_id: str) -> Path:
    """Каталог задания: uploads, batches, result, logs.txt."""
    return settings.data_dir / "jobs" / job_id


def _split_item_text(text: str, count_tokens) -> tuple[str, str]:
    """Делит текст батча на две примерно равные части (по блокам звонков или строкам)."""
    if "\n\n=== ЗВОНОК:" in text:
        blocks = text.split("\n\n")
        total = count_tokens(text)
        acc = 0
        k = 1
        for i, b in enumerate(blocks[:-1], start=1):
            acc += count_tokens(b)
            k = i
            if acc >= total / 2:
                break
        k = max(1, min(len(blocks) - 1, k))
        return "\n\n".join(blocks[:k]), "\n\n".join(blocks[k:])
    if "\n" in text:
        lines = text.split("\n")
        total_chars = len(text)
        acc = 0
        k = 1
        for i, ln in enumerate(lines[:-1], start=1):
            acc += len(ln) + 1
            k = i
            if acc >= total_chars / 2:
                break
        k = max(1, min(len(lines) - 1, k))
        left, right = "\n".join(lines[:k]), "\n".join(lines[k:])
        if left.strip() and right.strip():
            return left, right
    mid = len(text) // 2
    sp = text.rfind(" ", 0, mid)
    if sp < mid // 2:
        sp = mid
    return text[:sp], text[sp:]


def _update_progress(job_id: str, value: int, last: list[int]) -> None:
    """Монотонно обновляет прогресс задания в БД (0..100)."""
    v = max(last[0], min(100, int(value)))
    if v != last[0]:
        last[0] = v
        db.update_job(job_id, progress=v)


def _split_queue_item(item: dict, llm: LLMClient, settings) -> list[dict] | None:
    """Делит элемент очереди map пополам; возвращает двух потомков или None, если деление невозможно."""
    if item["depth"] >= settings.max_split_depth:
        return None
    left, right = _split_item_text(item["text"], llm.count_tokens)
    if not left.strip() or not right.strip():
        return None
    lt = llm.count_tokens(left)
    rt = llm.count_tokens(right)
    base = item["ckpt"]
    return [
        {"ckpt": base + "a", "part_i": item["part_i"], "text": left, "tokens": lt, "depth": item["depth"] + 1},
        {"ckpt": base + "b", "part_i": item["part_i"], "text": right, "tokens": rt, "depth": item["depth"] + 1},
    ]


def _process_map_item(llm: LLMClient, item: dict, system_prompt: str, n_initial: int, settings) -> dict:
    """Обрабатывает один батч map в потоке пула: без общих изменяемых структур, только вызов модели и разбор ответа."""
    user_msg = build_corpus_message(item["part_i"], n_initial, item["text"])
    input_tokens = llm.count_tokens(system_prompt) + llm.count_tokens(user_msg) + 32
    max_tokens = min(settings.max_output_tokens, settings.max_model_len - input_tokens - 256)
    try:
        if max_tokens < 1024:
            raise ContextOverflowError("недостаточно места в контексте для ответа")
        pkg, warns = generate_package(
            llm, system_prompt, user_msg, stage="map", settings=settings, max_tokens=max_tokens
        )
        pkg = limit_batch_recommendations(pkg, settings.map_rec_max)
        return {"kind": "ok", "item": item, "user_msg": user_msg, "pkg": pkg, "warnings": warns}
    except (ContextOverflowError, OutputTruncatedError) as e:
        children = _split_queue_item(item, llm, settings)
        if children:
            return {"kind": "split", "item": item, "reason": type(e).__name__, "children": children}
        return {"kind": "failed", "item": item, "note": f"{item['ckpt']}: {type(e).__name__}"}
    except PackageParseError as e:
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
            "note": f"{item['ckpt']}: ошибка формата ответа",
            "parse_errors": e.errors[:5],
        }
    except LLMTransportError as e:
        return {"kind": "transport", "item": item, "error": str(e)}


def _run(job_id: str) -> dict:
    """Основной сценарий: читает загруженные документы, строит батчи, выполняет map с чекпоинтами/повторами/делением, при необходимости reduce, финализирует и пишет результат + метрики."""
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
    try:
        system_prompt = load_system_prompt(settings)
        reduce_mode = (settings.reduce_mode or "full").strip().lower()
        if reduce_mode in ("decisions", "decision"):
            reduce_prompt = load_reduce_decisions_prompt(settings)
        else:
            reduce_prompt = load_reduce_prompt(settings)
        doc_tokens = [llm.count_tokens(d.text) for d in docs]
        total_tokens = sum(doc_tokens)
        batches = build_batches(docs, llm.count_tokens, settings.batch_doc_tokens)
        n_initial = len(batches)
        fragments_count = sum(
            1 for b in batches for (label, _base, _t) in b.fragments if "фрагмент" in label
        )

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
        log_path = jdir / "logs.txt"

        def log_line(text: str) -> None:
            """Дописывает строку в logs.txt задания."""
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")

        def record_progress(tokens: int) -> None:
            """Учитывает обработанные/попыточные токены и обновляет прогресс map (0..70%)."""
            nonlocal processed_tokens, attempted_tokens
            processed_tokens += tokens
            attempted_tokens = min(total_tokens, attempted_tokens + tokens)
            _update_progress(job_id, 70 * attempted_tokens / max(1, total_tokens), last_progress)

        def mark_failed(item: dict, note: str | None = None, parse_errors: list[str] | None = None) -> None:
            """Фиксирует неуспешный батч map: счётчики, заметку, метрику и прогресс."""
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
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="map") as pool:
            pending: dict[Future, tuple[int, dict]] = {}

            def submit_next() -> None:
                """Заполняет свободные слоты пула батчами из очереди (чекпоинты учитываются без вызова модели)."""
                nonlocal next_seq
                while queue and len(pending) < concurrency and not map_transport_failed:
                    item = queue.popleft()
                    parsed_path = batches_dir / item["ckpt"] / "parsed.json"
                    if parsed_path.exists():
                        try:
                            saved = json.loads(parsed_path.read_text(encoding="utf-8"))
                            pkg = Package.from_dict(saved["package"])
                            results.append((next_seq, pkg))
                            next_seq += 1
                            warnings_all.extend(saved.get("warnings", []))
                            # чекпоинт: токены уже обработаны ранее, модель не вызываем
                            record_progress(int(saved.get("tokens", item["tokens"])))
                            continue
                        except Exception:
                            pass  # битый чекпоинт — пересчитаем
                    seq = next_seq
                    next_seq += 1
                    fut = pool.submit(_process_map_item, llm, item, system_prompt, n_initial, settings)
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
                        results.append((seq, pkg))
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

        packages: list[Package] = [pkg for _seq, pkg in sorted(results, key=lambda x: x[0])]
        if not packages:
            raise PipelineError("ни один батч не удалось обработать")

        merge_fallback = False
        reduce_fallbacks = 0
        if len(packages) > 1:
            def on_prog(frac: float):
                """Переводит прогресс reduce (0..1) в проценты задания (70..95)."""
                _update_progress(job_id, 70 + int(25 * frac), last_progress)

            if reduce_mode in ("decisions", "decision"):
                reducer = DecisionReducer(
                    llm, settings, reduce_prompt, on_progress=on_prog, debug_dir=jdir / "reduce_decisions"
                )
            else:
                reducer = Reducer(llm, settings, reduce_prompt, on_progress=on_prog)
            try:
                merged = reducer.merge(packages)
                reduce_fallbacks = reducer.fallback_groups
                if reduce_fallbacks:
                    warnings_all.append(
                        f"часть склейки выполнена без LLM (групп: {reduce_fallbacks})"
                    )
                    with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
                        for w in reducer.fallback_warnings[:10]:
                            lf.write(f"reduce local fallback: {w}\n")
            except LLMTransportError as e:
                (jdir / "logs.txt").open("a", encoding="utf-8").write(f"reduce transport error: {e}\n")
                merge_fallback = True
                merged = concat_packages(packages)
                failed_notes.append("склейка выполнена без LLM (сервер модели недоступен)")
            except Exception as e:
                (jdir / "logs.txt").open("a", encoding="utf-8").write(f"reduce error: {e}\n{traceback.format_exc()}\n")
                merge_fallback = True
                merged = concat_packages(packages)
                failed_notes.append("склейка выполнена без LLM (ошибка склейки)")
        else:
            merged = packages[0]
            _update_progress(job_id, 92, last_progress)

        # финальное сведение тем по итоговым таблицам: 6–12 канонических тем даже после fallback'ов reduce
        try:
            merged, theme_info = consolidate_themes(llm, settings, merged)
            if theme_info:
                with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
                    lf.write(f"{theme_info}\n")
        except Exception as e:
            with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
                lf.write(f"themes consolidation skipped: {e}\n")

        # сведение рекомендаций: один компактный вызов или иерархически частями, если черновиков больше лимита
        rec_table = merged.tables.get("recommendations")
        recommendations_before = len(rec_table.rows) if rec_table else 0
        if recommendations_before > settings.recommendations_max:
            try:
                rec_prompt = load_recommendations_prompt(settings)
                rec_group_prompt = load_recommendations_group_prompt(settings)
                merged, rec_info = consolidate_recommendations(
                    llm, settings, merged, rec_prompt, group_prompt=rec_group_prompt
                )
                if rec_info:
                    with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
                        lf.write(f"{rec_info}\n")
            except Exception as e:
                with (jdir / "logs.txt").open("a", encoding="utf-8") as lf:
                    lf.write(f"recommendations consolidation skipped: {e}\n")

        # модельные ограничения из резюме
        model_limitations = ""
        ms = merged.tables.get("summary")
        if ms:
            for r in ms.rows:
                if r and r[0].strip().lower() == "основные ограничения":
                    model_limitations = " ".join(x for x in [r[1].strip(), (r[2].strip() if len(r) > 2 else "")] if x)
                    break

        merged, dedupe_warns = dedupe_and_renumber(merged)
        warnings_all.extend(dedupe_warns)

        all_sources = "\n".join(r[4] for r in merged.tables["qa"].rows)
        docs_without = [d.name for d in docs if d.name not in all_sources]
        coverage = 100.0 if total_tokens <= 0 else 100.0 * processed_tokens / total_tokens
        if coverage >= 99.95:
            coverage = 100.0
        partial = (
            coverage < 99.5
            or merge_fallback
            or reduce_fallbacks > 0
            or failed_batches > 0
            or bool(model_limitations and failed_batches)
        )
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
            merge_fallback=merge_fallback,
            reduce_fallbacks=reduce_fallbacks,
            model_limitations=model_limitations,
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
            "merge_fallback": merge_fallback,
            "reduce_fallbacks": reduce_fallbacks,
            "duration_s": round(duration, 1),
            "warnings": warnings_all[:50],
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

        # метрики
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


def run_job(job_id: str) -> None:
    """Точка входа воркера: выполняет задание и фиксирует ошибки в БД."""
    if (getattr(settings, "pipeline_mode", "legacy") or "legacy").strip().lower() in ("v2", "v3"):
        from .pipeline_v2 import run_job_v2

        return run_job_v2(job_id)
    t_start = time.time()
    try:
        _run(job_id)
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
