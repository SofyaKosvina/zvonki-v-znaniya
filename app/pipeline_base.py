"""Базовые helpers пайплайна: ошибки, каталог задания, прогресс, деление батчей."""
from __future__ import annotations

from pathlib import Path

from . import db
from .config import settings
from .llm import LLMClient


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
