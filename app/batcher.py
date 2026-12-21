"""Разбиение корпуса на батчи по звонкам/фрагментам."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .uploads import Document


@dataclass
class Batch:
    """Один батч для модели: текст блоков звонков, оценка токенов и состав фрагментов."""
    index: int
    text: str                       # блоки документов для вставки в сообщение
    tokens: int                     # оценка токенов текста батча (без промпта)
    fragments: list[tuple[str, str, int]] = field(default_factory=list)  # (label, base_name, tokens)


def _split_text_lines(text: str, max_chars: int) -> list[str]:
    """Режет текст на куски не длиннее max_chars по строкам/предложениям."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    def flush():
        """Сохраняет накопленные строки как очередной фрагмент и очищает буфер."""
        nonlocal cur, cur_len
        if cur:
            chunks.append("\n".join(cur).strip())
            cur = []
            cur_len = 0

    for line in text.split("\n"):
        line_len = len(line) + 1
        if cur and cur_len + line_len > max_chars:
            flush()
        if line_len > max_chars:
            # длинная строка без переносов — режем по словам
            words = line.split(" ")
            buf = ""
            for w in words:
                cand = (buf + " " + w).strip()
                if len(cand) > max_chars and buf:
                    if cur:
                        flush()
                    chunks.append(buf)
                    buf = w
                else:
                    buf = cand
            if buf:
                cur = [buf]
                cur_len = len(buf)
        else:
            cur.append(line)
            cur_len += line_len
    flush()
    return [c for c in chunks if c.strip()]


def split_document(doc: Document, count_tokens: Callable[[str], int], budget: int) -> list[tuple[str, str, int]]:
    """Возвращает список фрагментов (label, text, tokens)."""
    full_tokens = count_tokens(doc.text) + 12  # заголовок блока
    if full_tokens <= budget:
        return [(doc.name, doc.text, full_tokens)]
    chars_per_token = max(0.8, len(doc.text) / max(1, count_tokens(doc.text)))
    max_chars = max(1000, int(budget * chars_per_token * 0.85))
    parts = _split_text_lines(doc.text, max_chars)
    # страховка: если кусок всё ещё превышает бюджет по токенам — режем ещё раз мельче
    final_parts: list[str] = []
    for p in parts:
        if count_tokens(p) + 12 > budget and len(p) > 500:
            final_parts.extend(_split_text_lines(p, max(500, len(p) // 2)))
        else:
            final_parts.append(p)
    n = len(final_parts)
    out = []
    for i, p in enumerate(final_parts, start=1):
        label = doc.name if n == 1 else f"{doc.name} (фрагмент {i} из {n})"
        out.append((label, p, count_tokens(p) + 12))
    return out


def build_batches(docs: list[Document], count_tokens: Callable[[str], int], budget: int) -> list[Batch]:
    """Жадно упаковывает фрагменты документов в батчи в пределах бюджета токенов."""
    fragments: list[tuple[str, str, int, str]] = []  # (label, base_name, tokens, text)
    for doc in docs:
        for label, text, toks in split_document(doc, count_tokens, budget):
            fragments.append((label, doc.name, toks, text))

    batches: list[Batch] = []
    cur_texts: list[str] = []
    cur_frags: list[tuple[str, str, int]] = []
    cur_tokens = 0

    def flush():
        """Фиксирует накопленный батч и начинает новый."""
        nonlocal cur_texts, cur_frags, cur_tokens
        if not cur_frags:
            return
        batches.append(Batch(index=len(batches) + 1, text="\n\n".join(cur_texts), tokens=cur_tokens, fragments=list(cur_frags)))
        cur_texts, cur_frags, cur_tokens = [], [], 0

    for label, base, toks, text in fragments:
        if cur_frags and cur_tokens + toks > budget:
            flush()
        block = f"=== ЗВОНОК: {label} ===\n{text}\n=== КОНЕЦ ЗВОНКА ==="
        cur_texts.append(block)
        cur_frags.append((label, base, toks))
        cur_tokens += toks
        if cur_tokens >= budget:
            flush()
    flush()
    return batches
