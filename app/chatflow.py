"""Общий цикл «вызов LLM → разбор → ремонтные попытки»."""
from __future__ import annotations

from . import metrics
from .config import Settings
from .llm import LLMClient
from .parser import Package, PackageParseError, parse_package
from .prompts import repair_instruction
from .validator import sanitize_package


def _parse_error_kind(msg: str) -> str:
    """Классифицирует ошибку парсинга для метрики kb_parse_errors_total."""
    m = msg.lower()
    if "маркер" in m:
        return "missing_marker"
    if "заголовок" in m:
        return "bad_header"
    if "отсутствует" in m:
        return "missing_file"
    if "несколько раз" in m:
        return "duplicate_file"
    if "csv" in m:
        return "broken_csv"
    return "format"


def generate_package(
    llm: LLMClient,
    system_prompt: str,
    user_content: str,
    *,
    stage: str,
    settings: Settings,
    max_tokens: int | None = None,
) -> tuple[Package, list[str]]:
    """Вызывает модель, разбирает пакет, при ошибках формата делает ремонтные вызовы.

    Исключения ContextOverflowError / OutputTruncatedError / LLMTransportError
    пробрасываются вызывающему коду для деления батча или обработки сбоя.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    last_err: PackageParseError | None = None
    for attempt in range(settings.repair_attempts + 1):
        res = llm.chat(messages, max_tokens=max_tokens, stage=stage)
        try:
            pkg = parse_package(res.text)
            vr = sanitize_package(pkg)
            return vr.package, vr.warnings
        except PackageParseError as e:
            last_err = e
            for err in e.errors[:5]:
                metrics.PARSE_ERRORS.labels(kind=_parse_error_kind(err)).inc()
            if attempt < settings.repair_attempts:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content + "\n\n" + repair_instruction(e.errors)},
                ]
                continue
            raise
    raise last_err or PackageParseError(["не удалось разобрать ответ"])
