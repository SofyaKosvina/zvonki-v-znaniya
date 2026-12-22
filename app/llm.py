"""Клиент к vLLM (OpenAI-совместимый API) с повторами и учётом токенов."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import httpx

from . import metrics
from .config import Settings


class LLMError(Exception):
    """Базовая ошибка клиента LLM."""
    pass


class LLMTransportError(LLMError):
    """Сеть/таймаут/5xx после всех повторов."""


class ContextOverflowError(LLMError):
    """Промпт не помещается в контекст — нужно делить батч."""


class OutputTruncatedError(LLMError):
    """Ответ оборван по лимиту токенов — нужно делить батч."""


@dataclass
class ChatResult:
    """Результат одного вызова чата: текст ответа, причина завершения и токены."""
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient:
    """Клиент OpenAI-совместимого API vLLM: чат, счёт токенов, повторы при сбоях."""
    def __init__(self, settings: Settings):
        """Создаёт HTTP-клиент с таймаутами из настроек."""
        self.s = settings
        self.base_url = settings.vllm_base_url.rstrip("/")
        # /tokenize в vLLM живёт в корне API, а не под /v1 (иначе 404 и грубая эвристика)
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.tokenize_url = root + "/tokenize"
        self.model = settings.vllm_model
        self._token_cache: dict[str, int] = {}
        self._http = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=settings.llm_timeout_s, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=max(8, settings.map_concurrency + 2), max_keepalive_connections=4),
        )

    # ---------- токены ----------
    def count_tokens(self, text: str) -> int:
        """Считает токены через /tokenize vLLM; при недоступности — эвристика по длине. Кэширует результаты."""
        if not text:
            return 0
        key = hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()
        if key in self._token_cache:
            return self._token_cache[key]
        count = None
        try:
            r = self._http.post(
                self.tokenize_url,
                json={"model": self.model, "prompt": text},
                headers=self._headers(),
                timeout=20.0,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    if isinstance(data.get("count"), int):
                        count = data["count"]
                    elif isinstance(data.get("tokens"), list):
                        count = len(data["tokens"])
        except Exception:
            count = None
        if count is None:
            # эвристика для русского текста: ~2.3 символа на токен + служебные
            count = max(1, int(len(text) / 2.3) + 4)
        if len(self._token_cache) < 5000:
            self._token_cache[key] = count
        return count

    # ---------- запросы ----------
    def _headers(self) -> dict[str, str]:
        """HTTP-заголовки для запросов к vLLM (Bearer-ключ)."""
        return {"Authorization": f"Bearer {self.s.vllm_api_key}", "Content-Type": "application/json"}

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None,
             temperature: float | None = None, stage: str = "map", json_mode: bool = False) -> ChatResult:
        """Отправляет messages в /chat/completions. Повторяет при сетевых ошибках/5xx/429 (до llm_max_retries), переводит переполнение контекста в ContextOverflowError, обрыв по длине — в OutputTruncatedError. Пишет метрики LLM."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens or self.s.max_output_tokens),
            "temperature": self.s.temperature if temperature is None else temperature,
            "top_p": 0.8,
            "stream": False,
        }
        if getattr(self.s, "seed", None) is not None:
            payload["seed"] = int(self.s.seed)
        has_json_mode = bool(json_mode and getattr(self.s, "json_mode", False))
        if has_json_mode:
            payload["response_format"] = {"type": "json_object"}
        attempts = max(1, self.s.llm_max_retries)
        last_err: Exception | None = None
        t0 = time.time()
        for attempt in range(attempts):
            try:
                r = self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=self._headers())
                if r.status_code == 400 and "response_format" in payload:
                    # разные версии vLLM/бэкенда могут не поддерживать response_format — повторяем без него
                    low = r.text.lower()
                    if any(k in low for k in ("response_format", "guided", "json")) and "context" not in low:
                        payload.pop("response_format", None)
                        r = self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=self._headers())
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = e
                metrics.LLM_REQUESTS.labels(stage=stage, status="timeout").inc()
                if attempt < attempts - 1:
                    metrics.BATCH_RETRIES.inc()
                    time.sleep(min(30, 5 * (2 ** attempt)))
                    continue
                metrics.LLM_REQUESTS.labels(stage=stage, status="error").inc()
                raise LLMTransportError(f"vLLM недоступен: {e}") from e

            if r.status_code in (429, 500, 502, 503, 504):
                last_err = LLMTransportError(f"HTTP {r.status_code}")
                metrics.LLM_REQUESTS.labels(stage=stage, status="retryable_error").inc()
                if attempt < attempts - 1:
                    metrics.BATCH_RETRIES.inc()
                    time.sleep(min(30, 5 * (2 ** attempt)))
                    continue
                metrics.LLM_REQUESTS.labels(stage=stage, status="error").inc()
                raise last_err

            if r.status_code == 400:
                body_l = r.text.lower()
                if any(k in body_l for k in ("context", "maximum", "too long", "longer than")):
                    metrics.LLM_REQUESTS.labels(stage=stage, status="invalid").inc()
                    raise ContextOverflowError(r.text[:500])
                metrics.LLM_REQUESTS.labels(stage=stage, status="error").inc()
                raise LLMTransportError(f"HTTP 400: {r.text[:500]}")

            if r.status_code != 200:
                metrics.LLM_REQUESTS.labels(stage=stage, status="error").inc()
                raise LLMTransportError(f"HTTP {r.status_code}: {r.text[:300]}")

            try:
                data = r.json()
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                finish = choice.get("finish_reason") or "stop"
                usage = data.get("usage") or {}
            except Exception as e:  # битый JSON от сервера
                last_err = LLMTransportError(f"некорректный ответ vLLM: {e}")
                metrics.LLM_REQUESTS.labels(stage=stage, status="retryable_error").inc()
                if attempt < attempts - 1:
                    metrics.BATCH_RETRIES.inc()
                    time.sleep(min(30, 5 * (2 ** attempt)))
                    continue
                metrics.LLM_REQUESTS.labels(stage=stage, status="error").inc()
                raise last_err

            dt = max(0.001, time.time() - t0)
            metrics.LLM_DURATION.labels(stage=stage).observe(dt)
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            if pt:
                metrics.LLM_TOKENS.labels(stage=stage, kind="prompt").inc(pt)
            if ct:
                metrics.LLM_TOKENS.labels(stage=stage, kind="completion").inc(ct)
            metrics.LLM_REQUESTS.labels(stage=stage, status="truncated" if finish == "length" else "ok").inc()
            if finish == "length":
                raise OutputTruncatedError("ответ оборван по лимиту токенов")
            return ChatResult(text=text, finish_reason=finish, prompt_tokens=pt, completion_tokens=ct)
        raise LLMTransportError(f"vLLM недоступен: {last_err}")

    def close(self) -> None:
        """Закрывает HTTP-клиент."""
        try:
            self._http.close()
        except Exception:
            pass
