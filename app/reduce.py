"""Склейка результатов батчей (reduce) с помощью LLM."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from .chatflow import generate_package
from .config import Settings
from .llm import ContextOverflowError, LLMClient, OutputTruncatedError
from .parser import Package, PackageParseError, concat_packages, package_to_text
from .prompts import build_reduce_message
from .validator import sanitize_package


class Reducer:
    """Иерархическая склейка пакетов батчей через reduce-промпт."""
    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        reduce_prompt: str,
        on_progress: Callable[[float], None] | None = None,
    ):
        """Сохраняет клиент LLM, настройки, промпт и callback прогресса."""
        self.llm = llm
        self.s = settings
        self.prompt = reduce_prompt
        self.on_progress = on_progress
        self.fallback_groups = 0
        self.fallback_warnings: list[str] = []
        self._lock = threading.Lock()

    def _merge_budget(self, pkgs: list[Package]) -> tuple[str, int, int, int]:
        """Считает бюджет вызова: сообщение пользователя, входные токены, лимит ответа и оценку размера итогового пакета."""
        texts = [package_to_text(p) for p in pkgs]
        user = build_reduce_message(texts)
        input_tokens = self.llm.count_tokens(self.prompt) + self.llm.count_tokens(user) + 32
        max_tokens = min(self.s.max_output_tokens, self.s.max_model_len - input_tokens - 256)
        needed = sum(self.llm.count_tokens(t) for t in texts)
        return user, input_tokens, max_tokens, needed

    def _call_merge(self, pkgs: list[Package]) -> Package:
        """Один reduce-вызов: просит модель свести группу пакетов в один пакет."""
        user, _input_tokens, max_tokens, _needed = self._merge_budget(pkgs)
        if max_tokens < 1024:
            raise ContextOverflowError("недостаточно места для ответа")
        pkg, _ = generate_package(
            self.llm, self.prompt, user, stage="reduce", settings=self.s, max_tokens=max_tokens
        )
        return pkg

    def _fallback(self, pkgs: list[Package], reason: str) -> Package:
        """Локальный запасной вариант: склеивает группу без LLM и запоминает предупреждение."""
        with self._lock:
            self.fallback_groups += 1
            self.fallback_warnings.append(reason)
        return concat_packages(pkgs)

    def _merge_group(self, pkgs: list[Package], depth: int = 0) -> Package:
        """Сводит группу пакетов одним вызовом; при переполнении контекста/лимита ответа или ошибке формата делит группу, а на пределе глубины склеивает её без LLM, не роняя всю склейку."""
        if len(pkgs) == 1:
            return pkgs[0]
        try:
            return self._call_merge(pkgs)
        except (ContextOverflowError, OutputTruncatedError, PackageParseError) as e:
            max_depth = max(2, self.s.max_split_depth)
            if depth >= max_depth:
                return self._fallback(pkgs, f"группа из {len(pkgs)} пакетов: {type(e).__name__}")
            mid = len(pkgs) // 2
            left = self._merge_group(pkgs[:mid], depth + 1)
            right = self._merge_group(pkgs[mid:], depth + 1)
            # не тратим вызов модели, если итоговый пакет заведомо не помещается в лимит ответа
            _user, _inp, max_tokens, needed = self._merge_budget([left, right])
            if max_tokens < 1024 or needed > int(max_tokens * 0.85):
                return self._fallback(
                    [left, right],
                    f"итоговая склейка {len(pkgs)} пакетов: оценка вывода {needed} > лимита {max_tokens}",
                )
            # свежеиспечённые результаты — пробуем свести вместе один раз, иначе локальный fallback
            try:
                return self._call_merge([left, right])
            except (ContextOverflowError, OutputTruncatedError, PackageParseError) as e2:
                return self._fallback(
                    [left, right], f"итоговая склейка {len(pkgs)} пакетов: {type(e2).__name__}"
                )

    def merge(self, packages: list[Package]) -> Package:
        """Склеивает все пакеты в один: группирует по бюджету токенов, отправляет независимые группы раунда параллельно (REDUCE_CONCURRENCY), повторяет раунды, пока не останется один пакет. Вызывает on_progress(0..1)."""
        if len(packages) == 1:
            return sanitize_package(packages[0]).package
        total_steps = max(1, len(packages) - 1)
        done = 0
        current = list(packages)
        safety = 0
        concurrency = max(1, int(self.s.reduce_concurrency))
        while len(current) > 1:
            safety += 1
            if safety > 50:
                raise RuntimeError("слишком много итераций склейки")
            # группируем пакеты в чанки по бюджету токенов
            chunks: list[list[Package]] = []
            cur: list[Package] = []
            cur_tokens = 0
            for p in current:
                t = self.llm.count_tokens(package_to_text(p)) + 24
                if cur and cur_tokens + t > self.s.merge_input_tokens:
                    chunks.append(cur)
                    cur, cur_tokens = [], 0
                cur.append(p)
                cur_tokens += t
            if cur:
                chunks.append(cur)
            if all(len(c) == 1 for c in chunks):
                # все пакеты слишком большие по одному — склеиваем попарно
                chunks = [current[i : i + 2] for i in range(0, len(current), 2)]

            new_current: list[Package | None] = [ch[0] if len(ch) == 1 else None for ch in chunks]
            merge_chunks = [(idx, ch) for idx, ch in enumerate(chunks) if len(ch) > 1]
            if not merge_chunks:
                raise RuntimeError("склейка не продвинулась")

            def merge_one(idx: int, ch: list[Package]) -> tuple[int, Package]:
                """Сводит один чанк раунда (выполняется в пуле потоков)."""
                merged = self._merge_group(ch, 0)
                return idx, sanitize_package(merged).package

            if concurrency > 1 and len(merge_chunks) > 1:
                with ThreadPoolExecutor(
                    max_workers=min(concurrency, len(merge_chunks)), thread_name_prefix="reduce"
                ) as pool:
                    futures = [pool.submit(merge_one, idx, ch) for idx, ch in merge_chunks]
                    for fut in as_completed(futures):
                        idx, pkg = fut.result()
                        new_current[idx] = pkg
                        done += 1
                        if self.on_progress:
                            self.on_progress(min(1.0, done / total_steps))
            else:
                for idx, ch in merge_chunks:
                    _, pkg = merge_one(idx, ch)
                    new_current[idx] = pkg
                    done += 1
                    if self.on_progress:
                        self.on_progress(min(1.0, done / total_steps))
            current = [p for p in new_current if p is not None]
            if len(current) >= len(chunks) and len(merge_chunks) == 0:
                raise RuntimeError("склейка не продвинулась")
        return sanitize_package(current[0]).package
