"""Склейка результатов батчей (reduce) с помощью LLM."""
from __future__ import annotations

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

    def _call_merge(self, pkgs: list[Package]) -> Package:
        """Один reduce-вызов: просит модель свести группу пакетов в один пакет."""
        texts = [package_to_text(p) for p in pkgs]
        user = build_reduce_message(texts)
        input_tokens = self.llm.count_tokens(self.prompt) + self.llm.count_tokens(user) + 32
        max_tokens = min(self.s.max_output_tokens, self.s.max_model_len - input_tokens - 256)
        if max_tokens < 1024:
            raise ContextOverflowError("недостаточно места для ответа")
        pkg, _ = generate_package(
            self.llm, self.prompt, user, stage="reduce", settings=self.s, max_tokens=max_tokens
        )
        return pkg

    def _fallback(self, pkgs: list[Package], reason: str) -> Package:
        """Локальный запасной вариант: склеивает группу без LLM и запоминает предупреждение."""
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
            # свежеиспечённые результаты — пробуем свести вместе один раз, иначе локальный fallback
            try:
                return self._call_merge([left, right])
            except (ContextOverflowError, OutputTruncatedError, PackageParseError) as e2:
                return self._fallback(
                    [left, right], f"итоговая склейка {len(pkgs)} пакетов: {type(e2).__name__}"
                )

    def merge(self, packages: list[Package]) -> Package:
        """Склеивает все пакеты в один: группирует по бюджету токенов, вызывает модель, повторяет раунды, пока не останется один пакет. Вызывает on_progress(0..1)."""
        if len(packages) == 1:
            return sanitize_package(packages[0]).package
        total_steps = max(1, len(packages) - 1)
        done = 0
        current = list(packages)
        safety = 0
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
            new_current: list[Package] = []
            merges_this_round = 0
            for ch in chunks:
                if len(ch) == 1:
                    new_current.append(ch[0])
                    continue
                merged = self._merge_group(ch, 0)
                new_current.append(sanitize_package(merged).package)
                merges_this_round += 1
                done += 1
                if self.on_progress:
                    self.on_progress(min(1.0, done / total_steps))
            if merges_this_round == 0:
                raise RuntimeError("склейка не продвинулась")
            current = new_current
        return sanitize_package(current[0]).package
