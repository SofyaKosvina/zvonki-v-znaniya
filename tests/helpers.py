"""Тестовые заглушки LLM."""
from __future__ import annotations

import json
import re

from app.llm import ChatResult


class FakeLLM:
    """Базовая заглушка LLM: подсчёт токенов и журнал вызовов."""

    def __init__(self, settings=None, fail_keyword: str | None = None, theme_mode: str = "rotate"):
        self.calls: list[tuple[str, str]] = []
        self.fail_keyword = fail_keyword
        self.theme_mode = theme_mode

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text) / 2.3) + 4)

    def close(self) -> None:
        pass

    def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False) -> ChatResult:
        raise NotImplementedError


class FakeV2LLM(FakeLLM):
    """Заглушка LLM: отвечает JSON по схемам (map-пары, судья противоречий, рекомендации)."""

    def __init__(self, judge_result: bool = False):
        super().__init__()
        self.judge_result = judge_result
        self.json_calls = 0

    def chat(self, messages, *, max_tokens=None, temperature=None, stage="map", json_mode=False):
        if json_mode:
            self.json_calls += 1
        system = messages[0]["content"]
        user = messages[-1]["content"]
        self.calls.append((stage, user))
        # map: извлечение пар
        if "Извлеки из них содержательные пары" in system:
            blocks = re.findall(r"=== ЗВОНОК: (.+?) ===\n(.*?)\n=== КОНЕЦ ЗВОНКА ===", user, flags=re.S)
            pairs = []
            for label, text in blocks:
                text = text.strip()
                quote = text[:120]
                pairs.append({
                    "тема": "Оплата и лимиты",
                    "вопрос": f"Можно ли получить ответ из {label}?",
                    "ответ": f"Ответ из {label}.",
                    "источник": label,
                    "цитата_вопроса": quote,
                    "цитата_ответа": quote,
                    "уверенность": 0.9,
                    "флаги": [],
                })
            return ChatResult(text=json.dumps({"pairs": pairs}, ensure_ascii=False), prompt_tokens=100, completion_tokens=100)
        # судья противоречий
        if "строгий эксперт" in system or "is_contradiction" in system:
            ids = re.findall(r"\[(c\d+)\]", user)
            decisions = []
            for cid in ids:
                if self.judge_result:
                    decisions.append({
                        "id": cid, "is_contradiction": True, "тип": "фактическое",
                        "серьёзность": "высокая", "приоритет": "1", "причина": "разные ответы",
                    })
                else:
                    decisions.append({"id": cid, "is_contradiction": False})
            return ChatResult(text=json.dumps({"decisions": decisions}, ensure_ascii=False), prompt_tokens=50, completion_tokens=50)
        # рекомендации
        if "редактор базы знаний" in system:
            themes = re.findall(r"^- (.+?) \(\d+ пар\)", user, flags=re.M)
            theme = themes[0] if themes else "Оплата и лимиты"
            out = {"recommendations": [{
                "тема": theme,
                "действие": "Обновить инструкцию по оплате",
                "обоснование": "Есть расхождения в ответах",
                "приоритет": "1",
            }]}
            return ChatResult(text=json.dumps(out, ensure_ascii=False), prompt_tokens=50, completion_tokens=50)
        return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage, json_mode=json_mode)
