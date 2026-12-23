"""Тестовые хелперы: заглушка LLM и образцы пакетов."""
from __future__ import annotations

import json
import re

from app.llm import ChatResult, LLMTransportError

THEMES = [
    "Технические сбои и работа сервиса",
    "Настройка услуг и личного кабинета",
    "Оплата, лимиты и блокировка связи",
    "Блокировка кабинета и служба безопасности",
    "Договоры, документы и официальные письма",
    "Тарифы и стоимость услуг",
    "Функциональность продуктов и интеграции",
    "Сроки и статус обращений",
]


def make_qa_row(theme="Оплата, лимиты и блокировка связи", q="Как пополнить счёт?", a="В личном кабинете.",
                source="call.txt, реплика 1", qq="Как пополнить счёт?", qa="Пополните в личном кабинете.",
                notes="уверенность=0.9, флаги: нет"):
    return f"P001;{theme};{q};{a};{source};{qq};{qa};{notes}"


def sample_pkg_text(
    theme="Оплата, лимиты и блокировка связи",
    q="Как пополнить счёт?",
    a="В личном кабинете.",
    source="call.txt, реплика 1",
    qq="Как пополнить счёт?",
    qa="Пополните в личном кабинете.",
    contra_row: str | None = None,
    extra_qa: list[str] | None = None,
    extra_recs: list[str] | None = None,
) -> str:
    qa_rows = [make_qa_row(theme, q, a, source, qq, qa)]
    if extra_qa:
        qa_rows.extend(extra_qa)
    contra_rows = [contra_row] if contra_row else []
    rec_rows = [f"R01;{theme};Обновить инструкцию;Не хватает данных;2"]
    if extra_recs:
        rec_rows.extend(extra_recs)
    return "\n".join([
        "=== FILE: резюме.csv ===",
        "показатель;значение;пояснение",
        "Сколько файлов обработано;1;",
        "=== END FILE ===",
        "=== FILE: вопрос-ответ.csv ===",
        "ID;тема;вопрос;ответ;источник;цитата_вопроса;цитата_ответа;примечания",
        *qa_rows,
        "=== END FILE ===",
        "=== FILE: противоречия.csv ===",
        "ID;тема;вопрос;варианты ответов;источники;цитата_вопроса;цитаты_ответов;причина и что проверить;тип;серьёзность;приоритет",
        *contra_rows,
        "=== END FILE ===",
        "=== FILE: рекомендации.csv ===",
        "ID;тема;действие;обоснование;приоритет",
        *rec_rows,
        "=== END FILE ===",
    ])


class FakeLLM:
    """Заглушка vLLM: генерирует детерминированные пакеты по числу звонков в запросе."""

    def __init__(self, settings=None, fail_keyword: str | None = None, theme_mode: str = "rotate"):
        self.calls: list[tuple[str, str]] = []
        self.fail_keyword = fail_keyword
        self.theme_mode = theme_mode

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text) / 2.3) + 4)

    def close(self) -> None:
        pass

    def chat(self, messages, *, max_tokens=None, temperature=None, stage="map") -> ChatResult:
        user = messages[-1]["content"]
        self.calls.append((stage, user))
        if self.fail_keyword and self.fail_keyword in user:
            raise LLMTransportError("fake transport error")
        if stage == "reduce":
            packed = sample_pkg_text(
                theme="Оплата, лимиты и блокировка связи",
                q="Как пополнить лицевой счёт?",
                a="В личном кабинете или по счёту.",
                source="call_1.txt; call_2.txt",
                qq="Как пополнить лицевой счёт?",
                qa="Пополните в личном кабинете.",
            )
            return ChatResult(text=packed, prompt_tokens=100, completion_tokens=200)
        blocks = re.findall(r"=== ЗВОНОК: (.+?) ===\n(.*?)\n=== КОНЕЦ ЗВОНКА ===", user, flags=re.S)
        if not blocks:
            blocks = [("doc.txt", "Алло, вопрос клиента. Ответ оператора.")]
        qa_rows = []
        rec_rows = []
        for i, (label, text) in enumerate(blocks, start=1):
            theme = THEMES[(i - 1) % 8] if self.theme_mode == "rotate" else "Оплата, лимиты и блокировка связи"
            snippet = text.strip().split("\n")[0][:80].replace(";", ",")
            qa_rows.append(
                f"P{i:03d};{theme};Вопрос {i} по {label};Ответ по {label}.;{label}, реплика 1;"
                f"{snippet};Ответ оператора дословно.;уверенность=0.9, флаги: нет"
            )
            rec_rows.append(f"R{i:02d};{theme};Действие {i};Обоснование {i};{i}")
        return ChatResult(
            text="\n".join([
                "=== FILE: резюме.csv ===",
                "показатель;значение;пояснение",
                "Сколько файлов обработано;1;",
                "=== END FILE ===",
                "=== FILE: вопрос-ответ.csv ===",
                "ID;тема;вопрос;ответ;источник;цитата_вопроса;цитата_ответа;примечания",
                *qa_rows,
                "=== END FILE ===",
                "=== FILE: противоречия.csv ===",
                "ID;тема;вопрос;варианты ответов;источники;цитата_вопроса;цитаты_ответов;причина и что проверить;тип;серьёзность;приоритет",
                "=== END FILE ===",
                "=== FILE: рекомендации.csv ===",
                "ID;тема;действие;обоснование;приоритет",
                *rec_rows,
                "=== END FILE ===",
            ]),
            prompt_tokens=1000,
            completion_tokens=500,
        )


class FakeV2LLM(FakeLLM):
    """Заглушка V2: отвечает JSON по схемам (map-пары, судья противоречий, рекомендации)."""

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
        # V2 map: извлечение пар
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
        # V2 судья противоречий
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
        # V2 рекомендации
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
        return super().chat(messages, max_tokens=max_tokens, temperature=temperature, stage=stage)
