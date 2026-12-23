"""Локальные лёгкие эмбеддинги (feature hashing) для дедупликации и поиска похожих вопросов.

Не требуют внешних моделей и GPU: работают детерминированно на CPU.
Используются как кандидат-генератор для кластеризации вопросов и поиска дублей;
окончательные решения (противоречия, рекомендации) принимает LLM.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

_WORD_RE = re.compile(r"[a-zа-я0-9]+")

# Частые служебные слова, которые не несут смысла вопроса
_STOP = {
    "и", "в", "во", "на", "с", "со", "по", "для", "у", "о", "об", "от", "до", "из", "к", "ко",
    "а", "но", "не", "ни", "нет", "да", "это", "то", "тот", "та", "те", "вы", "мы", "они", "он",
    "она", "оно", "есть", "быть", "бы", "же", "ли", "или", "при", "про", "ну", "вот", "там", "тут",
    "так", "уже", "если", "чтобы", "как", "что", "где", "когда", "почему", "зачем", "какой",
    "какая", "какие", "каком", "какую", "каким", "можно", "вам", "вас", "ваш", "ваша", "ваши",
    "мне", "меня", "нам", "нас", "его", "ее", "их", "этот", "эта", "эти", "того", "тогда", "также",
    "только", "очень", "еще", "уже", "будет", "будут", "был", "была", "были", "является",
}


_RU_ENDINGS = sorted([
    "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "остью", "ость", "ание", "ения",
    "ией", "ию", "ия", "ие", "ый", "ий", "ой", "ей", "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю",
    "ах", "ях", "ов", "ев", "ам", "ям", "ом", "ем", "а", "я", "о", "е", "ы", "и", "у", "ю", "ь",
], key=len, reverse=True)


def stem_word(w: str) -> str:
    """Простой стеммер для русских слов: отрезает частые окончания (для сопоставления форм)."""
    w = str(w or "")
    if len(w) <= 4:
        return w
    for suf in _RU_ENDINGS:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def norm_text(s: str) -> str:
    """Нормализует текст: регистр, ё→е, пунктуация, пробелы."""
    t = str(s or "").lower().replace("ё", "е")
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def tokens(s: str) -> list[str]:
    """Слова значимых частей речи (без стоп-слов), в стеммированном виде."""
    out = []
    for w in _WORD_RE.findall(norm_text(s)):
        if len(w) > 1 and w not in _STOP:
            st = stem_word(w)
            if st not in _STOP and len(st) > 1:
                out.append(st)
    return out


class Embedder:
    """Хеширующие TF-IDF эмбеддинги фиксированной размерности для коротких текстов."""

    def __init__(self, dims: int = 1024):
        self.dims = dims

    def _features(self, text: str, idf: dict[str, float]) -> dict[int, float]:
        """Строит разреженный вектор признаков: слова (с IDF) + символьные 4-граммы."""
        vec: dict[int, float] = {}

        def add(feature: str, weight: float) -> None:
            h = zlib.crc32(feature.encode("utf-8")) % self.dims
            vec[h] = vec.get(h, 0.0) + weight

        words = tokens(text)
        for w in words:
            add("w:" + w, idf.get(w, 1.0))
        joined = " " + " ".join(words) + " "
        for i in range(0, max(0, len(joined) - 3)):
            g = joined[i : i + 4]
            if g.strip() and " " not in g.strip()[:1]:
                add("c:" + g, 0.25)
        if not vec:
            add("empty:" + norm_text(text), 1.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def embed_many(self, texts: list[str]) -> list[dict[int, float]]:
        """Строит нормализованные эмбеддинги для списка текстов с IDF по корпусу."""
        n = max(1, len(texts))
        df: Counter[str] = Counter()
        tokenized = []
        for t in texts:
            ws = tokens(t)
            tokenized.append(ws)
            for w in set(ws):
                df[w] += 1
        idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
        return [self._features(t, idf) for t in texts]


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    """Косинусная близость двух разреженных векторов."""
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def text_similarity(a: str, b: str) -> float:
    """Лексическая близость двух коротких текстов (по значимым словам)."""
    wa, wb = set(tokens(a)), set(tokens(b))
    if not wa or not wb:
        return 1.0 if norm_text(a) == norm_text(b) else 0.0
    j = len(wa & wb) / len(wa | wb)
    # бонус за вхождение одного множества в другое (разная полнота формулировки)
    overlap = len(wa & wb) / min(len(wa), len(wb))
    return max(j, 0.85 * overlap)
