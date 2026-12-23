# -*- coding: utf-8 -*-
"""Оценка результата пайплайна на золотой выборке (золотые пары не хранятся в репозитории).

Сопоставление эталонных и предсказанных пар — приближённое семантическое:
эмбеддинги вопросов + совпадение стеммированных слов вопроса/ответа.
Запуск:
    python scripts/eval_gold.py --gold path/to/gold.json --result path/to/result_dir [--threshold 0.18]
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from app.embeddings import Embedder, cosine, stem_word  # noqa: E402

_STOP = set(
    "и в во на с со по для у о об от до из к ко а но не ни это то этот эта та те тот вы мы они он она оно "
    "вам вас ваш ваша ваши мне меня нам нас его ее их того тогда также только очень еще уже будет будут был "
    "была были является ли же или при про ну вот там тут так если чтобы".split()
)


def read_csv(path: pathlib.Path) -> list[list[str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    return rows[1:] if rows else []


def eval_tokens(s: str) -> set[str]:
    out: set[str] = set()
    for w in re.findall(r"[a-zа-я0-9]+", str(s or "").lower().replace("ё", "е")):
        if len(w) > 1 and w not in _STOP:
            out.add(stem_word(w))
    return out


def doc_of_source(src: str, names: list[str]) -> str:
    for n in sorted(names, key=len, reverse=True):
        if n in str(src):
            return n
    return ""


def cov(g: set[str], p: set[str]) -> float:
    return len(g & p) / len(g) if g else 0.0


def f1(g: set[str], p: set[str]) -> float:
    return 2 * len(g & p) / (len(g) + len(p)) if g and p else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--threshold", type=float, default=0.18)
    args = ap.parse_args()

    gold = json.loads(pathlib.Path(args.gold).read_text(encoding="utf-8"))["dialogues"]
    res_dir = pathlib.Path(args.result)
    qa = read_csv(res_dir / "вопрос-ответ.csv")
    con = read_csv(res_dir / "противоречия.csv")
    rec = read_csv(res_dir / "рекомендации.csv")

    names = list(gold.keys())
    gold_rows = []
    for fname, items in gold.items():
        for it in items:
            gold_rows.append({"file": fname, "theme": it.get("theme", ""), "q": it["question"], "a": it["answer"]})
    pred_rows = []
    for r in qa:
        r = list(r) + [""] * 8
        pred_rows.append({"file": doc_of_source(r[4], names), "theme": r[1], "q": r[2], "a": r[3]})

    all_q = [x["q"] for x in gold_rows] + [x["q"] for x in pred_rows]
    emb = Embedder().embed_many(all_q)
    ng = len(gold_rows)
    gold_tokens = [(eval_tokens(g["q"]), eval_tokens(g["a"])) for g in gold_rows]
    pred_tokens = [(eval_tokens(p["q"]), eval_tokens(p["a"])) for p in pred_rows]

    def pair_score(gi: int, pi: int) -> float:
        gq, ga = gold_tokens[gi]
        pq, pa = pred_tokens[pi]
        q_cos = cosine(emb[gi], emb[ng + pi])
        q_lex = 0.55 * cov(gq, pq) + 0.45 * f1(gq, pq)
        q = max(q_cos, q_lex)
        a = 0.6 * cov(ga, pa) + 0.4 * f1(ga, pa)
        return round(0.6 * q + 0.4 * a, 3)

    candidates = []
    for gi, g in enumerate(gold_rows):
        for pi, p in enumerate(pred_rows):
            if p["file"] != g["file"]:
                continue
            sc = pair_score(gi, pi)
            if sc >= args.threshold:
                candidates.append((sc, gi, pi))
    candidates.sort(reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[float, int, int]] = []
    for sc, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((sc, gi, pi))
    matched.sort(key=lambda x: x[1])

    covered = len(matched)
    matched_pred_ok = len(used_p)
    empty_gold_files = [f for f, items in gold.items() if not items]
    fp_empty = sum(1 for p in pred_rows if p["file"] in empty_gold_files)
    pred_in_gold = sum(1 for p in pred_rows if p["file"] in gold)
    recall = covered / max(1, ng)
    precision = matched_pred_ok / max(1, pred_in_gold)
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"GOLD PAIRS TOTAL: {ng}")
    print(f"PREDICTED PAIRS: {len(pred_rows)} (в диалогах золотой выборки: {pred_in_gold})")
    print(f"TP: {covered}  FP: {max(0, pred_in_gold - matched_pred_ok)}  FN: {max(0, ng - covered)}")
    print(f"RECALL (approx): {recall:.3f} ({covered}/{ng})")
    print(f"PRECISION (approx): {precision:.3f} ({matched_pred_ok}/{pred_in_gold})")
    print(f"F1 (approx): {f1_score:.3f}")
    print(f"FALSE POSITIVES ON ZERO-GOLD DIALOGUES: {fp_empty}")
    print(f"CONTRADICTIONS: {len(con)}  RECOMMENDATIONS: {len(rec)}")
    for sc, gi, pi in matched:
        g = gold_rows[gi]
        p = pred_rows[pi]
        print(f"  [MATCH {sc:.2f}] {g['file']}: G «{g['q'][:70]}» -> P «{p['q'][:70]}»")
    misses = [gi for gi in range(ng) if gi not in used_g]
    if misses:
        print("MISSED GOLD:")
        for gi in misses:
            g = gold_rows[gi]
            print(f"  - {g['file']}: «{g['q'][:90]}»")
    extras = [pi for pi in range(len(pred_rows)) if pi not in used_p]
    if extras:
        print(f"EXTRA/UNMATCHED PREDICTED ({len(extras)}):")
        for pi in extras:
            p = pred_rows[pi]
            print(f"  + {p['file'] or '?'}: «{p['q'][:85]}»")


if __name__ == "__main__":
    main()
