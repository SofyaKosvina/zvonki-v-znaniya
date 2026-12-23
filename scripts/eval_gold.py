# -*- coding: utf-8 -*-
"""Оценка результата пайплайна на золотой выборке (золотые пары не хранятся в репозитории).

Запуск:
    python scripts/eval_gold.py --gold path/to/gold.json --result path/to/result_dir
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from app.embeddings import Embedder, cosine, norm_text, text_similarity  # noqa: E402


def read_csv(path: pathlib.Path) -> list[list[str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    return rows[1:] if rows else []


def doc_of_source(src: str, names: list[str]) -> str:
    for n in sorted(names, key=len, reverse=True):
        if n in str(src):
            return n
    return ""


def pair_score(q1: str, a1: str, q2: str, a2: str, q_emb, q_idx1: int, q_idx2: int) -> float:
    qs = cosine(q_emb[q_idx1], q_emb[q_idx2])
    a_sim = text_similarity(a1, a2)
    # пересечение чисел/ключевых слов в ответе помогает для коротких ответов
    return round(0.5 * qs + 0.5 * a_sim, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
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

    all_q = [g["q"] for g in gold_rows] + [p["q"] for p in pred_rows]
    emb = Embedder().embed_many(all_q)
    ng = len(gold_rows)
    gold_idx = list(range(ng))
    pred_idx = list(range(ng, ng + len(pred_rows)))

    # similarity matrix
    matched_gold: dict[int, tuple[int, float]] = {}
    matched_pred: dict[int, tuple[int, float]] = {}
    for gi in gold_idx:
        g = gold_rows[gi]
        best = (-1, -1.0)
        for pi_off, p in enumerate(pred_rows):
            if p["file"] != g["file"]:
                continue
            pi = pred_idx[pi_off]
            sc = pair_score(g["q"], g["a"], p["q"], p["a"], emb, gi, pi)
            if sc > best[1]:
                best = (pi_off, sc)
        matched_gold[gi] = best
        if best[0] >= 0 and best[1] >= args.threshold:
            pi = pred_idx[best[0]]
            prev = matched_pred.get(best[0], (-1, -1.0))
            if best[1] > prev[1]:
                matched_pred[best[0]] = (gi, best[1])

    covered = sum(1 for gi in gold_idx if matched_gold[gi][1] >= args.threshold)
    matched_pred_ok = sum(1 for pi_off in range(len(pred_rows)) if pi_off in matched_pred)
    print(f"GOLD PAIRS TOTAL: {ng}")
    print(f"PREDICTED PAIRS: {len(pred_rows)}")
    print(f"RECALL: {covered}/{ng} = {covered / max(1, ng):.2f}")
    print(f"PRECISION(эвристика): {matched_pred_ok}/{len(pred_rows)} = {matched_pred_ok / max(1, len(pred_rows)):.2f}")
    print(f"CONTRADICTIONS: {len(con)}  RECOMMENDATIONS: {len(rec)}")
    print("\nПо диалогам:")
    for fname in names:
        gis = [i for i in gold_idx if gold_rows[i]["file"] == fname]
        pis = [i for i, p in enumerate(pred_rows) if p["file"] == fname]
        print(f"  {fname}: gold={len(gis)}, predicted={len(pis)}")
        for gi in gis:
            pi_off, sc = matched_gold[gi]
            status = "OK" if sc >= args.threshold else "MISS"
            print(f"    [{status} {sc:.2f}] {gold_rows[gi]['theme']}: {gold_rows[gi]['q']}")
            if pi_off >= 0:
                p = pred_rows[pi_off]
                print(f"        -> {p['theme']}: {p['q']} | {p['a'][:120]}")
        unmatched = [i for i in pis if (i - 0) not in () and i not in matched_pred]
        # find unmatched predicted indices by file
        for pi_off, p in enumerate(pred_rows):
            if p["file"] == fname and pi_off not in matched_pred:
                print(f"    [EXTRA] {p['theme']}: {p['q']} | {p['a'][:120]}")


if __name__ == "__main__":
    main()
