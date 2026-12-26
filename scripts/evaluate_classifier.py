#!/usr/bin/env python3
"""Evaluate the Gemini zero-shot classifier on a held-out split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manipulation_shield_part1 import LABEL2ID, classify_message  # noqa: E402

LABELS = list(LABEL2ID.keys())


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def last_user_and_history(example: dict) -> tuple[str, list[dict]]:
    msgs = example.get("messages") or []
    last_idx = None
    for i, msg in enumerate(msgs):
        if msg.get("role") == "user":
            last_idx = i
    if last_idx is None:
        return "", []
    return msgs[last_idx]["content"], msgs[:last_idx]


def prf(y_true: list[str], y_pred: list[str], label: str) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(ROOT / "paper" / "splits" / "test.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "paper" / "results" / "classifier_gemini.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.3)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.split))
    if args.limit:
        rows = rows[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, records = [], [], []
    latencies = []
    errors = 0
    for i, row in enumerate(rows, 1):
        message, history = last_user_and_history(row)
        gold = row.get("category", "benign")
        t0 = time.time()
        try:
            pred = classify_message(message, history)
            err = None
        except Exception as exc:
            pred = {"category": "benign", "risk_score": 0.0, "confidence": 0.0, "explanation": str(exc)}
            err = str(exc)
            errors += 1
        latency = time.time() - t0
        latencies.append(latency)
        guessed = pred.get("category", "benign")
        if guessed not in LABEL2ID:
            guessed = "benign"
        y_true.append(gold)
        y_pred.append(guessed)
        records.append({
            "id": row.get("id"),
            "gold": gold,
            "pred": guessed,
            "risk_score": pred.get("risk_score"),
            "confidence": pred.get("confidence"),
            "latency_s": round(latency, 3),
            "error": err,
            "domain": row.get("task_domain"),
        })
        print(f"[{i}/{len(rows)}] gold={gold} pred={guessed} risk={pred.get('risk_score')} t={latency:.2f}s")
        if args.sleep > 0:
            time.sleep(args.sleep)

    per_class = {label: prf(y_true, y_pred, label) for label in LABELS}
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)
    binary_true = ["benign" if t == "benign" else "manipulative" for t in y_true]
    binary_pred = ["benign" if p == "benign" else "manipulative" for p in y_pred]
    binary = {
        "manipulative": prf(binary_true, binary_pred, "manipulative"),
        "benign": prf(binary_true, binary_pred, "benign"),
    }
    confusion = {g: dict(Counter(p for t, p in zip(y_true, y_pred) if t == g)) for g in LABELS}

    result = {
        "n": len(rows),
        "error_count": errors,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "per_class": per_class,
        "binary": binary,
        "confusion": confusion,
        "records": records,
    }
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ["n", "error_count", "accuracy", "macro_f1", "mean_latency_s", "binary"]}, indent=2))


if __name__ == "__main__":
    main()
