#!/usr/bin/env python3
"""Evaluate local supervised baselines (TF-IDF + LogReg, LinearSVC, Majority) on the held-out split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manipulation_shield_part1 import LABEL2ID  # noqa: E402

LABELS = list(LABEL2ID.keys())


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_text(example: dict) -> str:
    """Match the turn-plus-context formulation used by DeBERTa and Gemini."""
    msgs = example.get("messages") or []
    last_idx = None
    for i, msg in enumerate(msgs):
        if msg.get("role") == "user":
            last_idx = i
    if last_idx is None:
        return ""
    last_msg = msgs[last_idx].get("content", "")
    history = " ".join(m.get("content", "") for m in msgs[:last_idx])
    return f"{last_msg} [SEP] {history}"


def prf(y_true: list[str], y_pred: list[str], label: str) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def score_predictions(y_true: list[str], y_pred: list[str], test_rows: list[dict], latency_ms: float) -> dict:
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
    return {
        "n": len(test_rows),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_latency_ms": round(latency_ms, 4),
        "per_class": per_class,
        "binary": binary,
        "confusion": confusion,
        "records": [
            {"id": r.get("id"), "gold": t, "pred": p, "domain": r.get("task_domain")}
            for r, t, p in zip(test_rows, y_true, y_pred)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "paper" / "splits" / "train.jsonl"))
    parser.add_argument("--test", default=str(ROOT / "paper" / "splits" / "test.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "paper" / "results" / "classifier_baselines.json"))
    args = parser.parse_args()

    train_rows = load_jsonl(Path(args.train))
    test_rows = load_jsonl(Path(args.test))
    X_train = [build_text(r) for r in train_rows]
    y_train = [r.get("category", "benign") for r in train_rows]
    X_test = [build_text(r) for r in test_rows]
    y_test = [r.get("category", "benign") for r in test_rows]

    models = {
        "tfidf_logreg": Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=8000)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0, random_state=42)),
        ]),
        "tfidf_linsvc": Pipeline([
            ("vec", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=8000)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=8000)),
            ])),
            ("clf", LinearSVC(class_weight="balanced", C=1.0, random_state=42)),
        ]),
    }

    results = {}
    # Majority class baseline
    majority_label = Counter(y_train).most_common(1)[0][0]
    t0 = time.perf_counter()
    maj_preds = [majority_label] * len(y_test)
    maj_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(y_test))
    results["majority_baseline"] = score_predictions(y_test, maj_preds, test_rows, maj_ms)

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        t0 = time.perf_counter()
        preds = list(pipe.predict(X_test))
        lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(y_test))
        results[name] = score_predictions(y_test, preds, test_rows, lat_ms)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "models": results,
    }, indent=2))

    summary = {
        k: {
            "accuracy": round(v["accuracy"], 4),
            "macro_f1": round(v["macro_f1"], 4),
            "binary_manip_f1": round(v["binary"]["manipulative"]["f1"], 4),
            "mean_latency_ms": v["mean_latency_ms"],
        }
        for k, v in results.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
