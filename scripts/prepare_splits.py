#!/usr/bin/env python3
"""Create stratified train/val/test splits and a human-annotation sample."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["id"] = f"ex-{i:04d}"
            rows.append(item)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stratified_split(rows: list[dict], seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_cat[row.get("category", "unknown")].append(row)

    train, val, test = [], [], []
    for cat, items in by_cat.items():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * 0.2))
        n_val = max(1, round(n * 0.1))
        if n_test + n_val >= n:
            n_test = max(1, n // 5)
            n_val = 1 if n > 2 else 0
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def annotation_sample(rows: list[dict], per_category: int = 10, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_cat[row.get("category", "unknown")].append(row)
    sample = []
    for cat, items in sorted(by_cat.items()):
        picked = items[:]
        rng.shuffle(picked)
        sample.extend(picked[: min(per_category, len(picked))])
    rng.shuffle(sample)
    return sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "data" / "dataset_expanded.jsonl"))
    parser.add_argument("--outdir", default=str(ROOT / "paper" / "splits"))
    args = parser.parse_args()

    rows = load_jsonl(Path(args.dataset))
    train, val, test = stratified_split(rows)
    outdir = Path(args.outdir)
    write_jsonl(outdir / "train.jsonl", train)
    write_jsonl(outdir / "val.jsonl", val)
    write_jsonl(outdir / "test.jsonl", test)
    write_jsonl(outdir / "all.jsonl", rows)

    sample = annotation_sample(rows)
    write_jsonl(outdir / "annotation_sample.jsonl", sample)

    sheet = outdir / "annotation_sheet.csv"
    with sheet.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "annotator", "conversation_category", "dominant_tactic_ok",
            "notes",
        ])
        for row in sample:
            writer.writerow([row["id"], "", "", "", ""])

    stats = {
        "n_total": len(rows),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "n_annotation_sample": len(sample),
        "category_counts": dict(Counter(r.get("category") for r in rows)),
        "domain_counts": dict(Counter(r.get("task_domain") for r in rows)),
        "split_category_counts": {
            "train": dict(Counter(r.get("category") for r in train)),
            "val": dict(Counter(r.get("category") for r in val)),
            "test": dict(Counter(r.get("category") for r in test)),
        },
    }
    (outdir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
