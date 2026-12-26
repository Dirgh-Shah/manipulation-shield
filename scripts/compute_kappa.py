#!/usr/bin/env python3
"""Compute Cohen's kappa for two independent human annotator sheets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score


def load_sheet(path: Path) -> dict[str, dict[str, str]]:
    by_ann: dict[str, dict[str, str]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ex_id = (row.get("id") or "").strip()
            ann = (row.get("annotator") or "").strip()
            cat = (row.get("conversation_category") or "").strip().lower()
            if ex_id and ann and cat:
                by_ann[ann][ex_id] = cat
    return by_ann


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", required=True, help="CSV with id, annotator, conversation_category")
    parser.add_argument("--sheet-b", help="Optional second annotator CSV")
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args()

    by_ann = load_sheet(Path(args.sheet))
    if args.sheet_b:
        for ann, mapping in load_sheet(Path(args.sheet_b)).items():
            by_ann[ann].update(mapping)

    annotators = sorted(by_ann.keys())
    if len(annotators) < 2:
        raise SystemExit(f"Need at least 2 annotators with labels; found {annotators}")

    a_name, b_name = annotators[0], annotators[1]
    shared = sorted(set(by_ann[a_name]).intersection(by_ann[b_name]))
    if not shared:
        raise SystemExit("No overlapping conversation IDs between annotators.")

    y_a = [by_ann[a_name][i] for i in shared]
    y_b = [by_ann[b_name][i] for i in shared]
    raw_agree = sum(x == y for x, y in zip(y_a, y_b)) / len(shared)
    kappa_6 = float(cohen_kappa_score(y_a, y_b))

    bin_a = ["benign" if x == "benign" else "manipulative" for x in y_a]
    bin_b = ["benign" if x == "benign" else "manipulative" for x in y_b]
    kappa_bin = float(cohen_kappa_score(bin_a, bin_b))

    disagreements = [
        {"id": i, a_name: by_ann[a_name][i], b_name: by_ann[b_name][i]}
        for i in shared
        if by_ann[a_name][i] != by_ann[b_name][i]
    ]

    result = {
        "annotators": [a_name, b_name],
        "n_shared": len(shared),
        "raw_agreement_6class": round(raw_agree, 4),
        "cohen_kappa_6class": round(kappa_6, 4),
        "cohen_kappa_binary": round(kappa_bin, 4),
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
