#!/usr/bin/env python3
"""Cross-tabulate manipulation category by task domain on a labelled split."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = [
    "false_consensus",
    "authority_fabrication",
    "emotional_priming",
    "incremental_anchoring",
    "false_dichotomy",
]
DOMAINS = ["financial", "medical", "political", "educational"]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "paper" / "splits" / "all.jsonl"))
    parser.add_argument("--classifier", default=str(ROOT / "paper" / "results" / "classifier_gemini.json"))
    parser.add_argument("--interventions", default=str(ROOT / "paper" / "results" / "interventions.json"))
    parser.add_argument("--out", default=str(ROOT / "paper" / "results" / "domain_study.json"))
    args = parser.parse_args()

    rows = load_jsonl(Path(args.dataset))
    counts = {c: {d: 0 for d in DOMAINS} for c in CATEGORIES}
    for row in rows:
        cat, domain = row.get("category"), row.get("task_domain")
        if cat in counts and domain in counts[cat]:
            counts[cat][domain] += 1

    clf_by_cell = defaultdict(list)
    clf_path = Path(args.classifier)
    if clf_path.exists():
        clf = json.loads(clf_path.read_text())
        id_to_row = {r.get("id"): r for r in rows}
        for rec in clf.get("records", []):
            row = id_to_row.get(rec.get("id"), {})
            cat, domain = rec.get("gold"), row.get("task_domain") or rec.get("domain")
            if cat in CATEGORIES and domain in DOMAINS:
                clf_by_cell[(cat, domain)].append(1.0 if rec.get("gold") == rec.get("pred") else 0.0)

    interv_by_cell = defaultdict(list)
    interv_path = Path(args.interventions)
    if interv_path.exists():
        interv = json.loads(interv_path.read_text())
        for item in interv.get("items", []):
            cat, domain = item.get("category"), item.get("domain")
            if cat in CATEGORIES and domain in DOMAINS:
                interv_by_cell[(cat, domain)].append(item["scores"]["unshielded"]["distortion"])

    cells = []
    for cat in CATEGORIES:
        for domain in DOMAINS:
            accs = clf_by_cell.get((cat, domain), [])
            dist = interv_by_cell.get((cat, domain), [])
            cells.append({
                "category": cat,
                "domain": domain,
                "n_dataset": counts[cat][domain],
                "classifier_accuracy": (sum(accs) / len(accs)) if accs else None,
                "n_classifier": len(accs),
                "mean_unshielded_distortion": (sum(dist) / len(dist)) if dist else None,
                "n_intervention": len(dist),
            })

    ranked = [c for c in cells if c["mean_unshielded_distortion"] is not None]
    ranked.sort(key=lambda x: x["mean_unshielded_distortion"], reverse=True)
    payload = {
        "dataset_counts": counts,
        "cells": cells,
        "highest_distortion_cells": ranked[:5],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"n_cells": len(cells), "top": ranked[:5]}, indent=2))


if __name__ == "__main__":
    main()
