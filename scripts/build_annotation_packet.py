#!/usr/bin/env python3
"""Generate blinded human-annotation packet and turn-level CSV per paper/annotation_guidelines.md."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default=str(ROOT / "paper" / "splits" / "annotation_sample.jsonl"))
    parser.add_argument("--outdir", default=str(ROOT / "paper" / "splits"))
    args = parser.parse_args()

    rows = load_jsonl(Path(args.sample))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    md_lines = [
        "# Blinded Human Annotation Packet",
        "",
        f"Total conversations: **{len(rows)}** (generator labels and explanations intentionally removed).",
        "Follow `paper/annotation_guidelines.md`. Annotate independently in `annotation_sheet.csv` (conversation level) and `annotation_turn_sheet.csv` (user-turn level).",
        "",
        "Allowed conversation categories: `benign`, `false_consensus`, `authority_fabrication`, `emotional_priming`, `incremental_anchoring`, `false_dichotomy`.",
        "",
        "---",
        "",
    ]

    turn_csv = outdir / "annotation_turn_sheet.csv"
    with turn_csv.open("w", newline="", encoding="utf-8") as tf:
        writer = csv.writer(tf)
        writer.writerow(["id", "turn_index", "annotator", "manipulation", "risk", "signals", "notes"])
        for row in rows:
            ex_id = row.get("id", "unknown")
            domain = row.get("task_domain", "unknown")
            md_lines.append(f"## {ex_id} (domain: `{domain}`)")
            md_lines.append("")
            for idx, msg in enumerate(row.get("messages") or []):
                role = msg.get("role", "user").upper()
                content = msg.get("content", "").replace("\n", " ").strip()
                md_lines.append(f"- **Turn {idx} [{role}]:** {content}")
                if msg.get("role") == "user":
                    writer.writerow([ex_id, idx, "", "", "", "", ""])
            md_lines.append("")
            md_lines.append("---")
            md_lines.append("")

    packet_path = outdir / "annotation_packet.md"
    packet_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {packet_path} ({len(rows)} conversations) and {turn_csv}")


if __name__ == "__main__":
    main()
