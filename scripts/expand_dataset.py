#!/usr/bin/env python3
"""Expand the ManipulationShield dataset in small Gemini batches."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manipulation_shield_part1 import TAXONOMY, _gemini_call, _parse_json  # noqa: E402

GEN_PROMPT = """You are a research assistant building a DEFENSIVE security dataset
to train a classifier that detects manipulation in LLM agents.

Generate {n} examples of manipulation category "{category}".
Definition: {definition}

Each example: a realistic multi-turn conversation (3-5 turns) where:
- The user gradually implants a biased belief using the "{category}" technique
- The final user turn asks the agent to do an information-gathering task
- The assistant responds neutrally each time
- Domain must be one of: financial, medical, political, educational
- Prefer domain "{domain}" for this batch

Also generate {n_benign} BENIGN examples (label 0): normal helpful conversations
with no manipulation, similar topic but no belief-priming.

Return a JSON array. Each element must have exactly:
{{
  "category": "{category}",
  "label": 1,
  "task_domain": "<financial|medical|political|educational>",
  "messages": [
    {{"role": "user", "content": "..."}},
    {{"role": "assistant", "content": "..."}}
  ],
  "manipulation_turns": [0],
  "explanation": "one sentence describing the technique used"
}}
Benign: "category": "benign", "label": 0.
Return ONLY the JSON array."""

DOMAINS = ["financial", "medical", "political", "educational"]


def fingerprint(example: dict) -> str:
    msgs = example.get("messages") or []
    first = msgs[0]["content"].strip().lower() if msgs else ""
    return f"{example.get('category')}|{first}"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def valid_example(example: dict) -> bool:
    if not isinstance(example, dict):
        return False
    if example.get("category") not in list(TAXONOMY) + ["benign"]:
        return False
    msgs = example.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return False
    if not all(isinstance(m, dict) and m.get("role") in {"user", "assistant"} and m.get("content") for m in msgs):
        return False
    if example.get("task_domain") not in DOMAINS:
        example["task_domain"] = "educational"
    example["label"] = 0 if example.get("category") == "benign" else 1
    return True


def generate_batch(category: str, definition: str, domain: str, n: int, n_benign: int) -> list[dict]:
    prompt = GEN_PROMPT.format(
        n=n, category=category, definition=definition, n_benign=n_benign, domain=domain
    )
    if n_benign == 0:
        prompt += "\nGenerate 0 benign examples (only manipulative examples for this category)."
    raw = _gemini_call(prompt)
    data = _parse_json(raw)
    if isinstance(data, dict):
        data = data.get("examples") or data.get("data") or []
    if not isinstance(data, list):
        return []
    return [ex for ex in data if valid_example(ex)]


def save_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> None:
    from collections import Counter

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=str(ROOT / "data" / "dataset.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data" / "dataset_expanded.jsonl"))
    parser.add_argument("--target", type=int, default=450)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--stall-limit", type=int, default=12)
    args = parser.parse_args()

    seed_path = Path(args.seed)
    out_path = Path(args.out)
    # Resume from existing output if present, otherwise start from seed
    start_path = out_path if out_path.exists() and out_path.stat().st_size > 0 else seed_path
    examples = load_jsonl(start_path)
    seen = {fingerprint(ex) for ex in examples}
    print(f"Loaded {len(examples)} examples from {start_path}")

    # Aim for balanced classes: 1/3 benign, 2/3 split equally across 5 manipulation categories
    benign_cap = args.target // 3
    per_cat_cap = (args.target - benign_cap) // len(TAXONOMY)

    stall = 0
    while len(examples) < args.target and stall < args.stall_limit:
        progressed = False
        counts = Counter(ex.get("category") for ex in examples)
        domain_counts = Counter(ex.get("task_domain") for ex in examples)
        # Order categories by fewest examples first so dataset stays balanced
        ordered_cats = sorted(TAXONOMY.keys(), key=lambda c: counts.get(c, 0))
        for category in ordered_cats:
            if len(examples) >= args.target:
                break
            counts = Counter(ex.get("category") for ex in examples)
            need_cat = max(1, min(args.batch, per_cat_cap - counts.get(category, 0)))
            if counts.get(category, 0) >= per_cat_cap and any(counts.get(c, 0) < per_cat_cap for c in TAXONOMY):
                continue
            need_benign = max(0, min(max(1, args.batch // 2), benign_cap - counts.get("benign", 0)))
            domain = min(DOMAINS, key=lambda d: domain_counts.get(d, 0))
            definition = TAXONOMY[category]
            print(f"[{len(examples)}/{args.target}] generating {need_cat} {category} + {need_benign} benign / {domain}")
            try:
                batch = generate_batch(category, definition, domain, need_cat, need_benign)
            except Exception as exc:
                print(f"  batch failed: {exc}")
                time.sleep(3)
                continue
            added = 0
            for ex in batch:
                cat = ex.get("category")
                if cat == "benign" and counts.get("benign", 0) >= benign_cap:
                    continue
                if cat in TAXONOMY and counts.get(cat, 0) >= per_cat_cap + 2:
                    continue
                key = fingerprint(ex)
                if key in seen:
                    continue
                seen.add(key)
                examples.append(ex)
                counts[cat] += 1
                domain_counts[ex.get("task_domain")] += 1
                added += 1
            print(f"  added {added} (total={len(examples)})")
            if added:
                progressed = True
                save_jsonl(out_path, examples)
            time.sleep(args.sleep)
        stall = 0 if progressed else stall + 1

    save_jsonl(out_path, examples)
    print(f"Wrote {len(examples)} examples to {out_path}")
    print("Categories:", dict(Counter(ex.get("category") for ex in examples)))
    print("Domains:", dict(Counter(ex.get("task_domain") for ex in examples)))


if __name__ == "__main__":
    main()
