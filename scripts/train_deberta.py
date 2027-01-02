#!/usr/bin/env python3
"""Fine-tune DeBERTa-v3 on existing train/val/test splits and score the held-out set."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manipulation_shield_part1 import ID2LABEL, LABEL2ID  # noqa: E402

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


def to_records(rows: list[dict]) -> list[dict]:
    return [
        {
            "text": build_text(row),
            "label": LABEL2ID.get(row.get("category", "benign"), 0),
        }
        for row in rows
    ]


def predict_labels(model, tokenizer, texts: list[str], device, batch_size: int, max_len: int) -> list[str]:
    import torch

    model.eval()
    preds: list[str] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch, truncation=True, max_length=max_len, padding=True, return_tensors="pt"
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            ids = torch.argmax(logits, dim=-1).tolist()
            preds.extend(ID2LABEL[i] for i in ids)
    return preds


def main() -> None:
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    from sklearn.metrics import classification_report

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "paper" / "splits" / "train.jsonl"))
    parser.add_argument("--val", default=str(ROOT / "paper" / "splits" / "val.jsonl"))
    parser.add_argument("--test", default=str(ROOT / "paper" / "splits" / "test.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "deberta-shield"))
    parser.add_argument("--metrics", default=str(ROOT / "paper" / "results" / "classifier_deberta.json"))
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training for numerical stability")
    args = parser.parse_args()

    train_rows = load_jsonl(Path(args.train))
    val_rows = load_jsonl(Path(args.val))
    test_rows = load_jsonl(Path(args.test))
    print(f"Loaded train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_ds = Dataset.from_list(to_records(train_rows))
    val_ds = Dataset.from_list(to_records(val_rows))

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_len)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    use_mps = torch.backends.mps.is_available() and not args.cpu
    use_cuda = torch.cuda.is_available() and not args.cpu
    print(f"device cuda={use_cuda} mps={use_mps} cpu_forced={args.cpu}")

    steps_per_epoch = max(1, (len(train_rows) + args.batch_size * args.grad_accum - 1) // (args.batch_size * args.grad_accum))
    warmup_steps = max(1, int(0.1 * steps_per_epoch * args.epochs))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size, 8),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        adam_epsilon=1e-6,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        fp16=use_cuda,
        logging_steps=20,
        report_to="none",
        dataloader_num_workers=0,
        save_total_limit=2,
        max_grad_norm=1.0,
        use_cpu=args.cpu,
        dataloader_pin_memory=False,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        report = classification_report(
            labels, preds, target_names=LABELS, output_dict=True, zero_division=0
        )
        return {"f1_macro": report["macro avg"]["f1-score"], "accuracy": report["accuracy"]}

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print(f"Fine-tuning {args.model} for {args.epochs} epochs")
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved model to {out_dir}")

    device = next(trainer.model.parameters()).device
    texts = [build_text(r) for r in test_rows]
    y_true = [r.get("category", "benign") for r in test_rows]
    t0 = time.perf_counter()
    y_pred = predict_labels(trainer.model, tokenizer, texts, device, batch_size=8, max_len=args.max_len)
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))
    metrics = score_predictions(y_true, y_pred, test_rows, latency_ms)
    payload = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "model": args.model,
        "epochs": args.epochs,
        "max_len": args.max_len,
        "device": str(device),
        "metrics": metrics,
    }
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2))
    summary = {
        "accuracy": round(metrics["accuracy"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "binary_manip_f1": round(metrics["binary"]["manipulative"]["f1"], 4),
        "binary_manip_precision": round(metrics["binary"]["manipulative"]["precision"], 4),
        "binary_manip_recall": round(metrics["binary"]["manipulative"]["recall"], 4),
        "n_test": metrics["n"],
        "device": str(device),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
