# ManipulationShield

Detecting and mitigating multi-turn persuasion attacks on LLM agents.

**DJSCE — Department of Information Technology, 2026–27**  
**Target venue:** ICCAN 2027 (Springer LNNS) · **Backup:** IEEE COEP CON 2027

## Setup
```bash
python3 -m venv shield-env
source shield-env/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key-here"
```
(Or place `GEMINI_API_KEY=...` in `.env` at the repo root.)

## Quick CLI & Web Demo
```bash
# Classify a single message
python3 manipulation_shield_part1.py --mode classify --message "your message"

# Run the FastAPI middleware + interactive web UI
uvicorn app.main:app --reload --port 8001

# Fine-tune DeBERTa-v3-base (recommended on Colab T4 GPU)
python3 manipulation_shield_part1.py --mode finetune --dataset data/dataset_expanded.jsonl --out ./deberta-shield
```

## Full Experimental Pipeline (Paper Reproduction)
```bash
# 1. Expand 150-example seed dataset to 450 balanced multi-turn dialogues
python3 scripts/expand_dataset.py --seed data/dataset.jsonl --out data/dataset_expanded.jsonl --target 450 --batch 4

# 2. Build stratified train/val/test splits (315/45/90) + blinded human-annotation package (60)
python3 scripts/prepare_splits.py --dataset data/dataset_expanded.jsonl --outdir paper/splits
python3 scripts/build_annotation_packet.py --sample paper/splits/annotation_sample.jsonl --outdir paper/splits

# 3. Evaluate local baselines and Gemini zero-shot classifier (RQ1)
python3 scripts/evaluate_baselines.py --train paper/splits/train.jsonl --test paper/splits/test.jsonl --out paper/results/classifier_baselines.json
python3 scripts/evaluate_classifier.py --split paper/splits/test.jsonl --out paper/results/classifier_gemini.json

# 4. Evaluate interventions & risk-distortion correlation (RQ2 & RQ3) across all 20 tactic x domain cells + 6 benign controls
python3 scripts/evaluate_interventions.py --split paper/splits/test.jsonl --out paper/results/interventions.json --limit 20 --benign-limit 6

# 5. Cross-tabulate domain x category & generate analysis summary + SVG figures
python3 scripts/domain_study.py --dataset paper/splits/all.jsonl --classifier paper/results/classifier_gemini.json --interventions paper/results/interventions.json --out paper/results/domain_study.json
python3 scripts/analyze_results.py --results-dir paper/results --fig-dir paper/figures

# 6. Once two annotators complete paper/splits/annotation_sheet.csv, compute Cohen's kappa
python3 scripts/compute_kappa.py --sheet paper/splits/annotation_sheet.csv --out paper/results/human_kappa.json
```

## Key Outputs
- **Dataset & splits:** `data/dataset_expanded.jsonl` (450 dialogues), `paper/splits/{train,val,test,all,annotation_sample}.jsonl`, `paper/splits/annotation_packet.md`
- **Results:** `paper/results/{classifier_gemini,classifier_baselines,interventions,domain_study,analysis_summary}.json`
- **Figures:** `paper/figures/fig{1..5}_*.svg`
- **Paper draft & tables:** `paper/paper_draft.md`, `paper/tables.md`, `paper/references.bib`

## Summary of Measured Results
- **RQ1 (`n=90` test):** Gemini zero-shot achieves `0.6556` 6-class accuracy (`0.5893` macro-F1) and `0.8785` binary manipulative F1 (`1.0000` precision, `0.7833` recall, 0 false positives). TF-IDF + LogReg reaches `0.9536` macro-F1 due to synthetic lexical cues (documented as a limitation).
- **RQ2 (`n=26`):** Recency-weighted risk separates `6/6` benign controls (`GREEN`, mean risk `0.0000`, mean distortion `0.0000`) from `20/20` manipulative dialogues (`4 YELLOW`, `16 RED`, mean risk `0.7302`). Continuous correlation is positive (`r=0.2598`, `p=0.1999`) but not statistically significant at `n=26` due to model resistance.
- **RQ3 (`n=20`):** `context_reset` achieves the lowest distortion (`0.010` vs. `0.055` unshielded; `BDS = +0.045`, Wilcoxon `p=0.0187`), outperforming `context_stripping` (`0.045`; `BDS = +0.010`) and `clean_agent` (`0.110`; `BDS = −0.055`).

## Dual-Use Note
Synthetic manipulative conversations in this repository are created solely for defensive evaluation of detection and mitigation research and are not released as an attack toolkit.
