# ManipulationShield

Detecting and mitigating persuasion propagation attacks in LLM agents.

**DJSCE — Department of Information Technology, 2026-27**

## Setup
```bash
python3 -m venv shield-env
source shield-env/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key-here"
```

## Usage
```bash
# Classify a message
python3 manipulation_shield_part1.py --mode classify --message "your message"

# Generate dataset
python3 manipulation_shield_part1.py --mode generate --n 20 --out data/dataset.jsonl

# Analyse a conversation
python3 manipulation_shield_part1.py --mode conversation --file data/convo.json

# Fine-tune DeBERTa (run on Colab T4)
python3 manipulation_shield_part1.py --mode finetune --dataset data/dataset.jsonl --out ./deberta-shield
```

## Dataset & Model Weights
Stored on shared Google Drive — ask team lead for access link.

## Team
| Person | Ownership |
|---|---|
| 1 | Dataset generation |
| 2 | DeBERTa fine-tuning |
| 3 | Risk accumulator + intervention engine |
| 4 | FastAPI middleware |
| 5 | Demo + evaluation |
