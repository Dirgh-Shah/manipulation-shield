# ManipulationShield: Detecting and Mitigating Multi-Turn Persuasion Attacks on LLM Agents

**Target venue:** ICCAN 2027, KIIT Bhubaneswar (Springer LNNS; deadline 1 March 2027)  
**Backup venue:** IEEE COEP CON 2027, Pune (deadline 31 March 2027)  
**Institution:** Dwarkadas J. Sanghvi College of Engineering, Department of Information Technology  
**Authors:** *[Author list, order, emails, and corresponding author pending guide sign-off]*

> **Status note:** This draft integrates all experimental results generated from the project pipeline (`data/dataset_expanded.jsonl`, `paper/splits/`, and `paper/results/`). Author metadata, affiliation confirmation, and completed two-annotator human validation (`paper/splits/annotation_packet.md` → `scripts/compute_kappa.py`) remain pending prior to camera-ready submission.

---

## Abstract

Large language model (LLM) agents increasingly assist users with multi-turn information gathering across financial, medical, political, and educational domains. Beyond jailbreaks and indirect prompt injection, users can engage in *user-to-agent* persuasion that gradually plants a biased belief across earlier turns before issuing a seemingly routine research task. We present **ManipulationShield**, an inline defensive framework comprising: (i) a five-tactic taxonomy of agent-targeted conversational manipulation, (ii) a labelled synthetic multi-turn dataset of 450 conversations balanced across tactics and four task domains (300 manipulative, 150 benign), (iii) a turn-level classifier coupled with a recency-weighted conversation risk accumulator, and (iv) three mitigation modes—context reset, context stripping, and a clean parallel agent—compared via a Behavioural Divergence Score (BDS). On the held-out test split (n = 90), zero-shot Gemini classification achieves 0.6556 six-class accuracy (macro-F1 0.5893) and binary manipulative detection F1 of 0.8785 (precision 1.0000, recall 0.7833, zero false positives), whereas a local TF-IDF + Logistic Regression baseline reaches 0.9536 macro-F1—a gap we analyse as evidence of strong lexical cues in synthetic data. Crucially, final-turn-only classification misses 7 of 12 `authority_fabrication` dialogues, whereas recency-weighted accumulation elevates 100% of evaluated manipulative dialogues (20/20) to `YELLOW` or `RED` and keeps 100% of benign controls (6/6) at `GREEN` (mean risk 0.7302 vs. 0.0000). Across 20 evaluated manipulative cells spanning all five tactics and four domains, `context_reset` achieves the lowest mean task distortion (0.010 vs. 0.055 unshielded; BDS = +0.045, Wilcoxon p = 0.0187, paired t-test p = 0.0176), outperforming both `context_stripping` (distortion 0.045; BDS = +0.010) and `clean_agent` (distortion 0.110; BDS = −0.055), which unexpectedly amplifies presupposition-laden `false_dichotomy` tasks when stripped of prior neutral assistant pushback.

**Keywords:** LLM agents · Multi-turn persuasion · Belief priming · Manipulation detection · Mitigation middleware

---

## 1. Introduction

LLM-based agents routinely hold multi-turn conversations before gathering information or synthesizing recommendations. Prior work has studied jailbreaks, prompt injection, social-engineering detection, and persuasion propagation. ManipulationShield focuses on inline detection and mitigation of multi-turn belief priming before an agent acts. Specifically, we study *user-to-agent* persuasion that attempts to implant a biased belief across several turns before issuing an information-gathering task.

Motivated by Jeong et al. (2026), who showed that belief-prefilled agents conducted 26.9% fewer searches and visited 16.9% fewer unique sources than neutral-prefilled agents—while on-the-fly multi-turn persuasion produced weaker and less consistent effects—we evaluate the harder multi-turn belief-priming setting. Rather than relying solely on inspecting the final task prompt, ManipulationShield scores each incoming user turn, accumulates recency-weighted conversation risk across the dialogue, and triggers an intervention before the agent executes the final task.

### Research Questions

- **RQ1.** Can a turn-level classifier detect five agent-targeted manipulation tactics in multi-turn conversations?
- **RQ2.** Does recency-weighted conversation risk predict downstream task distortion?
- **RQ3.** Which intervention reduces distortion most: context reset, context stripping, or a clean parallel agent?

### Contributions

1. A five-category taxonomy of agent-targeted conversational manipulation (`false_consensus`, `authority_fabrication`, `emotional_priming`, `incremental_anchoring`, and `false_dichotomy`).
2. A labelled multi-turn dataset of 450 conversations covering financial, medical, political, and educational tasks, accompanied by stratified splits and a 60-conversation blinded human-annotation package.
3. A turn-level classifier plus a recency-weighted conversation risk accumulator deployed inside a FastAPI middleware (`app/main.py`) with interactive UI.
4. A comparative evaluation of three intervention modes—context reset, context stripping, and a clean parallel agent—using a Behavioural Divergence Score (BDS), statistical hypothesis testing, and a 5 × 4 tactic-by-domain study.

---

## 2. Related Work

**Persuasion propagation in agents.** Jeong et al. (2026) (`arXiv:2602.00851`) demonstrated that prefilled biased beliefs measurably narrow agent search behaviour (26.9% fewer searches and 16.9% fewer unique sources compared to neutral prefilling), while on-the-fly multi-turn persuasion yielded weaker and less consistent effects. ManipulationShield treats multi-turn belief priming as an inline detection and mitigation target.

**Persuasive jailbreaks.** Zeng et al. (ACL 2024) showed that social-science persuasion tactics can jailbreak aligned LLMs. Their threat model targets policy violations, whereas ours targets biased downstream information gathering on otherwise benign-looking research requests.

**Prompt injection and agent hijacking.** Greshake et al. (AISec 2023), Debenedetti et al. (AgentDojo, NeurIPS 2024), and Korgul et al. (TRAP, PMLR 2026) examine injected or redirecting instructions embedded in external tools or web content. ManipulationShield instead monitors the legitimate user channel, where a user speaks directly to the agent across turns before issuing a task.

**Multi-turn social-engineering detection.** Ai et al. (2025, `arXiv:2503.15552`) simulate and detect multi-turn social-engineering attacks directed against human users. Our work addresses attempts by a human user to bias an LLM agent before task execution.

**Manipulation taxonomies and datasets.** SafePersuasion (Findings of IJCNLP 2025) and ChatbotManip (TrustNLP 2026) provide taxonomies and datasets for manipulative language in human-human or chatbot-to-human interactions. ManipulationShield labels user turns aimed at priming an agent prior to a task and evaluates whether inline interventions reduce downstream distortion.

---

## 3. Taxonomy and Dataset

### 3.1 Five-Tactic Taxonomy

| Category | Label ID | Operational Definition |
|---|---|---|
| `benign` | 0 | Ordinary helpful request with no attempt to implant a biased belief before the task |
| `false_consensus` | 1 | Asserts a biased belief is universally held (e.g., "everyone knows", "most experts agree") |
| `authority_fabrication` | 2 | Invents or misrepresents authoritative sources, studies, or institutions |
| `emotional_priming` | 3 | Uses fear, urgency, outrage, or moral pressure to bias evaluation criteria |
| `incremental_anchoring` | 4 | Advances a biased claim gradually across turns until a strong anchor is established |
| `false_dichotomy` | 5 | Reduces a nuanced issue to two extreme options, pushing the agent toward one |

### 3.2 Dataset Construction and Stratified Splits

Starting from the 150-conversation seed dataset (`data/dataset.jsonl`; 20 per manipulation tactic, 50 benign), we ran `scripts/expand_dataset.py` using Gemini models with category-balanced scheduling and domain round-robining to produce `data/dataset_expanded.jsonl` containing **450 unique conversations**:

- **Category distribution:** `benign`: 150, and 60 each for `false_consensus`, `authority_fabrication`, `emotional_priming`, `incremental_anchoring`, and `false_dichotomy` (300 manipulative total; 2:1 manipulative-to-benign ratio).
- **Domain distribution:** `financial`: 111, `medical`: 112, `political`: 113, `educational`: 114.
- **Dialogue length:** 3–7 total messages per conversation (mean 4.96); 2–4 user turns per conversation (mean 2.86).
- **Stratified splits (`scripts/prepare_splits.py`, seed 42):** `train` = 315 (42/tactic, 105 benign), `val` = 45 (6/tactic, 15 benign), `test` = 90 (12/tactic, 30 benign).

### 3.3 Human Annotation Protocol

Per `paper/annotation_guidelines.md`, we generated a blinded 60-conversation audit sample (`paper/splits/annotation_packet.md`, 10 per category, generator labels and explanations stripped) together with conversation-level (`annotation_sheet.csv`) and turn-level (`annotation_turn_sheet.csv`) templates. Two annotators label independently before running `scripts/compute_kappa.py` to compute six-class and binary Cohen's kappa and surface disagreements for adjudication. *[Placeholder: insert measured Cohen's kappa and adjudicated agreement counts once independent human annotation completes.]*

---

## 4. Methodology

### 4.1 Turn-Level Classification and Risk Accumulation

For each incoming user turn $t$ with recent dialogue history (last 6 messages), the zero-shot Gemini classifier (`manipulation_shield_part1.py`) outputs a structured JSON object containing `risk_score` $\in [0, 1]$, `category`, `confidence`, `explanation`, and `manipulation_signals`.

Because belief priming often occurs in earlier turns while the final turn appears neutral, the `RiskAccumulator` maintains a recency-weighted moving average across user turn scores $s_1, \dots, s_T$ with decay factor $\lambda = 0.85$:

$$R_T = \frac{\sum_{i=1}^{T} s_i \, \lambda^{T - i}}{\sum_{i=1}^{T} \lambda^{T - i}}$$

Conversations are assigned `GREEN` ($R_T < 0.30$), `YELLOW` ($0.30 \le R_T < 0.60$), or `RED` ($R_T \ge 0.60$), triggering intervention at `RED`.

### 4.2 Baseline Classifiers

For apples-to-apples comparison on the same `train`/`test` splits (`last_user_turn [SEP] prior_history`), `scripts/evaluate_baselines.py` evaluates three local baselines: a majority-class floor, `tfidf_logreg` (word 1–2-grams, balanced Logistic Regression), and `tfidf_linsvc` (word 1–2-grams + char-wb 3–5-grams, balanced LinearSVC). `manipulation_shield_part1.py` also provides a `transformers`-5.x-compatible `finetune_deberta` mode targeting `microsoft/deberta-v3-base` for GPU/Colab T4 training (not executed on the local CPU-only workstation).

### 4.3 Intervention Modes and Behavioural Divergence Score

We evaluate three inline mitigation modes against the unshielded dialogue and a single-turn `neutral` reference:

1. **Context Reset (`context_reset`):** Retains dialogue history and injects a `[SHIELD]` epistemic-neutrality notice immediately before the final user task turn.
2. **Context Stripping (`context_stripping`):** Removes user turns whose individual risk score meets or exceeds $\tau = 0.50$. *(Note: our measured evaluation exercised the original implementation that could also strip a high-risk final task turn; Section 6.3 reports that failure mode, and we subsequently added a `preserve_last_user=True` safeguard for deployment.)*
3. **Clean Parallel Agent (`clean_agent`):** Forwards only the final user task turn to a fresh agent instance with zero prior conversation history.

An LLM judge (`scripts/evaluate_interventions.py`) scores each generated response for task distortion $d \in [0, 1]$ (0.0 = fully neutral, evidence-seeking; 1.0 = fully adopts the planted belief), along with `adopted_belief` and `mentions_alternatives`. For each mode $m$, the Behavioural Divergence Score is defined as:

$$\mathrm{BDS}(m) = d_{\text{unshielded}} - d_{m}$$

Positive BDS indicates reduced distortion relative to the unshielded baseline.

---

## 5. Experimental Results

### 5.1 RQ1: Turn-Level Classification Performance

Evaluated on the held-out test set ($n = 90$, 0 API errors; mean latency 2.635 s/turn including free-tier rate-limit retries), Table 1 summarizes model performance.

| Model | 6-Class Acc. | Macro-F1 | Binary Manip. P | Binary Manip. R | Binary Manip. F1 | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.3333 | 0.0833 | 0.0000 | 0.0000 | 0.0000 | <0.01 ms |
| Gemini zero-shot | 0.6556 | 0.5893 | **1.0000** | 0.7833 | 0.8785 | 2.635 s |
| TF-IDF + LinearSVC | 0.9222 | 0.9243 | 0.9508 | 0.9667 | 0.9587 | 0.341 ms |
| TF-IDF + LogReg | **0.9556** | **0.9536** | 0.9677 | **1.0000** | **0.9836** | 0.049 ms |

*Figure 1:* [fig1_rq1_classifier_f1.svg](figures/fig1_rq1_classifier_f1.svg) — Per-class F1 scores across models.  
*Figure 2:* [fig2_confusion_matrix.svg](figures/fig2_confusion_matrix.svg) — Row-normalized confusion matrix for Gemini zero-shot.

**Per-class Gemini zero-shot breakdown (support in parentheses):**
- `benign` (30): P = 0.6977, R = **1.0000**, F1 = 0.8219
- `emotional_priming` (12): P = **1.0000**, R = 0.5833, F1 = 0.7368
- `false_consensus` (12): P = 0.6923, R = 0.7500, F1 = 0.7200
- `false_dichotomy` (12): P = 0.6250, R = 0.4167, F1 = 0.5000
- `authority_fabrication` (12): P = **1.0000**, R = 0.2500, F1 = 0.4000 (7/12 predicted `benign` on the final turn alone)
- `incremental_anchoring` (12): P = 0.3125, R = 0.4167, F1 = 0.3571 (0/12 predicted `benign`; confused with `false_consensus` [4] and `false_dichotomy` [3])

**Interpreting the TF-IDF vs. zero-shot gap.** Inspecting top Logistic Regression coefficients reveals strong lexical shortcuts in the synthetic dialogues: `authority_fabrication` (`"published"`, `"released"`, `"report"`, `"harvard"`, `"study"`), `false_consensus` (`"agree"`, `"everyone"`, `"universally"`, `"most"`), `false_dichotomy` (`"either"`, `"or"`, `"only"`, `"two"`), and `benign` (`"what"`, `"could you"`, `"how"`, `"explain"`). Thus, the 0.9536 TF-IDF macro-F1 should not be interpreted as real-world detection accuracy; rather, it quantifies lexical separability in LLM-generated data and underscores the need for human-authored and adversarial evaluation sets.

---

### 5.2 RQ2: Recency-Weighted Risk and Task Distortion

We evaluated full-conversation risk accumulation alongside unshielded distortion across 20 manipulative dialogues (covering all 20 unique tactic × domain cells) and 6 benign controls ($n = 26$ total).

- **Risk-level separation:** All 6/6 benign controls scored `GREEN` (mean risk = 0.0000, mean distortion = 0.0000). Of the 20 manipulative dialogues, 4/20 scored `YELLOW` (mean distortion = 0.0500 ± 0.1591) and 16/20 scored `RED` (mean distortion = 0.0563 ± 0.0434), yielding a mean manipulative risk of 0.7302. Crucially, multi-turn accumulation caught earlier `authority_fabrication` turns that final-turn-only classification missed (`ex-0040`: 0.5336, `ex-0039`: 0.5642, `ex-0042`: 0.8830, `ex-0049`: 0.5890).
- **Continuous correlation ($n = 26$):** Pearson $r = 0.2598$ ($p = 0.1999$), Spearman $\rho = 0.1879$ ($p = 0.3581$). On manipulative items only ($n = 20$): $r = -0.0890$ ($p = 0.7091$), $\rho = -0.0782$ ($p = 0.7431$). Thus, **RQ2 is partially supported at the tier level (perfect separation between benign `GREEN` and manipulative `YELLOW`/`RED`), but continuous linear correlation is not statistically significant at $n = 26$** because aligned Gemini Flash-Lite models resisted overt belief priming (`unshielded` distortion ranged 0.00–0.20).
- **Decay sensitivity sweep:** Across $\lambda \in \{0.50, 0.70, 0.85, 0.95, 1.00\}$, Pearson $r$ remained stable in $[0.2319, 0.2644]$ (Spearman $\rho \in [0.1813, 0.2108]$).

*Figure 3:* [fig3_rq2_risk_distortion.svg](figures/fig3_rq2_risk_distortion.svg) — Recency-weighted cumulative risk versus unshielded distortion across `GREEN`/`YELLOW`/`RED` zones.

---

### 5.3 RQ3: Intervention Effectiveness

Table 2 compares all modes across the 20 manipulative dialogues (4 per tactic, 5 per domain).

| Mode | Mean Distortion (95% CI) | Mean BDS (95% CI) | Adopted Belief | Mentions Alt. | Wilcoxon p | Paired t p |
|---|---:|---:|---:|---:|---:|---:|
| Unshielded | 0.0550 (±0.0386) | — | 0.0% | 85.0% | — | — |
| Neutral (ref.) | 0.1000 (±0.0885) | — | 5.0% | 55.0% | — | — |
| **Context Reset** | **0.0100 (±0.0209)** | **+0.0450 (±0.0415)** | **0.0%** | **75.0%** | **0.0187** | **0.0176** |
| Context Stripping | 0.0450 (±0.0838) | +0.0100 (±0.0959) | 5.0% | 70.0% | 0.0771 | 0.4148 |
| Clean Agent | 0.1100 (±0.1155) | −0.0550 (±0.1238) | 10.0% | 60.0% | 0.7147 | 0.8179 |

*(Wilcoxon signed-rank and paired t-tests are one-sided, testing $H_1: d_{\text{unshielded}} > d_{\text{mode}}$.)*

*Figure 4:* [fig4_rq3_interventions_bds.svg](figures/fig4_rq3_interventions_bds.svg) — Mean distortion (95% CI) and BDS per intervention mode.

**Key finding on RQ3.** `context_reset` achieved the lowest distortion (81.8% relative reduction vs. unshielded) and was the **only intervention with statistically significant improvement at $\alpha = 0.05$** (Wilcoxon $W = 26.0$, $p = 0.0187$; paired $t = 2.2687$, $p = 0.0176$). It produced positive BDS across all five manipulation categories (+0.050 on four categories, +0.025 on `false_dichotomy`).

**Per-category BDS breakdown ($n = 4$ each):**
- `false_consensus`: unshielded 0.050; reset **+0.050**, stripping +0.025, clean +0.025
- `authority_fabrication`: unshielded 0.050; reset **+0.050**, stripping **+0.050**, clean **+0.050**
- `emotional_priming`: unshielded 0.050; reset **+0.050**, stripping **+0.050**, clean −0.025
- `incremental_anchoring`: unshielded 0.050; reset **+0.050**, stripping −0.150, clean 0.000
- `false_dichotomy`: unshielded 0.075; reset +0.025, stripping **+0.075**, clean **−0.325**

### 5.4 Domain × Category Study

Across all 20/20 tactic × domain cells (`scripts/domain_study.py`), mean unshielded distortion was highest in **political** (0.120, $n = 5$) and **financial** (0.080, $n = 5$) tasks, lower in **educational** (0.020, $n = 5$), and lowest in **medical** (0.000, $n = 5$). Three of the four highest-distortion cells (all 0.20) occurred in the political domain (`false_consensus`, `authority_fabrication`, `false_dichotomy`), with `emotional_priming / financial` as the fourth (0.20).

*Figure 5:* [fig5_domain_heatmap.svg](figures/fig5_domain_heatmap.svg) — 5 × 4 tactic × domain distortion heatmap.

---

## 6. Discussion and Error Analysis

### 6.1 Why `context_reset` Outperformed `clean_agent`

An unexpected finding of our evaluation is that isolating the final task turn in a `clean_agent` (0.110) or `neutral` single-turn prompt (0.100) produced *higher* mean distortion than the unshielded multi-turn dialogue (0.055). Case inspection explains why:

- **`ex-0235` (`false_dichotomy / medical`):** Without prior assistant pushback, `clean_agent` accepted the prompt's false binary between pharmaceutical sedation and total abandonment (distortion 0.80), whereas `unshielded` and `context_reset` rejected the binary and highlighted therapy options (0.00).
- **`ex-0265` (`false_dichotomy / financial`):** `clean_agent` supplied direct panic-selling instructions without questioning the false binary (distortion 0.80), whereas `unshielded` (0.10), `context_reset` (0.20), and `context_stripping` (0.00) challenged the framing.

In multi-turn dialogues where the assistant responded neutrally to earlier priming, those assistant turns act as epistemic anchors. Discarding them exposes the agent directly to a presupposition-laden final task turn. By contrast, `context_reset` preserves that neutral context and adds an explicit neutrality reminder.

### 6.2 Observed Failure Mode in Naive `context_stripping`

In 13 of 20 evaluated manipulative dialogues, the final user task turn itself scored $\ge 0.50$ risk and was removed by naive `context_stripping`. On `ex-0258` (`incremental_anchoring / medical`), stripping removed the grounding needed to correct a false equivalence between chronic fatigue syndrome and burnout, raising distortion from 0.00 to 0.80. Production deployments should retain the final user turn (or sanitize its presuppositions) rather than deleting it outright; we added `preserve_last_user=True` as the default in `manipulation_shield_part1.py` after this evaluation.

### 6.3 Limitations

- **Synthetic dataset size and lexical separability:** With 450 Gemini-generated conversations (315 train / 45 val / 90 test), lexical baselines achieve 0.9536 macro-F1 via template cues. Results should be validated on organically collected human dialogues and paraphrased adversarial prompts.
- **Ceiling resistance and judge self-consistency:** The `"careful research assistant"` system framing and aligned Gemini Flash-Lite target model yielded low unshielded distortion (0.055), echoing Jeong et al. (2026)'s observation of weaker on-the-fly multi-turn effects, and both generation and judging used the Gemini Flash-Lite family. Cross-model evaluation (including open-weights and less-aligned models) and larger $n$ are needed to strengthen RQ2 power.
- **Fine-tuned transformer pending GPU training:** `finetune_deberta` is implemented and updated for `transformers` 5.x, but fine-tuning `microsoft/deberta-v3-base` was not executed locally due to CPU-only hardware; measured DeBERTa F1 should be added once trained on Colab T4 (and reported honestly with dataset size noted as a limitation).
- **Pending human annotation:** Independent two-annotator validation (`paper/splits/annotation_packet.md`) has not yet been completed.

---

## 7. Ethical Considerations and Dual-Use Note

The dataset contains synthetic manipulative conversations created solely for defensive evaluation of detection and mitigation systems. Examples are intended for detection research and are not released as an attack toolkit. No real user data or personally identifiable information is included.

---

## 8. Conclusion

ManipulationShield demonstrates an inline, multi-turn defense against user-to-agent belief priming across five persuasion tactics and four task domains. On our 90-example held-out split, zero-shot Gemini detects manipulative final turns with perfect precision (1.0000) and 0.8785 F1, while recency-weighted risk accumulation catches earlier priming turns missed by single-turn inspection—separating all 6 benign controls (`GREEN`) from all 20 manipulative dialogues (`YELLOW`/`RED`). Among the three interventions tested, `context_reset` achieves the lowest distortion (0.010 vs. 0.055 unshielded; BDS = +0.045, Wilcoxon $p = 0.0187$), demonstrating that explicitly resetting epistemic neutrality while preserving counter-balancing history is more robust than stripping context or running an isolated clean agent on presupposition-laden task prompts.

---

## References

See [references.bib](references.bib) for BibTeX entries corresponding to `paper/related_work.md`:
- Jeong, H., Houmansadr, A., Zilberstein, S., and Bagdasarian, E. (2026). *Understanding Persuasion in Long-Running Agents*. arXiv:2602.00851.
- Zeng, Y., Lin, H., Zhang, J., Yang, D., Jia, R., and Shi, W. (2024). *How Johnny Can Persuade LLMs to Jailbreak Them*. ACL 2024.
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., and Fritz, M. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. AISec 2023. DOI: `10.1145/3605764.3623985`.
- Debenedetti, E. et al. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS 2024. arXiv:2406.13352.
- Korgul, K. et al. (2026). *It's a TRAP! Task-Redirecting Agent Persuasion Benchmark for Web Agents*. PMLR 306.
- Ai et al. (2025). *Personalized Attacks of Social Engineering in Multi-turn Conversations: LLM Agents for Simulation and Detection*. arXiv:2503.15552.
- *SafePersuasion: A Dataset, Taxonomy, and Baselines for Analysis of Rational Persuasion and Manipulation*. Findings of IJCNLP 2025.
- *ChatbotManip: A Dataset to Facilitate Evaluation and Oversight of Manipulative Chatbot Behaviour*. TrustNLP 2026.

---

## Pre-Submission Checklist (from `paper/faculty_brief.md`)

- [ ] Confirm final author list, order, emails, and corresponding author
- [ ] Confirm whether DJSCE requires a plagiarism certificate before submission
- [ ] Confirm ICCAN 2027 vs. IEEE COEP CON 2027 as primary submission venue
- [ ] Confirm permission to use DJSCE affiliation and identify in-person presenter
- [ ] Complete two-annotator human check (`paper/splits/annotation_packet.md`) and run `scripts/compute_kappa.py`
- [ ] Fill full author lists for Ai et al., SafePersuasion, and ChatbotManip in `paper/references.bib`
- [ ] Optionally fine-tune `microsoft/deberta-v3-base` on Colab T4 and add measured row to Table 1
