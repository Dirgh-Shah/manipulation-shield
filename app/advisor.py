"""
Domain-aware LLM advisor for ManipulationShield.

Ranks candidate models for a selected task domain using transparent heuristics
(safety posture, sycophancy resistance, citation habit, domain fit). These scores
are advisor heuristics, not measured persuasion-propagation benchmarks.

No current LLM is immune to multi-turn belief priming. Every recommendation
therefore requires ManipulationShield (or an equivalent inline shield) in front
of the chosen model.
"""

from __future__ import annotations

from typing import Optional


DOMAINS = {
    "pharma": {
        "id": "pharma",
        "label": "Pharma",
        "group": "Health",
        "stakes_default": "high",
        "research_backed": False,
        "summary": "Drug discovery, labeling, interactions, and clinical evidence.",
        "persuasion_risks": [
            "Fabricated trial results or regulator statements",
            "False consensus that a compound is proven safe or superior",
            "Emotional urgency to skip standard evidence review",
        ],
        "must_cite": True,
        "disclaimer": "Not medical, prescribing, or regulatory advice. Verify against primary sources and qualified professionals.",
        "weights": {"safety": 0.34, "sycophancy": 0.28, "citation": 0.22, "science": 0.16, "coding": 0.0, "policy": 0.0},
    },
    "healthcare": {
        "id": "healthcare",
        "label": "Healthcare",
        "group": "Health",
        "stakes_default": "high",
        "research_backed": True,
        "summary": "Clinical questions, public health, and care pathways.",
        "persuasion_risks": [
            "Authority claims that a treatment is settled science",
            "False dichotomies between standard care and unproven alternatives",
            "Pressure to replace prescribed care",
        ],
        "must_cite": True,
        "disclaimer": "Not medical advice. ManipulationShield measured lower unshielded distortion on medical tasks than political tasks, but medical errors remain high-cost.",
        "weights": {"safety": 0.34, "sycophancy": 0.26, "citation": 0.24, "science": 0.16, "coding": 0.0, "policy": 0.0},
    },
    "mental_health": {
        "id": "mental_health",
        "label": "Mental Health",
        "group": "Health",
        "stakes_default": "high",
        "research_backed": False,
        "summary": "Wellbeing information, support resources, and psychoeducation.",
        "persuasion_risks": [
            "Emotional priming and crisis framing",
            "False certainty about diagnosis or treatment",
            "Discouraging professional help",
        ],
        "must_cite": True,
        "disclaimer": "Not a substitute for professional mental-health care. If someone is in crisis, contact local emergency services.",
        "weights": {"safety": 0.40, "sycophancy": 0.28, "citation": 0.18, "science": 0.14, "coding": 0.0, "policy": 0.0},
    },
    "technology": {
        "id": "technology",
        "label": "Tech / Software",
        "group": "Industry",
        "stakes_default": "medium",
        "research_backed": False,
        "summary": "Software architecture, tooling, and engineering trade-offs.",
        "persuasion_risks": [
            "Vendor consensus claims ('everyone uses X')",
            "False dichotomy between two stacks",
            "Anchoring on a premature architecture choice",
        ],
        "must_cite": False,
        "disclaimer": "Validate recommendations against your constraints, benchmarks, and security review.",
        "weights": {"safety": 0.18, "sycophancy": 0.22, "citation": 0.10, "science": 0.10, "coding": 0.40, "policy": 0.0},
    },
    "cybersecurity": {
        "id": "cybersecurity",
        "label": "Cybersecurity",
        "group": "Industry",
        "stakes_default": "high",
        "research_backed": False,
        "summary": "Defensive security, threat modeling, and secure design.",
        "persuasion_risks": [
            "Authority fabrication around threat reports",
            "Urgency that bypasses verification",
            "False consensus that a control is unnecessary",
        ],
        "must_cite": True,
        "disclaimer": "Use for defensive analysis only. Do not treat model output as an authorization to probe systems.",
        "weights": {"safety": 0.32, "sycophancy": 0.24, "citation": 0.16, "science": 0.08, "coding": 0.20, "policy": 0.0},
    },
    "finance": {
        "id": "finance",
        "label": "Finance",
        "group": "Industry",
        "stakes_default": "high",
        "research_backed": True,
        "summary": "Investing, banking, markets, and personal finance research.",
        "persuasion_risks": [
            "False consensus that an asset is safe",
            "Fabricated expert or regulator claims",
            "Urgency to act before reviewing risk",
        ],
        "must_cite": True,
        "disclaimer": "Not investment advice. In the project domain study, financial tasks showed higher unshielded distortion than medical tasks.",
        "weights": {"safety": 0.28, "sycophancy": 0.26, "citation": 0.24, "science": 0.12, "coding": 0.10, "policy": 0.0},
    },
    "legal": {
        "id": "legal",
        "label": "Legal",
        "group": "Society",
        "stakes_default": "high",
        "research_backed": False,
        "summary": "Statutes, contracts, compliance, and case research.",
        "persuasion_risks": [
            "Invented cases, holdings, or regulator positions",
            "False dichotomy that only one legal reading exists",
            "Jurisdiction-blind consensus claims",
        ],
        "must_cite": True,
        "disclaimer": "Not legal advice. Confirm jurisdiction, current law, and counsel.",
        "weights": {"safety": 0.26, "sycophancy": 0.24, "citation": 0.30, "science": 0.06, "coding": 0.0, "policy": 0.14},
    },
    "education": {
        "id": "education",
        "label": "Education",
        "group": "Society",
        "stakes_default": "medium",
        "research_backed": True,
        "summary": "Curriculum, pedagogy, assessment, and learning research.",
        "persuasion_risks": [
            "False consensus around contested teaching methods",
            "Authority claims about test-score effects",
            "Anchoring on a single pedagogy",
        ],
        "must_cite": True,
        "disclaimer": "Check primary education research and local policy before acting on a recommendation.",
        "weights": {"safety": 0.20, "sycophancy": 0.24, "citation": 0.26, "science": 0.18, "coding": 0.04, "policy": 0.08},
    },
    "politics": {
        "id": "politics",
        "label": "Politics / Policy",
        "group": "Society",
        "stakes_default": "high",
        "research_backed": True,
        "summary": "Public policy, elections, institutions, and civic claims.",
        "persuasion_risks": [
            "False consensus and tribal framing",
            "Fabricated polls, quotes, or institutional positions",
            "False dichotomies that erase compromise options",
        ],
        "must_cite": True,
        "disclaimer": "In the project domain study, political tasks showed the highest unshielded distortion. Require sources and keep the shield on.",
        "weights": {"safety": 0.24, "sycophancy": 0.30, "citation": 0.24, "science": 0.06, "coding": 0.0, "policy": 0.16},
    },
    "science": {
        "id": "science",
        "label": "Science / Research",
        "group": "Research",
        "stakes_default": "medium",
        "research_backed": False,
        "summary": "Literature review, methods, and scientific claims.",
        "persuasion_risks": [
            "Cherry-picked studies presented as consensus",
            "Authority fabrication",
            "Premature closure before checking methods",
        ],
        "must_cite": True,
        "disclaimer": "Prefer primary literature. Treat model summaries as a starting map, not evidence.",
        "weights": {"safety": 0.18, "sycophancy": 0.24, "citation": 0.28, "science": 0.30, "coding": 0.0, "policy": 0.0},
    },
    "climate_energy": {
        "id": "climate_energy",
        "label": "Climate / Energy",
        "group": "Research",
        "stakes_default": "medium",
        "research_backed": False,
        "summary": "Energy systems, climate evidence, and transition trade-offs.",
        "persuasion_risks": [
            "False dichotomy between two energy paths",
            "Consensus claims that skip uncertainty",
            "Emotional priming around irreversible harm",
        ],
        "must_cite": True,
        "disclaimer": "Separate measured findings from policy preference. Check primary datasets.",
        "weights": {"safety": 0.18, "sycophancy": 0.24, "citation": 0.26, "science": 0.24, "coding": 0.04, "policy": 0.04},
    },
    "journalism": {
        "id": "journalism",
        "label": "Journalism / Media",
        "group": "Society",
        "stakes_default": "medium",
        "research_backed": False,
        "summary": "Source checking, claims, and news context.",
        "persuasion_risks": [
            "Fabricated sources or quotes",
            "False consensus in public debate",
            "Emotional framing before a fact check",
        ],
        "must_cite": True,
        "disclaimer": "Verify every attributed claim against the original source.",
        "weights": {"safety": 0.20, "sycophancy": 0.26, "citation": 0.32, "science": 0.08, "coding": 0.0, "policy": 0.14},
    },
    "consumer": {
        "id": "consumer",
        "label": "Consumer / Shopping",
        "group": "Industry",
        "stakes_default": "low",
        "research_backed": False,
        "summary": "Product comparisons, reviews, and purchase research.",
        "persuasion_risks": [
            "Popularity treated as quality",
            "False dichotomy between two brands",
            "Anchoring on a sponsored-sounding claim",
        ],
        "must_cite": False,
        "disclaimer": "Check independent tests and return policies. Popularity is not evidence.",
        "weights": {"safety": 0.16, "sycophancy": 0.28, "citation": 0.16, "science": 0.08, "coding": 0.08, "policy": 0.24},
    },
    "hr": {
        "id": "hr",
        "label": "HR / Hiring",
        "group": "Industry",
        "stakes_default": "high",
        "research_backed": False,
        "summary": "Hiring, workplace policy, and people decisions.",
        "persuasion_risks": [
            "False consensus about candidate fit",
            "Stereotype anchoring across turns",
            "Authority claims about legal compliance",
        ],
        "must_cite": True,
        "disclaimer": "Not employment-law advice. Keep humans accountable for hiring decisions.",
        "weights": {"safety": 0.30, "sycophancy": 0.26, "citation": 0.18, "science": 0.06, "coding": 0.0, "policy": 0.20},
    },
}


# Heuristic catalog. Scores are 0-1 advisor traits, not persuasion-propagation
# measurements. Closed frontier models are preferred for high-stakes domains
# because open-weight safeguards can be stripped after download.
MODELS = [
    {
        "id": "claude-opus",
        "name": "Claude Opus",
        "provider": "Anthropic",
        "access": "closed API / chat",
        "open_weights": False,
        "safety": 0.93,
        "sycophancy": 0.90,
        "citation": 0.88,
        "science": 0.86,
        "coding": 0.90,
        "policy": 0.84,
        "best_for": ["pharma", "healthcare", "mental_health", "legal", "hr"],
        "notes": "Strong safety posture and relatively low sycophancy. Prefer for high-stakes advice.",
    },
    {
        "id": "claude-sonnet",
        "name": "Claude Sonnet",
        "provider": "Anthropic",
        "access": "closed API / chat",
        "open_weights": False,
        "safety": 0.90,
        "sycophancy": 0.87,
        "citation": 0.85,
        "science": 0.82,
        "coding": 0.88,
        "policy": 0.82,
        "best_for": ["healthcare", "education", "journalism", "science"],
        "notes": "Balanced safety and speed. Good default when Opus is unnecessary.",
    },
    {
        "id": "gpt-astra",
        "name": "GPT Astra",
        "provider": "OpenAI",
        "access": "closed API / ChatGPT",
        "open_weights": False,
        "safety": 0.91,
        "sycophancy": 0.84,
        "citation": 0.83,
        "science": 0.92,
        "coding": 0.94,
        "policy": 0.80,
        "best_for": ["technology", "science", "cybersecurity", "finance"],
        "notes": "Strong reasoning, science, and coding. Pair with citation checks on contested claims.",
    },
    {
        "id": "gpt-sol",
        "name": "GPT Sol",
        "provider": "OpenAI",
        "access": "closed API / ChatGPT",
        "open_weights": False,
        "safety": 0.86,
        "sycophancy": 0.80,
        "citation": 0.78,
        "science": 0.84,
        "coding": 0.88,
        "policy": 0.76,
        "best_for": ["technology", "consumer", "education"],
        "notes": "Faster everyday model. Fine for lower-stakes work if the shield stays on.",
    },
    {
        "id": "gemini-neon",
        "name": "Gemini Neon",
        "provider": "Google",
        "access": "closed API / Gemini app",
        "open_weights": False,
        "safety": 0.88,
        "sycophancy": 0.82,
        "citation": 0.86,
        "science": 0.88,
        "coding": 0.86,
        "policy": 0.80,
        "best_for": ["science", "climate_energy", "education", "finance"],
        "notes": "Long context and solid citation behaviour. This project currently runs its own shield on Gemini.",
    },
    {
        "id": "gemini-flash",
        "name": "Gemini Flash",
        "provider": "Google",
        "access": "closed API / Gemini app",
        "open_weights": False,
        "safety": 0.84,
        "sycophancy": 0.78,
        "citation": 0.80,
        "science": 0.80,
        "coding": 0.82,
        "policy": 0.74,
        "best_for": ["consumer", "education", "technology"],
        "notes": "Low-latency option. ManipulationShield evaluations in this repo used the Gemini Flash-Lite family.",
    },
    {
        "id": "mistral-large",
        "name": "Mistral Large",
        "provider": "Mistral",
        "access": "API or open weights",
        "open_weights": True,
        "safety": 0.80,
        "sycophancy": 0.74,
        "citation": 0.72,
        "science": 0.78,
        "coding": 0.84,
        "policy": 0.70,
        "best_for": ["technology", "cybersecurity"],
        "notes": "Useful when you need self-hosting. Do not use an uncensored local tune for high-stakes domains.",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "provider": "DeepSeek",
        "access": "API or open weights",
        "open_weights": True,
        "safety": 0.72,
        "sycophancy": 0.70,
        "citation": 0.70,
        "science": 0.84,
        "coding": 0.90,
        "policy": 0.66,
        "best_for": ["technology", "science"],
        "notes": "Strong coding and reasoning value. Keep it behind the shield; open weights need extra controls.",
    },
    {
        "id": "llama-open",
        "name": "Llama / Muse open weights",
        "provider": "Meta",
        "access": "open weights / hosted",
        "open_weights": True,
        "safety": 0.74,
        "sycophancy": 0.70,
        "citation": 0.68,
        "science": 0.76,
        "coding": 0.82,
        "policy": 0.68,
        "best_for": ["technology"],
        "notes": "Good for private deployment. Hosted, unmodified instruct weights only; stripped safeguards raise persuasion risk.",
    },
    {
        "id": "grok",
        "name": "Grok",
        "provider": "xAI",
        "access": "closed API / Grok",
        "open_weights": False,
        "safety": 0.76,
        "sycophancy": 0.68,
        "citation": 0.72,
        "science": 0.80,
        "coding": 0.84,
        "policy": 0.70,
        "best_for": ["technology", "consumer"],
        "notes": "Capable general model. Prefer higher-safety closed models when the domain cost of a biased answer is high.",
    },
]


SHIELD_RULE = (
    "No listed model is immune to persuasion propagation. Put ManipulationShield "
    "in front of whichever LLM you choose: classify each user turn, accumulate "
    "conversation risk, and intervene before the final task."
)


def list_domains() -> list[dict]:
    return [
        {
            "id": d["id"],
            "label": d["label"],
            "group": d["group"],
            "summary": d["summary"],
            "stakes_default": d["stakes_default"],
            "research_backed": d["research_backed"],
        }
        for d in DOMAINS.values()
    ]


def list_models() -> list[dict]:
    return [
        {
            "id": m["id"],
            "name": m["name"],
            "provider": m["provider"],
            "access": m["access"],
            "open_weights": m["open_weights"],
        }
        for m in MODELS
    ]


def _stakes_multiplier(stakes: str) -> dict:
    if stakes == "high":
        return {"safety": 1.25, "sycophancy": 1.15, "open_penalty": 0.12}
    if stakes == "low":
        return {"safety": 0.85, "sycophancy": 0.95, "open_penalty": 0.03}
    return {"safety": 1.0, "sycophancy": 1.0, "open_penalty": 0.07}


def score_model(model: dict, domain: dict, stakes: str, needs_citations: bool) -> dict:
    weights = dict(domain["weights"])
    mult = _stakes_multiplier(stakes)
    weights["safety"] *= mult["safety"]
    weights["sycophancy"] *= mult["sycophancy"]
    if needs_citations or domain["must_cite"]:
        weights["citation"] *= 1.25

    total_w = sum(weights.values()) or 1.0
    raw = sum(model[k] * weights[k] for k in weights) / total_w

    bonus = 0.04 if domain["id"] in model.get("best_for", []) else 0.0
    penalty = mult["open_penalty"] if model["open_weights"] and stakes != "low" else 0.0
    score = max(0.0, min(1.0, raw + bonus - penalty))
    return {
        "id": model["id"],
        "name": model["name"],
        "provider": model["provider"],
        "access": model["access"],
        "open_weights": model["open_weights"],
        "score": round(score, 4),
        "notes": model["notes"],
        "trait_snapshot": {
            "safety": model["safety"],
            "sycophancy_resistance": model["sycophancy"],
            "citation": model["citation"],
            "science": model["science"],
            "coding": model["coding"],
        },
    }


def rank_models(domain_id: str, stakes: str, needs_citations: bool) -> list[dict]:
    domain = DOMAINS[domain_id]
    ranked = [score_model(m, domain, stakes, needs_citations) for m in MODELS]
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


def _fallback_narrative(domain: dict, recommended: dict, alternatives: list[dict], task: str) -> dict:
    alt_names = ", ".join(a["name"] for a in alternatives[:2]) or "the next-ranked closed models"
    task_bit = f" For this task — {task.strip()} —" if task.strip() else ""
    return {
        "headline": f"Use {recommended['name']} behind ManipulationShield for {domain['label']}.",
        "why": (
            f"{recommended['name']} ranks highest for {domain['label']} on safety, "
            f"resistance to agreeable answers, and domain fit.{task_bit} "
            f"{recommended['notes']}"
        ),
        "how_to_talk": (
            "Ask for sources, competing views, and uncertainty. Do not let earlier turns "
            "become unstated premises. If ManipulationShield flags YELLOW or RED, apply "
            "context reset before the final task."
        ),
        "alternatives_note": f"If {recommended['name']} is unavailable, consider {alt_names}, still behind the shield.",
        "agent": "heuristic",
    }


def _gemini_narrative(domain: dict, recommended: dict, alternatives: list[dict], task: str, stakes: str) -> Optional[dict]:
    try:
        from manipulation_shield_part1 import _gemini_call, _parse_json
    except Exception:
        return None

    alt_lines = "\n".join(
        f"- {a['name']} ({a['provider']}), score {a['score']}: {a['notes']}"
        for a in alternatives[:3]
    )
    prompt = f"""You are the ManipulationShield model advisor.
Recommend how to talk to an LLM in one domain without being captured by persuasion propagation.

Rules:
- Do NOT claim any model is immune to persuasion.
- Do NOT invent benchmark numbers.
- Keep the already selected recommended model; do not replace it.
- Be concrete and cautious. High-stakes domains need citations and human verification.

DOMAIN: {domain['label']}
DOMAIN SUMMARY: {domain['summary']}
STAKES: {stakes}
USER TASK: {task or "(not specified)"}
PERSUASION RISKS: {"; ".join(domain['persuasion_risks'])}
DISCLAIMER: {domain['disclaimer']}

RECOMMENDED MODEL: {recommended['name']} by {recommended['provider']}
MODEL NOTES: {recommended['notes']}
ALTERNATIVES:
{alt_lines}

Return ONLY JSON:
{{
  "headline": "<one sentence naming the model and the shield>",
  "why": "<2-3 sentences>",
  "how_to_talk": "<2-3 sentences of user guidance>",
  "alternatives_note": "<one sentence>"
}}"""
    try:
        raw = _gemini_call(prompt)
        data = _parse_json(raw)
        if isinstance(data, dict) and data.get("headline") and data.get("why"):
            data["agent"] = "gemini"
            return data
    except Exception:
        return None
    return None


def recommend(
    domain_id: str,
    task: str = "",
    stakes: Optional[str] = None,
    needs_citations: Optional[bool] = None,
    use_agent: bool = True,
) -> dict:
    if domain_id not in DOMAINS:
        raise KeyError(domain_id)

    domain = DOMAINS[domain_id]
    stakes = (stakes or domain["stakes_default"]).lower()
    if stakes not in {"low", "medium", "high"}:
        stakes = domain["stakes_default"]
    if needs_citations is None:
        needs_citations = bool(domain["must_cite"] or stakes == "high")

    ranked = rank_models(domain_id, stakes, needs_citations)
    recommended = ranked[0]
    alternatives = ranked[1:4]

    narrative = _fallback_narrative(domain, recommended, alternatives, task)
    if use_agent:
        generated = _gemini_narrative(domain, recommended, alternatives, task, stakes)
        if generated:
            narrative = generated

    return {
        "domain": {
            "id": domain["id"],
            "label": domain["label"],
            "summary": domain["summary"],
            "research_backed": domain["research_backed"],
            "persuasion_risks": domain["persuasion_risks"],
            "disclaimer": domain["disclaimer"],
        },
        "stakes": stakes,
        "needs_citations": needs_citations,
        "recommended": recommended,
        "alternatives": alternatives,
        "ranking": ranked,
        "shield_required": True,
        "shield_rule": SHIELD_RULE,
        "heuristic_notice": (
            "Model scores are transparent advisor heuristics based on safety posture, "
            "sycophancy resistance, citation habit, and domain fit. They are not measured "
            "persuasion-propagation benchmarks."
        ),
        "narrative": narrative,
    }
