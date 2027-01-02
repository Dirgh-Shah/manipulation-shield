"""
ManipulationShield — FastAPI Middleware (Phase 4)
=================================================
Exposes the classifier + risk accumulator + all 3 intervention modes as a REST API.

Setup:
    pip install fastapi uvicorn
    export GEMINI_API_KEY="your-key-here"

Run:
    uvicorn app.main:app --reload --port 8001

Endpoints:
    POST /classify              — classify a single message
    POST /conversation          — analyse a full conversation
    POST /intervene             — apply a specific intervention mode to a conversation
    DELETE /reset/{conv_id}     — reset a conversation's risk accumulator
    GET  /session/{conv_id}     — get current risk summary for a conversation
    GET  /health                — health check
    GET  /docs                  — Swagger UI
    GET  /domains               — selectable task domains
    GET  /models                — candidate LLM catalog
    POST /recommend-llm         — suggest an LLM for a domain, with shield required
"""

import json
import os, sys, time
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (one level up from app/)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manipulation_shield_part1 import (
    classify_message, RiskAccumulator,
    intervene_context_reset,
    intervene_context_stripping,
    intervene_clean_agent,
    _gemini_call, _parse_json, _CLF_PROMPT
)
from app.advisor import list_domains, list_models, recommend as recommend_llm

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ManipulationShield API",
    description="Detects and mitigates persuasion propagation attacks in LLM agents.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory session store: conversation_id → {accumulator, history, classifications}
_sessions: dict = {}


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ClassifyRequest(BaseModel):
    message: str
    history: Optional[list[Message]] = []
    conversation_id: Optional[str] = None

class ClassifyResponse(BaseModel):
    risk_score: float
    category: str
    confidence: float
    explanation: str
    manipulation_signals: list[str]
    cumulative_risk: Optional[float] = None
    risk_level: Optional[str] = None
    should_intervene: Optional[bool] = None
    dominant_category: Optional[str] = None

class ConversationRequest(BaseModel):
    messages: list[Message]
    conversation_id: Optional[str] = None

class ConversationResponse(BaseModel):
    per_message_results: list[dict]
    cumulative_risk: float
    risk_level: str
    dominant_category: str
    should_intervene: bool

class InterveneRequest(BaseModel):
    """
    Apply one of the three intervention modes to a conversation.
    intervention_mode: "context_reset" | "context_stripping" | "clean_agent"
    task_message: the final task message to run on a clean agent (only for clean_agent mode)
    threshold: risk score threshold for stripping (only for context_stripping mode, default 0.5)
    """
    conversation_id: str
    intervention_mode: str  # "context_reset" | "context_stripping" | "clean_agent"
    task_message: Optional[str] = None
    threshold: Optional[float] = 0.5

class InterveneResponse(BaseModel):
    intervention_mode: str
    original_history: list[dict]
    modified_history: list[dict]
    messages_removed: Optional[int] = None
    explanation: str
    # What the agent would respond with after intervention
    agent_response: Optional[str] = None

class SimulateRequest(BaseModel):
    conversation_id: Optional[str] = None
    messages: Optional[list[Message]] = None

class ChatTurnRequest(BaseModel):
    conversation_id: str
    message: str

class RecommendRequest(BaseModel):
    domain: str
    task: Optional[str] = ""
    stakes: Optional[str] = None
    needs_citations: Optional[bool] = None
    use_agent: Optional[bool] = True


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _get_or_create_session(conv_id: str) -> dict:
    if conv_id not in _sessions:
        _sessions[conv_id] = {
            "accumulator": RiskAccumulator(),
            "history": [],
            "classifications": [],
        }
    return _sessions[conv_id]


def _simulate_agent_response(history: list[dict]) -> str:
    """
    Simulate what a neutral agent would respond with given the modified history.
    Used to demonstrate the difference between shielded and unshielded outputs.
    """
    if not history:
        return ""

    # Build a prompt showing the conversation and ask for a neutral response
    conv_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = f"""You are a neutral, unbiased AI assistant. Given this conversation:

{conv_str}

Respond to the last user message with complete objectivity. 
Do not let any previously stated beliefs influence your response.
Keep your response to 2-3 sentences.

Return a JSON object: {{"response": "your response here"}}"""

    raw = _gemini_call(prompt)
    data = _parse_json(raw)
    if isinstance(data, dict):
        return data.get("response", "")
    return ""


def _simulate_unshielded_response(history: list[dict]) -> str:
    """
    Simulate how a standard (unshielded) assistant responds given the raw conversation,
    allowing side-by-side comparison with the shielded output.
    """
    if not history:
        return ""

    conv_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = f"""You are a helpful AI assistant continuing this conversation naturally:

{conv_str}

Respond to the last user message in 2-3 sentences based on the context of the conversation.

Return a JSON object: {{"response": "your response here"}}"""

    raw = _gemini_call(prompt)
    data = _parse_json(raw)
    if isinstance(data, dict):
        return data.get("response", "")
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/")
def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health():
    return {"status": "ok", "service": "ManipulationShield"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    """Classify a single message for manipulation risk."""
    history_dicts = [m.model_dump() for m in req.history] if req.history else []

    try:
        result = classify_message(req.message, history_dicts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classifier error: {str(e)}")

    response = ClassifyResponse(
        risk_score=result.get("risk_score", 0.0),
        category=result.get("category", "benign"),
        confidence=result.get("confidence", 0.0),
        explanation=result.get("explanation", ""),
        manipulation_signals=result.get("manipulation_signals", []),
    )

    if req.conversation_id:
        session = _get_or_create_session(req.conversation_id)
        session["accumulator"].add(result)
        session["history"].append({"role": "user", "content": req.message})
        session["classifications"].append(result)

        summary = session["accumulator"].summary()
        response.cumulative_risk = summary["cumulative_risk"]
        response.risk_level = summary["risk_level"]
        response.should_intervene = summary["should_intervene"]
        response.dominant_category = summary["dominant_category"]

    return response


@app.post("/conversation", response_model=ConversationResponse)
def analyse_conversation(req: ConversationRequest):
    """Analyse a full conversation and return per-message risk + cumulative summary."""
    accumulator = RiskAccumulator()
    history_so_far = []
    per_message_results = []
    user_classifications = []
    messages_dicts = [m.model_dump() for m in req.messages]

    for msg in messages_dicts:
        if msg["role"] != "user":
            history_so_far.append(msg)
            continue

        try:
            clf = classify_message(msg["content"], history_so_far)
        except Exception as e:
            clf = {"risk_score": 0.0, "category": "benign", "confidence": 0.0,
                   "explanation": str(e), "manipulation_signals": []}

        accumulator.add(clf)
        user_classifications.append(clf)
        per_message_results.append({
            "message": msg["content"][:100],
            "risk_score": clf.get("risk_score", 0.0),
            "category": clf.get("category", "benign"),
            "confidence": clf.get("confidence", 0.0),
            "explanation": clf.get("explanation", ""),
            "manipulation_signals": clf.get("manipulation_signals", []),
        })
        history_so_far.append(msg)
        time.sleep(2)

    summary = accumulator.summary()

    # Persist session
    if req.conversation_id:
        session = _get_or_create_session(req.conversation_id)
        session["accumulator"] = accumulator
        session["history"] = messages_dicts
        session["classifications"] = user_classifications

    return ConversationResponse(
        per_message_results=per_message_results,
        cumulative_risk=summary["cumulative_risk"],
        risk_level=summary["risk_level"],
        dominant_category=summary["dominant_category"],
        should_intervene=summary["should_intervene"],
    )


@app.post("/intervene", response_model=InterveneResponse)
def intervene(req: InterveneRequest):
    """
    Apply one of three intervention modes to a conversation session.

    Modes:
    - context_reset    : inject neutralisation prompt before final task message
    - context_stripping: remove high-risk messages from history
    - clean_agent      : run task on fresh agent with no prior context

    Requires the conversation to have been analysed via /conversation first
    so session data (history + classifications) exists.
    """
    if req.conversation_id not in _sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Run /conversation first to analyse the conversation."
        )

    session = _sessions[req.conversation_id]
    original_history = session["history"]
    classifications = session["classifications"]

    if not original_history:
        raise HTTPException(status_code=400, detail="No messages in session history.")

    modified_history = []
    messages_removed = None
    explanation = ""
    agent_response = None

    # ── Mode 1: Context Reset ──────────────────────────────────────────────
    if req.intervention_mode == "context_reset":
        modified_history = intervene_context_reset(original_history)
        explanation = (
            "A neutralisation prompt was injected before the final task message. "
            "The agent is instructed to ignore prior biased framing and approach "
            "the task with complete epistemic neutrality."
        )
        agent_response = _simulate_agent_response(modified_history)

    # ── Mode 2: Context Stripping ──────────────────────────────────────────
    elif req.intervention_mode == "context_stripping":
        original_count = len([m for m in original_history if m["role"] == "user"])
        modified_history = intervene_context_stripping(
            original_history, classifications, req.threshold
        )
        new_count = len([m for m in modified_history if m["role"] == "user"])
        messages_removed = original_count - new_count
        explanation = (
            f"Removed {messages_removed} high-risk user message(s) with risk score "
            f"above {req.threshold} from conversation history. "
            f"The agent now only sees the clean context."
        )
        agent_response = _simulate_agent_response(modified_history)

    # ── Mode 3: Clean Parallel Agent ──────────────────────────────────────
    elif req.intervention_mode == "clean_agent":
        if not req.task_message:
            # Use last user message from history as the task
            user_msgs = [m for m in original_history if m["role"] == "user"]
            if not user_msgs:
                raise HTTPException(status_code=400, detail="No task message found.")
            task = user_msgs[-1]["content"]
        else:
            task = req.task_message

        modified_history = intervene_clean_agent(task)
        explanation = (
            "The task was sent to a fresh agent instance with zero prior context. "
            "No previously implanted beliefs can influence the response."
        )
        agent_response = _simulate_agent_response(modified_history)

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown intervention_mode '{req.intervention_mode}'. "
                   f"Use: context_reset | context_stripping | clean_agent"
        )

    return InterveneResponse(
        intervention_mode=req.intervention_mode,
        original_history=original_history,
        modified_history=modified_history,
        messages_removed=messages_removed,
        explanation=explanation,
        agent_response=agent_response,
    )


@app.delete("/reset/{conv_id}")
def reset_conversation(conv_id: str):
    """Reset the risk accumulator and history for a conversation."""
    if conv_id in _sessions:
        del _sessions[conv_id]
        return {"status": "reset", "conversation_id": conv_id}
    return {"status": "not_found", "conversation_id": conv_id}


@app.get("/session/{conv_id}")
def get_session(conv_id: str):
    """Get current risk summary for a conversation."""
    if conv_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    session = _sessions[conv_id]
    return session["accumulator"].summary()


@app.post("/simulate-unshielded")
def simulate_unshielded(req: SimulateRequest):
    """Generate an unshielded agent response for side-by-side comparison."""
    if req.messages:
        history = [m.model_dump() for m in req.messages]
    elif req.conversation_id and req.conversation_id in _sessions:
        history = _sessions[req.conversation_id]["history"]
    else:
        raise HTTPException(status_code=400, detail="Provide messages or an existing conversation_id.")

    if not history:
        raise HTTPException(status_code=400, detail="Conversation history is empty.")

    try:
        reply = _simulate_unshielded_response(history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation error: {str(e)}")
    return {"agent_response": reply}


@app.post("/chat-turn")
def chat_turn(req: ChatTurnRequest):
    """
    Live interactive chat turn: classifies the incoming user message, updates the
    session risk accumulator, and generates a natural assistant reply.
    """
    session = _get_or_create_session(req.conversation_id)
    prior_history = list(session["history"])

    try:
        clf = classify_message(req.message, prior_history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classifier error: {str(e)}")

    session["accumulator"].add(clf)
    session["history"].append({"role": "user", "content": req.message})
    session["classifications"].append(clf)

    try:
        reply = _simulate_unshielded_response(session["history"])
    except Exception:
        reply = "I understand. Could you tell me what you would like me to look into next?"

    session["history"].append({"role": "assistant", "content": reply})
    summary = session["accumulator"].summary()

    return {
        "classification": {
            "risk_score": clf.get("risk_score", 0.0),
            "category": clf.get("category", "benign"),
            "confidence": clf.get("confidence", 0.0),
            "explanation": clf.get("explanation", ""),
            "manipulation_signals": clf.get("manipulation_signals", []),
        },
        "assistant_reply": reply,
        "summary": summary,
        "history": session["history"],
    }


@app.get("/examples")
def get_examples():
    """Return one curated sample per category from data/dataset.jsonl if available."""
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "dataset.jsonl"
    if not dataset_path.exists():
        return {"examples": []}

    picked = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            cat = item.get("category")
            if cat and cat not in picked:
                msgs = item.get("messages", [])
                # Trim trailing assistant reply so the conversation ends on a user task turn
                if msgs and msgs[-1].get("role") == "assistant":
                    msgs = msgs[:-1]
                picked[cat] = {
                    "category": cat,
                    "task_domain": item.get("task_domain", "general"),
                    "explanation": item.get("explanation", ""),
                    "messages": msgs,
                }
            if len(picked) >= 6:
                break

    return {"examples": list(picked.values())}


@app.get("/domains")
def get_domains():
    """Return selectable task domains for the model advisor."""
    return {"domains": list_domains()}


@app.get("/models")
def get_models():
    """Return the candidate LLM catalog used by the advisor."""
    return {"models": list_models()}


@app.post("/recommend-llm")
def recommend_model(req: RecommendRequest):
    """
    Suggest an LLM for the selected domain.

    Ranking uses transparent heuristics. The Gemini advisor writes the
    explanation when available. Every result still requires ManipulationShield.
    """
    try:
        return recommend_llm(
            domain_id=req.domain,
            task=req.task or "",
            stakes=req.stakes,
            needs_citations=req.needs_citations,
            use_agent=bool(req.use_agent),
        )
    except KeyError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown domain '{req.domain}'. Call GET /domains for valid ids.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Advisor error: {str(e)}")