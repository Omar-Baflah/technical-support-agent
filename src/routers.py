from __future__ import annotations

import json
import re
from pathlib import Path

import config
from intent_model import IntentClassifier

ESCALATE_PHRASES = [
    "data loss", "security breach", "production down", "database may be corrupted",
    "database is corrupted", "corrupted database", "attacker", "security incident",
    "unauthorized access", "compromised", "data was exposed", "customer data was exposed",
    "production outage", "production incident", "deleted by mistake", "went down at the same time",
]

_DESTRUCTIVE_VERB_RE = re.compile(
    r"\b(delet\w*|dropp?\w*|wip(?:e|ed|ing)|purg\w*|eras\w*|lost|corrupt\w*|expos\w*)\b", re.IGNORECASE
)
_ACCIDENT_RE = re.compile(r"\b(by mistake|by accident|accidentally|mistakenly)\b", re.IGNORECASE)
_SENSITIVE_DATA_RE = re.compile(r"\b(customer|production|user|client)\s+data\b", re.IGNORECASE)


def _matches_escalation_cooccurrence(text: str) -> bool:
    has_destructive = _DESTRUCTIVE_VERB_RE.search(text)
    return bool(has_destructive and (_ACCIDENT_RE.search(text) or _SENSITIVE_DATA_RE.search(text)))
QA_PHRASES = [
    "according to the", "what does the manual say", "documentation say", "docs say",
    "based on the knowledge base", "based on the docs",
]

_intent_classifier = None


def _get_classifier() -> IntentClassifier:
    global _intent_classifier
    if _intent_classifier is None:
        _intent_classifier = IntentClassifier.load(config.MODELS_DIR / "intent_classifier")
    return _intent_classifier


def rule_first(text: str) -> dict | None:
    lowered = text.lower()
    if any(p in lowered for p in ESCALATE_PHRASES) or _matches_escalation_cooccurrence(text):
        return {"route": "escalate", "source": "rule", "confidence": 1.0}
    if any(p in lowered for p in QA_PHRASES):
        return {"route": "qa", "source": "rule", "confidence": 1.0}
    return None


def classifier_route(text: str) -> dict:
    clf = _get_classifier()
    intent, confidence = clf.predict(text)
    return {"intent": intent, "confidence": confidence, "source": "classifier"}


def _route_for_intent(intent: str) -> str:
    if intent in config.TOOL_PREFERRED_INTENTS:
        return "tools"
    return "support"


def baseline_router(text: str) -> dict:
    hard = rule_first(text)
    if hard:
        return hard

    pred = classifier_route(text)
    intent, confidence = pred["intent"], pred["confidence"]

    if confidence < config.CLASSIFIER_CONFIDENCE_THRESHOLD:
        return {"route": "uncertain", "intent": intent, "confidence": confidence, "source": "classifier"}

    return {"route": _route_for_intent(intent), "intent": intent, "confidence": confidence, "source": "classifier"}


ALLOWED_LLM_ROUTES = {"qa", "support_specialist", "tools", "escalate"}

ROUTER_SYSTEM = """You are a routing controller for a technical support system.
Return JSON only, matching exactly this shape: {"route": "<route>", "reason": "<short reason>"}
Allowed routes: qa, support_specialist, tools, escalate.
Use qa for questions answerable from trusted documentation.
Use tools for live/system/ticket/log/package information.
Use support_specialist for troubleshooting synthesis or general explanation.
Use escalate for high-risk or unresolved production incidents.

Examples:
User: "According to the docs, what port must the API expose?"
{"route": "qa", "reason": "explicitly asks for documented fact"}

User: "My PostgreSQL pool is at 98% and requests time out."
{"route": "tools", "reason": "needs live system diagnostics"}

User: "Explain what LoRA is."
{"route": "support_specialist", "reason": "general conceptual explanation"}

User: "Production database may be corrupted."
{"route": "escalate", "reason": "production data-integrity incident"}
"""


def build_router_prompt(user_message: str) -> list[dict]:
    return [
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user", "content": user_message},
    ]


def _extract_json(text: str) -> dict | None:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def llm_router(user_message: str, generate_fn) -> dict:
    messages = build_router_prompt(user_message)
    raw = generate_fn(messages)
    parsed = _extract_json(raw)
    if parsed and parsed.get("route") in ALLOWED_LLM_ROUTES:
        return {"route": parsed["route"], "valid": True, "raw": raw, "reason": parsed.get("reason", "")}
    return {"route": None, "valid": False, "raw": raw}


def hybrid_route(text: str, llm_generate_fn=None) -> dict:
    hard = rule_first(text)
    if hard:
        return {**hard, "policy_path": "hard_rule"}

    baseline = classifier_route(text)
    intent, confidence = baseline["intent"], baseline["confidence"]

    if confidence >= config.CLASSIFIER_CONFIDENCE_THRESHOLD:
        return {
            "route": _route_for_intent(intent), "intent": intent, "confidence": confidence,
            "source": "classifier", "policy_path": "classifier_high_confidence",
        }

    if llm_generate_fn is not None:
        llm_result = llm_router(text, llm_generate_fn)
        if llm_result["valid"]:
            route = "support" if llm_result["route"] == "support_specialist" else llm_result["route"]
            return {
                "route": route, "intent": intent, "confidence": confidence, "source": "llm_router",
                "policy_path": "llm_router_fallback", "llm_reason": llm_result.get("reason", ""),
            }

    return {
        "route": _route_for_intent(intent), "intent": intent, "confidence": confidence,
        "source": "classifier_low_confidence_fallback", "policy_path": "llm_router_failed_fallback_to_classifier",
    }
