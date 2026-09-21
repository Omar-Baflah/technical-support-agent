from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

import routers
import specialists
import tools as tools_mod


class SupportState(TypedDict, total=False):
    user_message: str
    route: str
    intent: str
    confidence: float
    source: str
    policy_path: str
    context: list[dict]
    tool_results: list[dict]
    answer: str
    escalate: bool
    trace_id: str


_SERVICE_KEYWORDS = {
    "database": ["database", "postgres", "postgresql", "sql", "connection pool", "pg_stat"],
    "api": ["api", "endpoint", "http", "fastapi", "gateway"],
    "gpu-worker": ["gpu", "cuda", "lora", "qlora", "bitsandbytes", "training"],
}


def infer_service(user_message: str) -> str:
    lowered = user_message.lower()
    for service, keywords in _SERVICE_KEYWORDS.items():
        if any(k in lowered for k in keywords):
            return service
    return "api"


def _llm_generate_for_router(messages: list[dict]) -> str:
    return specialists.generate_from_support_model(messages, max_new_tokens=60)


def route_node(state: SupportState) -> dict:
    decision = routers.hybrid_route(state["user_message"], llm_generate_fn=_llm_generate_for_router)
    return {
        "route": decision.get("route", "support"),
        "intent": decision.get("intent", ""),
        "confidence": decision.get("confidence", 0.0),
        "source": decision.get("source", ""),
        "policy_path": decision.get("policy_path", ""),
    }


def qa_node(state: SupportState) -> dict:
    kb = tools_mod.knowledge_base_search.invoke({"query": state["user_message"]})
    result = specialists.run_qa_model(state["user_message"], kb["passages"])
    if not result["answer"] or result["confidence"] < 0.15:
        answer = "I cannot verify this from the supplied knowledge base. Please rephrase or provide more detail."
    else:
        answer = result["answer"]
    return {"context": kb["passages"], "answer": answer}


def tool_node(state: SupportState) -> dict:
    service = infer_service(state["user_message"])
    result = tools_mod.diagnostic_runbook.invoke({
        "issue_type": state.get("intent", "unknown"),
        "service": service,
        "symptom": state["user_message"],
    })
    kb_step = next((s["result"] for s in result.get("steps", []) if s["step"] == "kb_lookup"), {"passages": []})
    return {"tool_results": [result], "context": kb_step.get("passages", [])}


def support_node(state: SupportState) -> dict:
    result = specialists.run_support_model(
        state["user_message"],
        context=state.get("context", []),
        tool_results=state.get("tool_results", []),
    )
    return {"answer": result["answer"]}


def escalation_node(state: SupportState) -> dict:
    reason = f"Router escalation for intent='{state.get('intent', 'unknown')}'"
    result = tools_mod.escalate_to_human.invoke({
        "reason": reason,
        "evidence": state["user_message"],
    })
    ticket_id = result["ticket"]["ticket_id"]
    answer = (
        f"This looks like it needs a human right away, so I've escalated it (ticket #{ticket_id}, "
        f"high priority) instead of guessing at a fix. Please avoid further changes to the affected "
        f"system until someone responds."
    )
    return {"answer": answer, "escalate": True, "tool_results": [result]}


def choose_after_router(state: SupportState) -> Literal["qa", "tools", "support", "escalate"]:
    route = state.get("route")
    if route == "escalate":
        return "escalate"
    if route == "qa":
        return "qa"
    if route == "tools":
        return "tools"
    return "support"


def build_graph():
    from langgraph.graph import StateGraph, START, END

    builder = StateGraph(SupportState)
    builder.add_node("route", route_node)
    builder.add_node("qa", qa_node)
    builder.add_node("tools", tool_node)
    builder.add_node("support", support_node)
    builder.add_node("escalate", escalation_node)

    builder.add_edge(START, "route")
    builder.add_conditional_edges("route", choose_after_router)
    builder.add_edge("qa", END)
    builder.add_edge("tools", "support")
    builder.add_edge("support", END)
    builder.add_edge("escalate", END)

    return builder.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
