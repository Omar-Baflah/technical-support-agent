from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import config

logger = logging.getLogger("observability")

TRACE_LOG_PATH = config.REPORTS_DIR / "traces.jsonl"

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")


def langfuse_configured() -> bool:
    return bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)


def get_langfuse_handler():
    if not langfuse_configured():
        logger.info(
            "Langfuse not configured (LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY unset); "
            "tracing this request to %s only.", TRACE_LOG_PATH,
        )
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception as exc:
        logger.warning("Could not initialize Langfuse CallbackHandler (%s); "
                        "falling back to local trace log only.", exc)
        return None


class RequestTracer:

    def __init__(self, user_message: str, trace_id: Optional[str] = None,
                 session_id: Optional[str] = None):
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.session_id = session_id
        self.user_message = user_message
        self.started_at = time.time()
        self.node_events: list[dict] = []
        self.tool_calls: list[dict] = []
        self.model_calls: list[dict] = []
        self.route_decision: dict = {}
        self.answer: Optional[str] = None
        self.error: Optional[str] = None
        self.langfuse_handler = get_langfuse_handler()

    def record_node(self, node_name: str, duration_ms: float, output: dict) -> None:
        self.node_events.append({
            "node": node_name,
            "duration_ms": round(duration_ms, 2),
            "output_keys": sorted(output.keys()),
        })
        if node_name == "route":
            self.route_decision = {
                "route": output.get("route"),
                "intent": output.get("intent"),
                "confidence": output.get("confidence"),
                "source": output.get("source"),
                "policy_path": output.get("policy_path"),
            }
        for tr in output.get("tool_results", []) or []:
            self.tool_calls.append(tr)

    def record_model_call(self, model_name: str, duration_ms: float, extra: dict | None = None) -> None:
        self.model_calls.append({
            "model": model_name,
            "duration_ms": round(duration_ms, 2),
            **(extra or {}),
        })

    def finish(self, answer: Optional[str] = None, error: Optional[str] = None) -> dict:
        self.answer = answer
        self.error = error
        record = self.to_dict()
        self._append_local(record)
        return record

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "total_duration_ms": round((time.time() - self.started_at) * 1000, 2),
            "user_message": self.user_message,
            "route_decision": self.route_decision,
            "node_events": self.node_events,
            "tool_calls": self.tool_calls,
            "model_calls": self.model_calls,
            "answer": self.answer,
            "error": self.error,
            "langfuse_active": self.langfuse_handler is not None,
        }

    def _append_local(self, record: dict) -> None:
        try:
            config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            with open(TRACE_LOG_PATH, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception as exc:
            logger.warning("Could not write local trace record: %s", exc)


def traced_invoke(compiled_graph, user_message: str, trace_id: Optional[str] = None,
                   session_id: Optional[str] = None) -> tuple[dict, dict]:
    tracer = RequestTracer(user_message, trace_id=trace_id, session_id=session_id)
    state: dict[str, Any] = {"user_message": user_message, "trace_id": tracer.trace_id}

    run_config = {"metadata": {"langfuse_session_id": session_id, "trace_id": tracer.trace_id}}
    if tracer.langfuse_handler is not None:
        run_config["callbacks"] = [tracer.langfuse_handler]

    try:
        t_node_start = time.time()
        for step in compiled_graph.stream(state, config=run_config, stream_mode="updates"):
            for node_name, output in step.items():
                now = time.time()
                tracer.record_node(node_name, (now - t_node_start) * 1000, output or {})
                t_node_start = now
                state.update(output or {})
        trace_record = tracer.finish(answer=state.get("answer"))
    except Exception as exc:
        trace_record = tracer.finish(error=f"{type(exc).__name__}: {exc}")
        raise
    return state, trace_record
