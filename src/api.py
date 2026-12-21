from __future__ import annotations

import hmac
import json
import time
import uuid
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import config
import graph as graph_mod
import observability as obs

app = FastAPI(
    title="Tuwaiq Multi-Model Technical Support Agent",
    description="OpenAI-compatible endpoint in front of a LangGraph multi-model support agent.",
    version="1.0.0",
)

_security = HTTPBearer(auto_error=False)


def require_api_key(creds: HTTPAuthorizationCredentials = Depends(_security)) -> None:
    if creds is None or not hmac.compare_digest(creds.credentials.encode(), config.API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: str = config.OPENAI_MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    user: Optional[str] = None

    model_config = {"extra": "ignore"}


class ChatMessageOut(BaseModel):
    role: str = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessageOut
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage
    tuwaiq_meta: dict


def _extract_user_message(messages: list[ChatMessage]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    raise HTTPException(status_code=400, detail="No user message found in `messages`.")


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


@app.get("/health")
def health() -> dict:
    model_status = {}
    for name, rel in [
        ("intent_classifier", "intent_classifier/backend.json"),
        ("qa_model", "qa_model/backend.json"),
        ("support_adapter", "support_adapter/backend.json"),
    ]:
        p = config.MODELS_DIR / rel
        if p.exists():
            model_status[name] = json.loads(p.read_text()).get("mode", "unknown")
        else:
            model_status[name] = "not_trained"
    return {
        "status": "ok",
        "service": "tuwaiq-technical-support-agent",
        "models": model_status,
        "langfuse_configured": obs.langfuse_configured(),
    }


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{
            "id": config.OPENAI_MODEL_ID,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "tuwaiq-academy",
        }],
    }


def _run_agent(user_message: str, session_id: Optional[str]) -> tuple[dict, dict]:
    g = graph_mod.get_graph()
    return obs.traced_invoke(g, user_message, session_id=session_id)


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
def chat_completions(payload: ChatCompletionRequest, request: Request):
    user_message = _extract_user_message(payload.messages)

    try:
        state, trace = _run_agent(user_message, session_id=payload.user)
    except Exception as exc:
        answer = ("The support agent hit an internal error handling this request and has "
                   "escalated it for a human to review instead of guessing.")
        trace = {"trace_id": uuid.uuid4().hex[:16], "error": f"{type(exc).__name__}: {exc}"}
        state = {"answer": answer, "route": "error"}

    answer = state.get("answer") or "I cannot verify this from the supplied context or tools."
    completion_id = f"chatcmpl-{trace.get('trace_id', uuid.uuid4().hex[:16])}"
    created = int(time.time())
    prompt_tokens = _approx_tokens(user_message)
    completion_tokens = _approx_tokens(answer)

    meta = {
        "trace_id": trace.get("trace_id"),
        "route": state.get("route"),
        "intent": state.get("intent"),
        "confidence": state.get("confidence"),
        "policy_path": state.get("policy_path"),
        "escalated": bool(state.get("escalate", False)),
    }

    if payload.stream:
        return StreamingResponse(
            _stream_chunks(completion_id, created, payload.model, answer, meta),
            media_type="text/event-stream",
        )

    response = ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=payload.model or config.OPENAI_MODEL_ID,
        choices=[ChatChoice(message=ChatMessageOut(content=answer))],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        tuwaiq_meta=meta,
    )
    return json.loads(response.model_dump_json())


def _stream_chunks(completion_id: str, created: int, model: str, answer: str, meta: dict):
    base = {
        "id": completion_id, "object": "chat.completion.chunk", "created": created,
        "model": model or config.OPENAI_MODEL_ID,
    }
    role_chunk = {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    content_chunk = {**base, "choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": None}],
                      "tuwaiq_meta": meta}
    final_chunk = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    for chunk in (role_chunk, content_chunk, final_chunk):
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"
