from __future__ import annotations

import json
from pathlib import Path

import config

_qa_backend = None
_qa_model = None
_support_backend = None
_support_tokenizer = None
_support_model = None

SUPPORT_SYSTEM_PROMPT = (
    "You are the Tuwaiq technical support specialist. Use only the provided context and tool "
    "results. If the answer is not in the supplied context, say you cannot verify it instead of "
    "guessing. Escalate to a human immediately for production outages, data loss, or security "
    "incidents."
)


def _load_qa():
    global _qa_backend, _qa_model
    if _qa_model is not None:
        return
    qa_dir = config.MODELS_DIR / "qa_model"
    backend_path = qa_dir / "backend.json"
    _qa_backend = json.loads(backend_path.read_text()) if backend_path.exists() else {"mode": "pretrained"}
    if _qa_backend["mode"] == "pretrained":
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(qa_dir))
        model = AutoModelForQuestionAnswering.from_pretrained(str(qa_dir))
        model.eval()
        _qa_model = ("hf", tokenizer, model)
    else:
        import qa_heuristic as qh

        _qa_model = ("heuristic", qh.QAHeuristicModel.load(qa_dir / "qa_heuristic.joblib"))


def run_qa_model(question: str, passages: list[dict]) -> dict:
    _load_qa()
    if not passages:
        return {"answer": None, "confidence": 0.0, "source_doc_id": None}

    best_passage = passages[0]
    context = best_passage["text"]

    if _qa_model[0] == "hf":
        import torch

        _, tokenizer, model = _qa_model
        enc = tokenizer(question, context, return_tensors="pt", truncation="only_second", max_length=320)
        with torch.no_grad():
            out = model(**enc)
        start = int(torch.argmax(out.start_logits))
        end = int(torch.argmax(out.end_logits))
        if end < start:
            end = start
        confidence = float(
            torch.softmax(out.start_logits, dim=-1)[0, start] * torch.softmax(out.end_logits, dim=-1)[0, end]
        )
        answer_ids = enc["input_ids"][0][start:end + 1]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    else:
        _, model = _qa_model
        answer = model.predict(question, context)
        confidence = 0.7 if answer else 0.0

    return {
        "answer": answer or None,
        "confidence": confidence,
        "source_doc_id": best_passage.get("doc_id"),
    }


def _load_support():
    global _support_backend, _support_tokenizer, _support_model
    if _support_model is not None:
        return
    adapter_dir = config.MODELS_DIR / "support_adapter"
    backend_path = adapter_dir / "backend.json"
    _support_backend = json.loads(backend_path.read_text()) if backend_path.exists() else {"mode": "pretrained"}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if _support_backend["mode"] == "pretrained":
        import model_backend as mb

        _support_tokenizer = AutoTokenizer.from_pretrained(mb.MODEL_C_NAME)
        if _support_tokenizer.pad_token is None:
            _support_tokenizer.pad_token = _support_tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(mb.MODEL_C_NAME)
    else:
        _support_tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        from transformers import GPT2Config, AutoModelForCausalLM as AMFCLM

        base_config = GPT2Config(
            vocab_size=_support_tokenizer.vocab_size, n_positions=384, n_ctx=384,
            n_embd=128, n_layer=4, n_head=4, pad_token_id=_support_tokenizer.pad_token_id,
            bos_token_id=_support_tokenizer.cls_token_id, eos_token_id=_support_tokenizer.sep_token_id,
        )
        base_model = AMFCLM.from_config(base_config)

    from peft import PeftModel

    _support_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    _support_model.eval()


def _format_context_block(context_passages: list[dict], tool_results: list[dict]) -> str:
    parts = []
    if context_passages:
        parts.append("Trusted context:\n" + "\n---\n".join(p["text"] for p in context_passages))
    if tool_results:
        parts.append("Tool results:\n" + json.dumps(tool_results, default=str))
    return "\n\n".join(parts)


def _is_offline_fallback() -> bool:
    if config.SUPPORT_LLM_BACKEND == "ollama":
        return False
    _load_support()
    return _support_backend.get("mode") != "pretrained"


def run_support_model(user_message: str, context: list[dict] | None = None,
                       tool_results: list[dict] | None = None, max_new_tokens: int = 120) -> dict:
    _load_support()
    context = context or []
    tool_results = tool_results or []

    if _is_offline_fallback() and not context and not tool_results:
        return {
            "answer": "I cannot verify this from the supplied context or tools. Please provide more "
                      "detail or check the internal documentation.",
            "generation_mode": "offline_fallback_safety_template",
        }

    context_block = _format_context_block(context, tool_results)
    user_content = f"Context:\n{context_block}\n\nQuestion: {user_message}" if context_block else user_message
    messages = [
        {"role": "system", "content": SUPPORT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    generated = generate_from_support_model(messages, max_new_tokens=max_new_tokens)

    if _is_offline_fallback():
        if _looks_degenerate(generated):
            generated = _template_fallback_answer(user_message, context, tool_results)
            return {"answer": generated, "generation_mode": "offline_fallback_template"}

    if config.SUPPORT_LLM_BACKEND == "ollama":
        return {"answer": generated, "generation_mode": f"ollama:{config.OLLAMA_MODEL}"}
    return {"answer": generated, "generation_mode": _support_backend.get("mode", "pretrained")}


def generate_from_support_model(messages: list[dict], max_new_tokens: int = 120) -> str:
    if config.SUPPORT_LLM_BACKEND == "ollama":
        return _generate_from_ollama(messages, max_new_tokens)

    _load_support()
    import torch

    model_max_positions = getattr(_support_model.config, "n_positions", None) \
        or getattr(_support_model.config, "max_position_embeddings", 1024)
    safe_input_max_length = max(16, model_max_positions - max_new_tokens - 4)

    text = _support_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _support_tokenizer(text, return_tensors="pt", truncation=True, max_length=safe_input_max_length)
    with torch.no_grad():
        out = _support_model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=_support_tokenizer.pad_token_id,
        )
    full = _support_tokenizer.decode(out[0], skip_special_tokens=True)
    prompt_decoded = _support_tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
    return full[len(prompt_decoded):].strip()


def _generate_from_ollama(messages: list[dict], max_new_tokens: int = 120) -> str:
    import requests

    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_new_tokens},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def _looks_degenerate(text: str) -> bool:
    if not text or len(text.strip()) < 3:
        return True
    words = text.split()
    if len(words) >= 6 and len(set(words)) / len(words) < 0.35:
        return True
    return False


def _template_fallback_answer(user_message: str, context: list[dict], tool_results: list[dict]) -> str:
    if context:
        top = context[0]
        return (
            f"Based on the trusted documentation ({top.get('title', top.get('doc_id', 'KB'))}): "
            f"{top['text'][:400]}"
        )
    if tool_results:
        return f"Based on the diagnostic tool results: {json.dumps(tool_results, default=str)[:400]}"
    return "I cannot verify this from the supplied context. Please provide more detail."
