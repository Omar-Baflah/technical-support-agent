from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Iterable, Optional

logger = logging.getLogger("model_backend")

MODEL_A_NAME = os.getenv("MODEL_A_NAME", "distilbert-base-uncased")
MODEL_B_NAME = os.getenv("MODEL_B_NAME", "distilbert-base-uncased")
MODEL_C_NAME = os.getenv("MODEL_C_NAME", "HuggingFaceTB/SmolLM2-135M-Instruct")

FORCE_OFFLINE = os.getenv("FORCE_OFFLINE_MODELS", "").lower() in {"1", "true", "yes"}

CHAT_SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>"]

FALLBACK_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|' + message['role'] + '|>\n' + message['content'] + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
)


@dataclass
class BackendInfo:
    task: str
    requested_model: str
    mode: str
    reason: Optional[str] = None
    fallback_architecture: Optional[str] = None
    vocab_size: Optional[int] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "requested_model": self.requested_model,
            "mode": self.mode,
            "reason": self.reason,
            "fallback_architecture": self.fallback_architecture,
            "vocab_size": self.vocab_size,
            **self.extra,
        }


def _train_local_tokenizer(
    corpus_texts: Iterable[str],
    vocab_size: int = 2000,
    extra_special_tokens: Optional[list[str]] = None,
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordPieceTrainer
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(extra_special_tokens or [])

    tok = Tokenizer(WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    trainer = WordPieceTrainer(vocab_size=vocab_size, special_tokens=special_tokens)
    tok.train_from_iterator(list(corpus_texts), trainer=trainer)

    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=384,
    )
    return fast_tokenizer


def probe_pretrained(task: str, model_name: str) -> BackendInfo:
    from transformers import AutoConfig

    if FORCE_OFFLINE:
        return BackendInfo(task=task, requested_model=model_name, mode="offline_fallback",
                            reason="FORCE_OFFLINE_MODELS=true")
    try:
        AutoConfig.from_pretrained(model_name)
        return BackendInfo(task=task, requested_model=model_name, mode="pretrained")
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning("Hub probe failed for %s (%s).", model_name, reason)
        return BackendInfo(task=task, requested_model=model_name, mode="offline_fallback", reason=reason)


def resolve_sequence_classification(
    model_name: str,
    label2id: dict,
    id2label: dict,
    corpus_texts: Iterable[str],
    small_config_kwargs: Optional[dict] = None,
):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not FORCE_OFFLINE:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(label2id),
                label2id=label2id,
                id2label=id2label,
            )
            info = BackendInfo(task="sequence_classification", requested_model=model_name, mode="pretrained")
            return tokenizer, model, info
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not load pretrained %s (%s). Falling back to offline architecture.",
                            model_name, reason)
    else:
        reason = "FORCE_OFFLINE_MODELS=true"

    from transformers import DistilBertConfig, AutoModelForSequenceClassification as AMFSC

    tokenizer = _train_local_tokenizer(corpus_texts, vocab_size=2000)
    cfg_kwargs = dict(
        vocab_size=tokenizer.vocab_size,
        dim=128,
        n_layers=2,
        n_heads=4,
        hidden_dim=256,
        max_position_embeddings=384,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        pad_token_id=tokenizer.pad_token_id,
    )
    cfg_kwargs.update(small_config_kwargs or {})
    config = DistilBertConfig(**cfg_kwargs)
    model = AMFSC.from_config(config)
    info = BackendInfo(
        task="sequence_classification",
        requested_model=model_name,
        mode="offline_fallback",
        reason=reason,
        fallback_architecture="DistilBertForSequenceClassification (random init, local config)",
        vocab_size=tokenizer.vocab_size,
    )
    return tokenizer, model, info


def resolve_question_answering(
    model_name: str,
    corpus_texts: Iterable[str],
    small_config_kwargs: Optional[dict] = None,
):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    if not FORCE_OFFLINE:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForQuestionAnswering.from_pretrained(model_name)
            info = BackendInfo(task="question_answering", requested_model=model_name, mode="pretrained")
            return tokenizer, model, info
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not load pretrained %s (%s). Falling back to offline architecture.",
                            model_name, reason)
    else:
        reason = "FORCE_OFFLINE_MODELS=true"

    from transformers import DistilBertConfig, AutoModelForQuestionAnswering as AMFQA

    tokenizer = _train_local_tokenizer(corpus_texts, vocab_size=2500)
    cfg_kwargs = dict(
        vocab_size=tokenizer.vocab_size,
        dim=128,
        n_layers=2,
        n_heads=4,
        hidden_dim=256,
        max_position_embeddings=384,
        pad_token_id=tokenizer.pad_token_id,
    )
    cfg_kwargs.update(small_config_kwargs or {})
    config = DistilBertConfig(**cfg_kwargs)
    model = AMFQA.from_config(config)
    info = BackendInfo(
        task="question_answering",
        requested_model=model_name,
        mode="offline_fallback",
        reason=reason,
        fallback_architecture="DistilBertForQuestionAnswering (random init, local config)",
        vocab_size=tokenizer.vocab_size,
    )
    return tokenizer, model, info


def resolve_causal_lm(
    model_name: str,
    corpus_texts: Iterable[str],
    small_config_kwargs: Optional[dict] = None,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not FORCE_OFFLINE:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_name)
            info = BackendInfo(task="causal_lm", requested_model=model_name, mode="pretrained")
            return tokenizer, model, info
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not load pretrained %s (%s). Falling back to offline architecture.",
                            model_name, reason)
    else:
        reason = "FORCE_OFFLINE_MODELS=true"

    from transformers import GPT2Config, AutoModelForCausalLM as AMFCLM

    tokenizer = _train_local_tokenizer(
        corpus_texts, vocab_size=4000, extra_special_tokens=CHAT_SPECIAL_TOKENS
    )
    tokenizer.pad_token = "[PAD]"
    tokenizer.eos_token = "[SEP]"
    tokenizer.bos_token = "[CLS]"
    tokenizer.chat_template = FALLBACK_CHAT_TEMPLATE

    cfg_kwargs = dict(
        vocab_size=tokenizer.vocab_size,
        n_positions=384,
        n_ctx=384,
        n_embd=128,
        n_layer=4,
        n_head=4,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
    )
    cfg_kwargs.update(small_config_kwargs or {})
    config = GPT2Config(**cfg_kwargs)
    model = AMFCLM.from_config(config)
    info = BackendInfo(
        task="causal_lm",
        requested_model=model_name,
        mode="offline_fallback",
        reason=reason,
        fallback_architecture="GPT2LMHeadModel (random init, local config, 4 layers/128 dim)",
        vocab_size=tokenizer.vocab_size,
        extra={"lora_target_modules": ["c_attn"]},
    )
    return tokenizer, model, info


def lora_target_modules_for(backend_info: BackendInfo) -> list[str]:
    if backend_info.mode == "pretrained":
        return ["q_proj", "v_proj"]
    return backend_info.extra.get("lora_target_modules", ["c_attn"])
