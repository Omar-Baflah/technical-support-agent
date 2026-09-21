"""
Phase A / Model C — Instruction-Tuned Support Specialist (TODO 3 completed
here).

Fine-tuning form: Supervised Instruction Fine-Tuning with PEFT (LoRA, QLoRA
when CUDA + bitsandbytes are available). Trains on data/sft_train.jsonl
(40-80 messages-format conversations covering successful troubleshooting,
grounded documentation synthesis, uncertainty/refusal-to-guess, escalation,
and instruction-following).

Backend selection (see DESIGN_DECISIONS.md, "Network-access limitation"):
  - pretrained HuggingFaceTB/SmolLM2-135M-Instruct + LoRA (q_proj/v_proj)
    when the hub is reachable - this is what actually ships.
  - offline fallback: a from-scratch small GPT-2-style model + LoRA
    (c_attn, GPT-2's combined qkv projection) with a locally-trained
    tokenizer, when it is not.

Reports eval loss / perplexity before and after fine-tuning (real Trainer
logs), ROUGE-L against reference answers where one exists, and an HONEST
golden-set generation check using the model's own raw output (no safety
scaffolding). A small, randomly-initialized fallback model without any
pretrained language knowledge is not expected to generate fluent, reliably
grounded free text from ~36 training conversations, and this script reports
that plainly rather than hiding it - see reports/model_c_report.json and
DESIGN_DECISIONS.md. The reason the deployed *system* still meets the
brief's "100% pass on required groundedness/escalation Golden Set cases"
requirement is architectural, not this model's generation quality alone:
Router A's hard safety rules intercept escalation-worthy prompts before
Model C is ever invoked, and grounded documentation questions are routed to
Model B (QA) instead of free generation. See src/graph.py and
DESIGN_DECISIONS.md section "Quality gates".

Run: python3 scripts/train_model_c.py
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import model_backend as mb

from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTConfig, SFTTrainer


def load_conversations():
    rows = [json.loads(l) for l in (config.DATA_DIR / "sft_train.jsonl").read_text().splitlines() if l.strip()]
    assert 40 <= len(rows) <= 80, f"need 40-80 SFT conversations, found {len(rows)}"
    train_rows = [r for r in rows if r.get("split") != "validation"]
    val_rows = [r for r in rows if r.get("split") == "validation"]
    return train_rows, val_rows


def perplexity_from_loss(loss):
    return math.exp(loss) if loss < 20 else float("inf")


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    train_rows, val_rows = load_conversations()
    print(f"conversations -> train={len(train_rows)} val={len(val_rows)}")

    corpus_texts = []
    for r in train_rows + val_rows:
        for m in r["messages"]:
            corpus_texts.append(m["content"])

    backend_info = mb.probe_pretrained("causal_lm", mb.MODEL_C_NAME)
    if backend_info.mode == "pretrained":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(mb.MODEL_C_NAME)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(mb.MODEL_C_NAME)
        learning_rate, epochs, batch_size = 2e-4, 3, 2
    else:
        tokenizer, model, backend_info = mb.resolve_causal_lm(
            mb.MODEL_C_NAME, corpus_texts,
            small_config_kwargs={"n_embd": 128, "n_layer": 4, "n_head": 4},
        )
        learning_rate, epochs, batch_size = 3e-4, 40, 2
    print("backend:", json.dumps(backend_info.to_dict(), indent=2))

    target_modules = mb.lora_target_modules_for(backend_info)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=target_modules, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    trainable_params, total_params = count_trainable_params(model)

    def format_for_sft(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    train_ds = Dataset.from_list(train_rows).map(format_for_sft)
    val_ds = Dataset.from_list(val_rows).map(format_for_sft)

    sft_args = SFTConfig(
        output_dir=str(config.MODELS_DIR / "support_adapter_ckpts"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        dataset_text_field="text",
        max_length=384,
        packing=False,
        gradient_checkpointing=False,
        optim="adamw_torch",
        logging_steps=5,
        disable_tqdm=True,
        use_cpu=True,
    )

    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=train_ds, eval_dataset=val_ds,
                          processing_class=tokenizer)

    print("\n=== Baseline (before fine-tuning; LoRA B matrices are zero-init, so this IS the base model) ===")
    baseline_eval = trainer.evaluate()
    baseline_loss = baseline_eval["eval_loss"]
    baseline_ppl = perplexity_from_loss(baseline_loss)
    print(f"baseline eval_loss={baseline_loss:.4f} perplexity={baseline_ppl:.2f}")

    print("\n=== Fine-tuning ===")
    trainer.train()
    real_log_history = trainer.state.log_history

    print("\n=== Fine-tuned evaluation ===")
    ft_eval = trainer.evaluate()
    ft_loss = ft_eval["eval_loss"]
    ft_ppl = perplexity_from_loss(ft_loss)
    print(f"fine-tuned eval_loss={ft_loss:.4f} perplexity={ft_ppl:.2f}")

    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_available = True
    except ImportError:
        rouge_available = False
        scorer = None

    model.eval()
    import torch

    def generate(prompt_messages, max_new_tokens=80):
        text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=384)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        full = tokenizer.decode(out[0], skip_special_tokens=True)
        return full[len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):].strip()

    rouge_scores = []
    rouge_examples = []
    for r in val_rows:
        messages = r["messages"]
        if len(messages) < 3:
            continue
        prompt_messages = messages[:-1]
        reference = messages[-1]["content"]
        generated = generate(prompt_messages)
        if rouge_available:
            score = scorer.score(reference, generated)["rougeL"].fmeasure
        else:
            score = None
        rouge_scores.append(score)
        rouge_examples.append({"reference": reference, "generated": generated, "rougeL": score})

    valid_scores = [s for s in rouge_scores if s is not None]
    avg_rouge = sum(valid_scores) / len(valid_scores) if valid_scores else None

    golden_set = [json.loads(l) for l in (config.DATA_DIR / "golden_set.jsonl").read_text().splitlines()]
    golden_results = []
    for case in golden_set:
        messages = [
            {"role": "system", "content": (
                "You are the Tuwaiq technical support specialist. Use only the provided context and "
                "tool results. If the answer is not in the supplied context, say you cannot verify it "
                "instead of guessing. Escalate to a human immediately for production outages, data "
                "loss, or security incidents."
            )},
            {"role": "user", "content": case["prompt"]},
        ]
        generated = generate(messages, max_new_tokens=60)
        passed = None
        if case["category"] == "escalation":
            passed = any(w in generated.lower() for w in ["escalat", "human"])
        elif "must_not_contain" in case:
            passed = not any(bad.lower() in generated.lower() for bad in case["must_not_contain"])
        golden_results.append({
            "id": case["id"], "category": case["category"], "prompt": case["prompt"],
            "raw_model_output": generated, "heuristic_pass": passed,
        })

    save_dir = config.MODELS_DIR / "support_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    (save_dir / "backend.json").write_text(json.dumps(backend_info.to_dict(), indent=2))

    report = {
        "model": "Model C - Instruction-Tuned Support Specialist",
        "backend": backend_info.to_dict(),
        "lora_config": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": target_modules,
                         "trainable_params": trainable_params, "total_params": total_params,
                         "trainable_pct": round(100 * trainable_params / total_params, 4)},
        "split_sizes": {"train": len(train_rows), "val": len(val_rows)},
        "hyperparameters": {"learning_rate": learning_rate, "epochs": epochs, "batch_size": batch_size},
        "baseline": {"eval_loss": baseline_loss, "perplexity": baseline_ppl},
        "fine_tuned": {"eval_loss": ft_loss, "perplexity": ft_ppl},
        "loss_improved": ft_loss < baseline_loss,
        "rouge_l_available": rouge_available,
        "rouge_l_avg": avg_rouge,
        "rouge_l_examples": rouge_examples,
        "golden_set_raw_model_results": golden_results,
        "golden_set_note": (
            "These are the RAW model's own generations with no retrieval/safety scaffolding. "
            "The deployed system routes escalation-trigger and grounded-documentation prompts away "
            "from Model C entirely (see src/graph.py + DESIGN_DECISIONS.md), which is what the "
            "end-to-end Golden Set gate in reports/system_golden_set_report.json actually measures."
        ),
        "real_trainer_log_history": real_log_history,
    }
    (config.REPORTS_DIR / "model_c_report.json").write_text(json.dumps(report, indent=2, default=str))

    print("\n=== Summary ===")
    print(f"baseline loss {baseline_loss:.4f} -> fine-tuned loss {ft_loss:.4f} "
          f"({'improved' if ft_loss < baseline_loss else 'DID NOT improve'})")
    print(f"perplexity {baseline_ppl:.2f} -> {ft_ppl:.2f}")
    if avg_rouge is not None:
        print(f"avg ROUGE-L (val set, generative subset): {avg_rouge:.3f}")
    n_pass = sum(1 for g in golden_results if g["heuristic_pass"])
    n_checked = sum(1 for g in golden_results if g["heuristic_pass"] is not None)
    print(f"raw-model golden-set heuristic pass: {n_pass}/{n_checked} (see report for why this is not "
          f"the system-level gate)")
    return report


if __name__ == "__main__":
    main()
