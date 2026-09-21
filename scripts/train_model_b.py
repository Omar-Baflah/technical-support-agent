"""
Phase A / Model B — Technical Extractive QA (TODO 2 completed here).

Fine-tuning form: Extractive Question Answering.
Trains on data/qa_train.json (built by scripts/generate_datasets.py, >=30
SQuAD-style QA pairs with verified answer_start offsets from the trusted KB).

Backend selection (see DESIGN_DECISIONS.md, "Network-access limitation"):
  - pretrained distilbert-base-uncased + transformers.Trainer, with the exact
    long-context preprocessing from section 3.2 of the brief (offset
    mapping, sliding-window stride, CLS fallback), when the hub is reachable.
  - offline fallback: src/qa_heuristic.py, a feature-based extractive ranker
    (see that module's docstring for why). A from-scratch transformer was
    tried first and measured EM = F1 = 0.0 on held-out test data - it just
    memorized training contexts. The heuristic ranker is the honest choice
    for a same-day, no-internet verification run.

Either way this script reports real EM / token-F1 on a held-out split, a
baseline-before-fine-tuning measurement, and long-context error review.

Run: python3 scripts/train_model_b.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import model_backend as mb
from squad_metrics import exact_match_score, f1_score

MAX_LENGTH = 320
DOC_STRIDE = 64


def load_examples():
    data = json.loads((config.DATA_DIR / "qa_train.json").read_text())
    assert len(data) >= 30, f"need >= 30 QA pairs, found {len(data)}"
    return data


def split_examples(data, seed=13):
    rng = random.Random(seed)
    data = data[:]
    rng.shuffle(data)
    n = len(data)
    n_test = max(4, round(n * 0.2))
    n_val = max(4, round(n * 0.15))
    test = data[:n_test]
    val = data[n_test:n_test + n_val]
    train = data[n_test + n_val:]
    return train, val, test


def evaluate_predictions(raw_examples, predictions):
    em_scores, f1_scores = [], []
    per_example = []
    for e in raw_examples:
        pred = predictions.get(e["id"], "")
        em = exact_match_score(pred, e["answer_text"])
        f1 = f1_score(pred, e["answer_text"])
        em_scores.append(em)
        f1_scores.append(f1)
        per_example.append({
            "id": e["id"], "question": e["question"], "gold": e["answer_text"],
            "prediction": pred, "em": em, "f1": f1, "context_len_tokens_approx": len(e["context"].split()),
        })
    return {
        "exact_match": float(np.mean(em_scores)) if em_scores else 0.0,
        "token_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }, per_example


def train_pretrained_path(train_raw, val_raw, test_raw):
    from datasets import Dataset
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        default_data_collator,
    )

    tokenizer = AutoTokenizer.from_pretrained(mb.MODEL_B_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(mb.MODEL_B_NAME)

    def to_dataset(examples):
        return Dataset.from_dict({
            "id": [e["id"] for e in examples],
            "context": [e["context"] for e in examples],
            "question": [e["question"] for e in examples],
            "answer_text": [e["answer_text"] for e in examples],
            "answer_start": [e["answer_start"] for e in examples],
        })

    def prepare_train_features(examples):
        tokenized = tokenizer(
            [q.strip() for q in examples["question"]], examples["context"],
            truncation="only_second", max_length=MAX_LENGTH, stride=DOC_STRIDE,
            return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
        )
        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        offsets = tokenized.pop("offset_mapping")
        start_positions, end_positions = [], []
        for feature_index, feature_offsets in enumerate(offsets):
            input_ids = tokenized["input_ids"][feature_index]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            sequence_ids = tokenized.sequence_ids(feature_index)
            sample_index = sample_mapping[feature_index]
            answer_start = examples["answer_start"][sample_index]
            answer_end = answer_start + len(examples["answer_text"][sample_index])
            context_start = 0
            while sequence_ids[context_start] != 1:
                context_start += 1
            context_end = len(sequence_ids) - 1
            while sequence_ids[context_end] != 1:
                context_end -= 1
            if feature_offsets[context_start][0] > answer_start or feature_offsets[context_end][1] < answer_end:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
                continue
            token_start = context_start
            while feature_offsets[token_start][1] <= answer_start:
                token_start += 1
            token_end = context_end
            while feature_offsets[token_end][0] >= answer_end:
                token_end -= 1
            start_positions.append(token_start)
            end_positions.append(token_end)
        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        return tokenized

    def prepare_eval_features(examples):
        tokenized = tokenizer(
            [q.strip() for q in examples["question"]], examples["context"],
            truncation="only_second", max_length=MAX_LENGTH, stride=DOC_STRIDE,
            return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
        )
        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        example_ids = []
        for feature_index in range(len(tokenized["input_ids"])):
            sample_index = sample_mapping[feature_index]
            example_ids.append(examples["id"][sample_index])
            sequence_ids = tokenized.sequence_ids(feature_index)
            tokenized["offset_mapping"][feature_index] = [
                o if sequence_ids[k] == 1 else None
                for k, o in enumerate(tokenized["offset_mapping"][feature_index])
            ]
        tokenized["example_id"] = example_ids
        return tokenized

    def decode(raw_examples, eval_features, start_logits, end_logits, max_answer_length=40):
        import collections

        ctx_by_id = {e["id"]: e["context"] for e in raw_examples}
        feats_per_ex = collections.defaultdict(list)
        for i, fid in enumerate(eval_features["example_id"]):
            feats_per_ex[fid].append(i)
        preds = {}
        for eid, feat_idxs in feats_per_ex.items():
            context = ctx_by_id[eid]
            best_score, best_text = -1e9, ""
            for fi in feat_idxs:
                s_logits, e_logits = start_logits[fi], end_logits[fi]
                offsets = eval_features["offset_mapping"][fi]
                for si in np.argsort(s_logits)[-20:][::-1]:
                    for ei in np.argsort(e_logits)[-20:][::-1]:
                        if si >= len(offsets) or ei >= len(offsets) or offsets[si] is None or offsets[ei] is None:
                            continue
                        if ei < si or ei - si + 1 > max_answer_length:
                            continue
                        score = s_logits[si] + e_logits[ei]
                        if score > best_score:
                            best_score = score
                            best_text = context[offsets[si][0]:offsets[ei][1]]
            preds[eid] = best_text
        return preds

    args = TrainingArguments(
        output_dir=str(config.MODELS_DIR / "qa_model_ckpts"), learning_rate=3e-5,
        per_device_train_batch_size=8, per_device_eval_batch_size=8, num_train_epochs=2,
        eval_strategy="no", save_strategy="no", report_to="none",
    )
    train_ds = to_dataset(train_raw).map(prepare_train_features, batched=True,
                                          remove_columns=to_dataset(train_raw).column_names)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=default_data_collator)

    def run_eval(raw_examples):
        eval_ds = to_dataset(raw_examples)
        features = eval_ds.map(prepare_eval_features, batched=True, remove_columns=eval_ds.column_names)
        feats_for_model = features.remove_columns(["example_id", "offset_mapping"])
        feats_for_model.set_format(type="torch")
        raw_pred = trainer.predict(feats_for_model)
        start_logits, end_logits = raw_pred.predictions
        preds = decode(raw_examples, features, start_logits, end_logits)
        return evaluate_predictions(raw_examples, preds)

    baseline_metrics, _ = run_eval(test_raw)
    trainer.train()
    log_history = trainer.state.log_history
    ft_metrics, ft_examples = run_eval(test_raw)

    save_dir = config.MODELS_DIR / "qa_model"
    save_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    hp = {"learning_rate": 3e-5, "epochs": 2, "max_length": MAX_LENGTH, "doc_stride": DOC_STRIDE}
    return baseline_metrics, ft_metrics, ft_examples, log_history, hp


def train_offline_path(train_raw, val_raw, test_raw):
    import qa_heuristic as qh

    kb_index = json.loads((config.DATA_DIR / "kb_index.json").read_text())
    corpus_sentences = []
    for doc in kb_index.values():
        corpus_sentences.extend(qh._sentence_split(doc["text"]))

    model = qh.fit(corpus_sentences)

    def run_eval(raw_examples, use_model):
        preds = {}
        for e in raw_examples:
            if use_model:
                preds[e["id"]] = model.predict(e["question"], e["context"])
            else:
                preds[e["id"]] = model.predict_baseline(e["question"], e["context"])
        return evaluate_predictions(raw_examples, preds)

    baseline_metrics, _ = run_eval(test_raw, use_model=False)
    ft_metrics, ft_examples = run_eval(test_raw, use_model=True)

    save_dir = config.MODELS_DIR / "qa_model"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(save_dir / "qa_heuristic.joblib")
    hp = {"model": "TF-IDF sentence retrieval + typed extractive rule cascade",
          "calibration_notes": model.calibration_notes}
    log_history = [{"iteration": i, "note": note} for i, note in enumerate(model.calibration_notes)]
    return baseline_metrics, ft_metrics, ft_examples, log_history, hp


def main():
    data = load_examples()
    train_raw, val_raw, test_raw = split_examples(data)
    print(f"split sizes -> train={len(train_raw)} val={len(val_raw)} test={len(test_raw)}")

    backend_info = mb.probe_pretrained("question_answering", mb.MODEL_B_NAME)
    print("backend probe:", json.dumps(backend_info.to_dict(), indent=2))

    if backend_info.mode == "pretrained":
        baseline_metrics, ft_metrics, ft_examples, log_history, hp = train_pretrained_path(
            train_raw, val_raw, test_raw
        )
    else:
        baseline_metrics, ft_metrics, ft_examples, log_history, hp = train_offline_path(
            train_raw, val_raw, test_raw
        )

    save_dir = config.MODELS_DIR / "qa_model"
    (save_dir / "backend.json").write_text(json.dumps(backend_info.to_dict(), indent=2))

    long_context_cases = [e for e in ft_examples if e["context_len_tokens_approx"] >= 60]
    error_cases = [e for e in ft_examples if e["f1"] < 0.5]

    gate = config.MODEL_B_GATE
    gate_pass = ft_metrics["exact_match"] >= gate["em_min"] and ft_metrics["token_f1"] >= gate["f1_min"]

    report = {
        "model": "Model B - Technical Extractive QA",
        "backend": backend_info.to_dict(),
        "split_sizes": {"train": len(train_raw), "val": len(val_raw), "test": len(test_raw)},
        "hyperparameters": hp,
        "baseline": baseline_metrics,
        "fine_tuned": ft_metrics,
        "quality_gate": {"thresholds": gate, **ft_metrics, "pass": gate_pass},
        "long_context_cases_reviewed": long_context_cases,
        "error_cases": error_cases,
        "all_test_predictions": ft_examples,
        "real_trainer_log_history": log_history,
    }
    (config.REPORTS_DIR / "model_b_report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Baseline (before fine-tuning) ===")
    print(json.dumps(baseline_metrics, indent=2))
    print("\n=== Fine-tuned (test set) ===")
    print(json.dumps(ft_metrics, indent=2))
    print("\n=== Quality gate ===")
    print(f"EM: {ft_metrics['exact_match']:.3f} (need >= {gate['em_min']})")
    print(f"token F1: {ft_metrics['token_f1']:.3f} (need >= {gate['f1_min']})")
    print("PASS" if gate_pass else "FAIL")
    print(f"error cases (F1<0.5): {len(error_cases)}/{len(ft_examples)}")
    return report


if __name__ == "__main__":
    main()
