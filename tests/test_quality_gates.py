"""Quality gates for the three models, evaluated on held-out data.

Models A and B are re-evaluated here: the saved artifacts under models/ are
loaded and scored on the same held-out test split the training scripts use
(same seed and split logic). If an artifact is retrained with worse results,
these tests fail.

Model C is a small causal LM trained with LoRA. Re-scoring perplexity needs
torch and the adapter, so for Model C this file only checks what the training
report records (backend and baseline-vs-tuned perplexity).

The held-out test sets are small (24 intent examples, 7 QA examples), so the
numbers are a sanity check, not a benchmark.
"""
import csv
import json
import random

import pytest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

import config
from intent_model import IntentClassifier
from squad_metrics import exact_match_score, f1_score


def _intent_test_split():
    """Mirror scripts/train_model_a.py:load_splits (stratified 80/10/10, random_state=13)."""
    with open(config.DATA_DIR / "intents.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = [r["label"] for r in rows]
    _, temp = train_test_split(rows, test_size=0.2, random_state=13, stratify=labels)
    _, test = train_test_split(temp, test_size=0.5, random_state=13, stratify=[r["label"] for r in temp])
    return test


def _qa_test_split():
    """Mirror scripts/train_model_b.py:split_examples (seeded shuffle, first 20% is test)."""
    data = json.loads((config.DATA_DIR / "qa_train.json").read_text(encoding="utf-8"))
    rng = random.Random(13)
    rng.shuffle(data)
    return data[: max(4, round(len(data) * 0.2))]


@pytest.fixture(scope="module")
def intent_scores():
    clf = IntentClassifier.load(config.MODELS_DIR / "intent_classifier")
    test = _intent_test_split()
    y_true = [r["label"] for r in test]
    y_pred = [clf.predict(r["text"])[0] for r in test]
    _, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=config.INTENT_LABELS, zero_division=0
    )
    return {"macro_f1": float(f1.mean()), "min_recall": float(recall.min()), "n": len(test)}


def test_model_a_intent_classifier_meets_gate(intent_scores):
    gate = config.MODEL_A_GATE
    assert intent_scores["macro_f1"] >= gate["macro_f1_min"], intent_scores
    assert intent_scores["min_recall"] >= gate["per_class_recall_min"], intent_scores


def test_model_a_beats_majority_class_baseline(intent_scores):
    # A majority-class predictor scores macro-F1 = (1/k) * F1 of one class, well under 0.1 for 8 classes.
    assert intent_scores["macro_f1"] > 1 / len(config.INTENT_LABELS)


def test_model_b_qa_meets_gate_and_beats_sentence_baseline():
    import qa_heuristic as qh

    model = qh.QAHeuristicModel.load(config.MODELS_DIR / "qa_model" / "qa_heuristic.joblib")
    test = _qa_test_split()
    em = [exact_match_score(model.predict(e["question"], e["context"]), e["answer_text"]) for e in test]
    f1 = [f1_score(model.predict(e["question"], e["context"]), e["answer_text"]) for e in test]
    base_f1 = [f1_score(model.predict_baseline(e["question"], e["context"]), e["answer_text"]) for e in test]

    mean = lambda xs: sum(xs) / len(xs)
    gate = config.MODEL_B_GATE
    assert mean(em) >= gate["em_min"], (mean(em), len(test))
    assert mean(f1) >= gate["f1_min"], (mean(f1), len(test))
    assert mean(f1) > mean(base_f1)


def test_model_c_report_discloses_backend_and_perplexity_improvement():
    report = json.loads((config.REPORTS_DIR / "model_c_report.json").read_text(encoding="utf-8"))
    assert "backend" in report and "mode" in report["backend"]
    assert report["fine_tuned"]["perplexity"] < report["baseline"]["perplexity"]
