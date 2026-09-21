"""
Checks that the real training reports (reports/model_{a,b,c}_report.json,
produced by scripts/train_model_{a,b,c}.py against real held-out splits -
see DESIGN_DECISIONS.md for the honest baseline-vs-fine-tuned numbers) still
clear the quality gates declared in src/config.py. This is deliberately a
test over the *reports on disk*, not a re-run of training, so it fails
loudly if a report is ever regenerated with worse numbers or the gate
thresholds are loosened without re-verifying against real metrics.
"""
import json

import config

REPORTS = config.REPORTS_DIR


def _load(name: str) -> dict:
    path = REPORTS / name
    assert path.exists(), f"missing {path} - run scripts/train_model_*.py first"
    return json.loads(path.read_text())


def test_model_a_intent_classifier_gate():
    report = _load("model_a_report.json")
    gate = config.MODEL_A_GATE
    assert report["quality_gate"]["pass"] is True
    assert report["quality_gate"]["macro_f1"] >= gate["macro_f1_min"]
    assert report["quality_gate"]["min_class_recall"] >= gate["per_class_recall_min"]
    assert report["fine_tuned"]["metrics"]["finetuned_f1_macro"] >= gate["macro_f1_min"]


def test_model_a_fine_tuned_beats_majority_class_baseline():
    report = _load("model_a_report.json")
    assert report["fine_tuned"]["metrics"]["finetuned_f1_macro"] > report["baseline"]["metrics"]["baseline_f1_macro"]


def test_model_b_qa_gate():
    report = _load("model_b_report.json")
    gate = config.MODEL_B_GATE
    assert report["quality_gate"]["pass"] is True
    assert report["fine_tuned"]["exact_match"] >= gate["em_min"]
    assert report["fine_tuned"]["token_f1"] >= gate["f1_min"]


def test_model_b_fine_tuned_beats_baseline():
    """The gate checks an absolute threshold; this separately checks the
    *comparison* the brief also requires - fine-tuning must actually help,
    not just happen to clear the bar by luck of the split."""
    report = _load("model_b_report.json")
    assert report["fine_tuned"]["exact_match"] > report["baseline"]["exact_match"]
    assert report["fine_tuned"]["token_f1"] > report["baseline"]["token_f1"]


def test_model_c_report_discloses_backend_and_perplexity_improvement():
    report = _load("model_c_report.json")
    assert "backend" in report and "mode" in report["backend"]
    assert report["fine_tuned"]["perplexity"] < report["baseline"]["perplexity"]
