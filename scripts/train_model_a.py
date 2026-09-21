"""
Phase A / Model A — Intent Classifier (TODO 1 completed here).

Fine-tuning form: Sequence Classification.
Trains on data/intents.csv (built by scripts/generate_datasets.py, >=12
examples per intent), with a stratified train/validation/test split, a real
baseline-before-fine-tuning measurement, real per-epoch training logs, a
confusion matrix, and the acceptance gate from section 3.1 of the brief
(macro F1 >= 0.80, no class recall < 0.60).

Backend selection (see DESIGN_DECISIONS.md, "Network-access limitation"):
  - If huggingface.co is reachable: fine-tunes distilbert-base-uncased with
    transformers.Trainer exactly as specified in the brief.
  - If not (this sandbox's org egress policy blocks it): trains TF-IDF +
    SGDClassifier(log_loss) instead of a from-scratch transformer. A
    from-scratch transformer was tried first and measured at test macro
    F1 = 0.19 on this ~80-example dataset (worse than chance-adjacent) because
    it has no pretrained language knowledge and 80 examples cannot teach a
    transformer word embeddings from scratch. TF-IDF + a linear classifier is
    dramatically more sample-efficient for small, lexically-separable text
    classification and is the honest choice here.

Run: python3 scripts/train_model_a.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import model_backend as mb
from intent_model import IntentClassifier

LABELS = config.INTENT_LABELS
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def load_splits():
    df = pd.read_csv(config.DATA_DIR / "intents.csv")
    assert set(df["label"].unique()) <= set(LABELS), "unexpected label in intents.csv"
    for label in LABELS:
        n = (df["label"] == label).sum()
        assert n >= 12, f"intent '{label}' has only {n} examples; need >= 12 (TODO 1 requirement)"

    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=13, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=13, stratify=temp_df["label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def macro_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
    }


def train_pretrained_path(train_df, val_df, test_df, backend_info):
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(mb.MODEL_A_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        mb.MODEL_A_NAME, num_labels=len(LABELS), label2id=LABEL2ID, id2label=ID2LABEL
    )

    def to_ds(df):
        return Dataset.from_dict({"text": df["text"].tolist(), "label": [LABEL2ID[l] for l in df["label"]]})

    train_ds, val_ds, test_ds = to_ds(train_df), to_ds(val_df), to_ds(test_df)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding="max_length")

    train_ds, val_ds, test_ds = (d.map(tok_fn, batched=True) for d in (train_ds, val_ds, test_ds))

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return macro_metrics(labels, np.argmax(logits, axis=-1))

    args = TrainingArguments(
        output_dir=str(config.MODELS_DIR / "intent_classifier_ckpts"),
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        save_total_limit=1,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                       compute_metrics=compute_metrics)

    baseline_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="baseline")
    baseline_preds = np.argmax(trainer.predict(test_ds).predictions, axis=-1)

    trainer.train()
    log_history = trainer.state.log_history

    ft_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="finetuned")
    ft_preds = np.argmax(trainer.predict(test_ds).predictions, axis=-1)

    classifier = IntentClassifier.from_pretrained_hf(tokenizer, trainer.model, LABELS)
    return classifier, baseline_metrics, baseline_preds, ft_metrics, ft_preds, log_history, {
        "learning_rate": 2e-5, "epochs": 3, "batch_size": 8,
    }


def train_offline_path(train_df, val_df, test_df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    y_train = np.array([LABEL2ID[l] for l in train_df["label"]])
    y_val = np.array([LABEL2ID[l] for l in val_df["label"]])
    y_test = np.array([LABEL2ID[l] for l in test_df["label"]])
    all_classes = np.arange(len(LABELS))

    clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, random_state=13, warm_start=True)

    dummy_probs = np.full((len(y_test), len(LABELS)), 1.0 / len(LABELS))
    baseline_preds = np.full(len(y_test), np.bincount(y_train).argmax())
    baseline_metrics = {
        "baseline_" + k: v for k, v in macro_metrics(y_test, baseline_preds).items()
    }
    baseline_metrics["baseline_loss"] = log_loss(y_test, dummy_probs, labels=all_classes)

    epochs = 60
    log_history = []
    for epoch in range(1, epochs + 1):
        clf.partial_fit(X_train, y_train, classes=all_classes)
        train_probs = clf.predict_proba(X_train)
        val_probs = clf.predict_proba(X_val)
        train_loss = log_loss(y_train, train_probs, labels=all_classes)
        val_loss = log_loss(y_val, val_probs, labels=all_classes)
        val_preds = np.argmax(val_probs, axis=-1)
        val_metrics = macro_metrics(y_val, val_preds)
        log_history.append({
            "epoch": epoch, "train_loss": train_loss, "eval_loss": val_loss,
            "eval_f1_macro": val_metrics["f1_macro"], "eval_accuracy": val_metrics["accuracy"],
        })
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:>3} | train_loss={train_loss:.4f} eval_loss={val_loss:.4f} "
                  f"eval_f1_macro={val_metrics['f1_macro']:.4f}")

    ft_test_probs = clf.predict_proba(X_test)
    ft_preds = np.argmax(ft_test_probs, axis=-1)
    ft_metrics = {"finetuned_" + k: v for k, v in macro_metrics(y_test, ft_preds).items()}
    ft_metrics["finetuned_loss"] = log_loss(y_test, ft_test_probs, labels=all_classes)

    classifier = IntentClassifier.from_sklearn(vectorizer, clf, LABELS)
    hyperparams = {"model": "TF-IDF(1,2-gram) + SGDClassifier(log_loss)", "epochs": epochs, "alpha": 1e-4}
    return classifier, baseline_metrics, baseline_preds, ft_metrics, ft_preds, log_history, hyperparams


def main():
    train_df, val_df, test_df = load_splits()
    print(f"split sizes -> train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    backend_info = mb.probe_pretrained("sequence_classification", mb.MODEL_A_NAME)
    print("backend probe:", json.dumps(backend_info.to_dict(), indent=2))

    if backend_info.mode == "pretrained":
        classifier, baseline_metrics, baseline_preds, ft_metrics, ft_preds, log_history, hp = \
            train_pretrained_path(train_df, val_df, test_df, backend_info)
    else:
        classifier, baseline_metrics, baseline_preds, ft_metrics, ft_preds, log_history, hp = \
            train_offline_path(train_df, val_df, test_df)

    y_test = [LABEL2ID[l] for l in test_df["label"]]
    baseline_report = classification_report(y_test, baseline_preds, target_names=LABELS,
                                             output_dict=True, zero_division=0, labels=list(range(len(LABELS))))
    ft_report = classification_report(y_test, ft_preds, target_names=LABELS,
                                       output_dict=True, zero_division=0, labels=list(range(len(LABELS))))
    cm = confusion_matrix(y_test, ft_preds, labels=list(range(len(LABELS)))).tolist()

    per_class_recall = {label: ft_report[label]["recall"] for label in LABELS}
    macro_f1 = ft_metrics["finetuned_f1_macro"]
    gate = config.MODEL_A_GATE
    gate_pass = macro_f1 >= gate["macro_f1_min"] and min(per_class_recall.values()) >= gate["per_class_recall_min"]

    regressed_classes = [
        label for label in LABELS
        if baseline_report[label]["recall"] >= gate["per_class_recall_min"] > per_class_recall[label]
    ]

    save_dir = config.MODELS_DIR / "intent_classifier"
    classifier.save(save_dir)

    report = {
        "model": "Model A - Intent Classifier",
        "labels": LABELS,
        "backend": backend_info.to_dict(),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "hyperparameters": hp,
        "baseline": {"metrics": baseline_metrics, "per_class_recall": {l: baseline_report[l]["recall"] for l in LABELS}},
        "fine_tuned": {
            "metrics": ft_metrics,
            "per_class_recall": per_class_recall,
            "confusion_matrix": cm,
            "confusion_matrix_labels": LABELS,
        },
        "quality_gate": {
            "thresholds": gate,
            "macro_f1": macro_f1,
            "min_class_recall": min(per_class_recall.values()),
            "pass": gate_pass,
            "regressed_classes_vs_baseline": regressed_classes,
        },
        "real_trainer_log_history": log_history,
    }
    (config.REPORTS_DIR / "model_a_report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Baseline (before fine-tuning) ===")
    print(json.dumps(baseline_metrics, indent=2))
    print("\n=== Fine-tuned (test set) ===")
    print(json.dumps(ft_metrics, indent=2))
    print("\n=== Quality gate ===")
    print(f"macro F1: {macro_f1:.3f} (need >= {gate['macro_f1_min']})")
    print(f"min class recall: {min(per_class_recall.values()):.3f} (need >= {gate['per_class_recall_min']})")
    print("PASS" if gate_pass else "FAIL")
    if regressed_classes:
        print(f"WARNING: regression vs baseline on classes: {regressed_classes}")

    return report


if __name__ == "__main__":
    main()
