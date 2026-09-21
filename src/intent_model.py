from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

BACKEND_FILE = "backend.json"


class IntentClassifier:
    def __init__(self, mode: str, labels: list[str]):
        self.mode = mode
        self.labels = labels
        self._hf_tokenizer = None
        self._hf_model = None
        self._vectorizer = None
        self._clf = None

    @classmethod
    def from_pretrained_hf(cls, tokenizer, model, labels):
        obj = cls("pretrained", labels)
        obj._hf_tokenizer = tokenizer
        obj._hf_model = model
        return obj

    @classmethod
    def from_sklearn(cls, vectorizer, clf, labels):
        obj = cls("offline_fallback_sklearn", labels)
        obj._vectorizer = vectorizer
        obj._clf = clf
        return obj

    def predict_proba(self, text: str):
        import numpy as np

        if self.mode == "pretrained":
            import torch

            enc = self._hf_tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                logits = self._hf_model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).numpy()
            return {self.labels[i]: float(probs[i]) for i in range(len(self.labels))}
        else:
            x = self._vectorizer.transform([text])
            probs = self._clf.predict_proba(x)[0]
            classes = self._clf.classes_
            out = {self.labels[c]: 0.0 for c in range(len(self.labels))}
            for cls_idx, p in zip(classes, probs):
                out[self.labels[cls_idx]] = float(p)
            return out

    def predict(self, text: str):
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        return label, proba[label]

    def save(self, out_dir: str | Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / BACKEND_FILE).write_text(json.dumps({"mode": self.mode, "labels": self.labels}, indent=2))
        if self.mode == "pretrained":
            self._hf_model.save_pretrained(str(out_dir))
            self._hf_tokenizer.save_pretrained(str(out_dir))
        else:
            import joblib

            joblib.dump(self._vectorizer, out_dir / "tfidf_vectorizer.joblib")
            joblib.dump(self._clf, out_dir / "sgd_classifier.joblib")

    @classmethod
    def load(cls, in_dir: str | Path) -> "IntentClassifier":
        in_dir = Path(in_dir)
        meta = json.loads((in_dir / BACKEND_FILE).read_text())
        mode, labels = meta["mode"], meta["labels"]
        if mode == "pretrained":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(in_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(in_dir))
            model.eval()
            return cls.from_pretrained_hf(tokenizer, model, labels)
        else:
            import joblib

            vectorizer = joblib.load(in_dir / "tfidf_vectorizer.joblib")
            clf = joblib.load(in_dir / "sgd_classifier.joblib")
            return cls.from_sklearn(vectorizer, clf, labels)
