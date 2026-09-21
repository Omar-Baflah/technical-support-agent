from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
KB_INDEX_PATH = DATA_DIR / "kb_index.json"
MOCK_DB_PATH = DATA_DIR / "mock_support.db"
PACKAGES_PATH = DATA_DIR / "packages.json"

for _dir in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

INTENT_LABELS = [
    "authentication",
    "network",
    "deployment",
    "database",
    "gpu",
    "api",
    "package",
    "general",
]

TOOL_PREFERRED_INTENTS = {"database", "deployment", "network", "gpu"}

CLASSIFIER_CONFIDENCE_THRESHOLD = float(os.getenv("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.55"))

MODEL_A_GATE = {"macro_f1_min": 0.80, "per_class_recall_min": 0.60}
MODEL_B_GATE = {"em_min": 0.65, "f1_min": 0.80}
MODEL_C_GATE = {"golden_required_pass_rate": 1.0}

SQL_ALLOWED_TABLES = {"tickets"}
SQL_ALLOWED_STATEMENT_PREFIXES = ("select",)

OPENAI_MODEL_ID = os.getenv("OPENAI_MODEL_ID", "tuwaiq-tech-support-agent")
API_KEY = os.getenv("OPENAI_API_KEY", "local-demo-key")

SUPPORT_LLM_BACKEND = os.getenv("SUPPORT_LLM_BACKEND", "local")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
