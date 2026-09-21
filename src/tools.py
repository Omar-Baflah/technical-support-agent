from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

import config

_UPLOADS_DIR = config.DATA_DIR / "uploads"
_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


class _TfidfIndex:
    def __init__(self, kb_index_path: Path):
        self._passages = []
        self._sources = []
        if kb_index_path.exists():
            kb = json.loads(kb_index_path.read_text())
            for doc_id, doc in kb.items():
                self._passages.append(doc["text"])
                self._sources.append({"doc_id": doc_id, "title": doc["title"]})
        self._vectorizer = None
        self._matrix = None
        self._build()

    def _build(self):
        if not self._passages:
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._passages)

    def search(self, query: str, top_k: int = 3):
        if not self._passages or self._vectorizer is None:
            return []
        qvec = self._vectorizer.transform([query])
        sims = (self._matrix @ qvec.T).toarray().ravel()
        ranked = sorted(range(len(sims)), key=lambda i: -sims[i])[:top_k]
        return [
            {
                "doc_id": self._sources[i]["doc_id"],
                "title": self._sources[i]["title"],
                "score": float(sims[i]),
                "text": self._passages[i],
            }
            for i in ranked
            if sims[i] > 0
        ]


_kb_index = _TfidfIndex(config.KB_INDEX_PATH)


@tool
def knowledge_base_search(query: str) -> dict:
    passages = _kb_index.search(query, top_k=3)
    return {"query": query, "passages": passages, "found": len(passages) > 0}


@tool
def documentation_search(query: str) -> dict:
    passages = _kb_index.search(query, top_k=3)
    return {"query": query, "results": passages, "found": len(passages) > 0}


def _connect():
    con = sqlite3.connect(config.MOCK_DB_PATH)
    con.row_factory = sqlite3.Row
    return con


@tool
def ticket_search(query: str) -> dict:
    con = _connect()
    rows = con.execute(
        "SELECT id, title, description, priority, status, resolution FROM tickets "
        "WHERE title LIKE ? OR description LIKE ? ORDER BY id DESC LIMIT 5",
        (f"%{query}%", f"%{query}%"),
    ).fetchall()
    con.close()
    return {"query": query, "tickets": [dict(r) for r in rows]}


@tool
def ticket_create(title: str, description: str, priority: str = "medium") -> dict:
    priority = priority if priority in {"low", "medium", "high", "critical"} else "medium"
    con = _connect()
    cur = con.execute(
        "INSERT INTO tickets (title, description, priority, status) VALUES (?, ?, ?, 'open')",
        (title, description, priority),
    )
    con.commit()
    ticket_id = cur.lastrowid
    con.close()
    return {"ticket_id": ticket_id, "status": "open", "priority": priority}


_HEALTH_REGISTRY = {
    "api": {"status": "healthy", "latency_ms": 42},
    "database": {"status": "degraded", "connections_pct": 91},
    "gpu-worker": {"status": "healthy", "gpu_utilization": 74},
    "qa-model": {"status": "healthy", "latency_ms": 58},
    "support-model": {"status": "healthy", "latency_ms": 120},
}


@tool
def system_health_check(service: str) -> dict:
    return {"service": service, **_HEALTH_REGISTRY.get(service, {"status": "unknown"})}


@tool
def log_analyzer(log_text: str) -> dict:
    lines = log_text.splitlines()
    errors = [x for x in lines if re.search(r"\b(ERROR|FATAL|EXCEPTION)\b", x, re.I)]
    warnings = [x for x in lines if re.search(r"\bWARN(ING)?\b", x, re.I)]
    return {"errors": errors[:20], "warnings": warnings[:20], "error_count": len(errors),
            "warning_count": len(warnings)}


_PACKAGES = json.loads(config.PACKAGES_PATH.read_text()) if config.PACKAGES_PATH.exists() else {}


@tool
def package_lookup(package_name: str, version: str = "") -> dict:
    info = _PACKAGES.get(package_name.lower())
    if not info:
        return {"package": package_name, "found": False}
    result = {"package": package_name, "found": True, **info}
    if version:
        try:
            from packaging.version import Version
            result["meets_minimum"] = Version(version) >= Version(info["min_version"])
        except Exception:
            result["meets_minimum"] = None
    return result


@tool
def sql_query(query: str) -> dict:
    normalized = query.strip().lower()
    if not normalized.startswith(config.SQL_ALLOWED_STATEMENT_PREFIXES):
        return {"ok": False, "error": "Only read-only SELECT statements are permitted."}
    if not any(table in normalized for table in config.SQL_ALLOWED_TABLES):
        return {"ok": False, "error": f"Query must reference an allowlisted table: {config.SQL_ALLOWED_TABLES}"}
    if ";" in normalized.rstrip(";"):
        return {"ok": False, "error": "Multiple statements are not permitted."}
    try:
        con = _connect()
        rows = con.execute(query).fetchall()
        con.close()
        return {"ok": True, "rows": [dict(r) for r in rows]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@tool
def calculator(expression: str) -> dict:
    allowed = set("0123456789.+-*/()% ")
    if not set(expression) <= allowed:
        return {"ok": False, "error": "Unsupported characters"}
    try:
        return {"ok": True, "result": eval(expression, {"__builtins__": {}}, {})}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@tool
def file_search(query: str, path: str = "data/uploads") -> dict:
    base = config.ROOT_DIR / path
    try:
        base_resolved = base.resolve()
        allowed_resolved = _UPLOADS_DIR.resolve()
        if allowed_resolved not in base_resolved.parents and base_resolved != allowed_resolved:
            return {"ok": False, "error": "Access restricted to the uploads directory."}
    except Exception:
        return {"ok": False, "error": "Invalid path."}

    matches = []
    if base_resolved.exists():
        for f in sorted(base_resolved.glob("**/*")):
            if f.is_file():
                try:
                    text = f.read_text(errors="ignore")
                except Exception:
                    continue
                if query.lower() in text.lower():
                    idx = text.lower().find(query.lower())
                    snippet = text[max(0, idx - 60):idx + 60]
                    matches.append({"file": str(f.relative_to(config.ROOT_DIR)), "snippet": snippet})
    return {"ok": True, "query": query, "matches": matches}


@tool
def web_search(query: str) -> dict:
    return {
        "query": query,
        "provider": "mock",
        "results": [],
        "note": "web_search is mocked in this environment (no external search provider configured). "
                 "Wire a real provider (e.g. Bing/Serper) behind this same contract in production.",
    }


@tool
def escalate_to_human(reason: str, evidence: str) -> dict:
    ticket = ticket_create.invoke({
        "title": f"ESCALATION: {reason}",
        "description": evidence,
        "priority": "high",
    })
    return {"escalated": True, "reason": reason, "ticket": ticket}


@tool
def diagnostic_runbook(issue_type: str, service: str, symptom: str) -> dict:
    steps = []
    health = system_health_check.invoke({"service": service})
    steps.append({"step": "health_check", "result": health})

    prior = ticket_search.invoke({"query": symptom})
    steps.append({"step": "prior_tickets", "result": prior})

    kb = knowledge_base_search.invoke({"query": symptom})
    steps.append({"step": "kb_lookup", "result": kb})

    if health.get("status") == "unknown":
        return {"status": "needs_human", "steps": steps}
    return {"status": "diagnostics_complete", "issue_type": issue_type, "steps": steps}


ALL_TOOLS = [
    knowledge_base_search, documentation_search, ticket_search, ticket_create,
    system_health_check, log_analyzer, package_lookup, sql_query, calculator,
    file_search, web_search, escalate_to_human, diagnostic_runbook,
]

assert len(ALL_TOOLS) == 13, "brief requires exactly 13 tool contracts"
