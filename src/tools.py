from __future__ import annotations

import ast
import json
import operator
import re
import sqlite3
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

import config
from mock_db import ensure_mock_db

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
    """Search the internal support knowledge base and return the top matching passages."""
    passages = _kb_index.search(query, top_k=3)
    return {"query": query, "passages": passages, "found": len(passages) > 0}


@tool
def documentation_search(query: str) -> dict:
    """Search product documentation for passages relevant to the query."""
    passages = _kb_index.search(query, top_k=3)
    return {"query": query, "results": passages, "found": len(passages) > 0}


def _connect(read_only: bool = False):
    ensure_mock_db(config.MOCK_DB_PATH)
    if read_only:
        con = sqlite3.connect(f"{config.MOCK_DB_PATH.resolve().as_uri()}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(config.MOCK_DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def _select_only_authorizer(action, arg1, arg2, db_name, trigger):
    """SQLite authorizer: allow SELECT, reads of allowlisted tables, and plain functions."""
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in config.SQL_ALLOWED_TABLES else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@tool
def ticket_search(query: str) -> dict:
    """Find up to five past support tickets whose title or description contains the query."""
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
    """Open a new support ticket. Priority is one of low, medium, high or critical."""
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
    """Return the current health status of a named service."""
    return {"service": service, **_HEALTH_REGISTRY.get(service, {"status": "unknown"})}


@tool
def log_analyzer(log_text: str) -> dict:
    """Extract error and warning lines from pasted log text."""
    lines = log_text.splitlines()
    errors = [x for x in lines if re.search(r"\b(ERROR|FATAL|EXCEPTION)\b", x, re.I)]
    warnings = [x for x in lines if re.search(r"\bWARN(ING)?\b", x, re.I)]
    return {"errors": errors[:20], "warnings": warnings[:20], "error_count": len(errors),
            "warning_count": len(warnings)}


_PACKAGES = json.loads(config.PACKAGES_PATH.read_text()) if config.PACKAGES_PATH.exists() else {}


@tool
def package_lookup(package_name: str, version: str = "") -> dict:
    """Look up a package's supported minimum version and check a given version against it."""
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
    """Run a single read-only SELECT statement against the tickets table."""
    # The string checks give friendly errors; the read-only connection and the
    # authorizer are what actually enforce "SELECT on allowlisted tables only".
    normalized = query.strip().lower()
    if not normalized.startswith(config.SQL_ALLOWED_STATEMENT_PREFIXES):
        return {"ok": False, "error": "Only read-only SELECT statements are permitted."}
    if ";" in normalized.rstrip(";"):
        return {"ok": False, "error": "Multiple statements are not permitted."}
    con = _connect(read_only=True)
    try:
        con.set_authorizer(_select_only_authorizer)
        rows = con.execute(query).fetchmany(200)
        return {"ok": True, "rows": [dict(r) for r in rows]}
    except sqlite3.DatabaseError as exc:
        if "not authorized" in str(exc):
            return {"ok": False, "error": f"Query may only read these tables: {sorted(config.SQL_ALLOWED_TABLES)}"}
        return {"ok": False, "error": str(exc)}
    finally:
        con.close()


@tool
def calculator(expression: str) -> dict:
    """Evaluate a basic arithmetic expression (+, -, *, /, %, **, parentheses)."""
    if len(expression) > 200:
        return {"ok": False, "error": "Expression too long"}
    try:
        tree = ast.parse(expression, mode="eval")
        return {"ok": True, "result": _eval_arithmetic(tree.body)}
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return {"ok": False, "error": str(exc) or type(exc).__name__}


_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPONENT = 100
_MAX_MAGNITUDE = 1e100


def _eval_arithmetic(node):
    """Walk a parsed expression, allowing only numbers and arithmetic operators."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_arithmetic(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_arithmetic(node.left), _eval_arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent larger than {_MAX_EXPONENT} is not allowed")
        result = _BIN_OPS[type(node.op)](left, right)
        if abs(result) > _MAX_MAGNITUDE:
            raise ValueError("Result is too large")
        return result
    raise ValueError("Unsupported expression")


@tool
def file_search(query: str, path: str = "data/uploads") -> dict:
    """Search text files in the uploads directory for a substring."""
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
    """Web search placeholder; no external provider is configured, so it returns no results."""
    return {
        "query": query,
        "provider": "mock",
        "results": [],
        "note": "web_search is mocked in this environment (no external search provider configured). "
                 "Wire a real provider (e.g. Bing/Serper) behind this same contract in production.",
    }


@tool
def escalate_to_human(reason: str, evidence: str) -> dict:
    """Escalate to a human engineer by opening a high-priority ticket with the evidence."""
    ticket = ticket_create.invoke({
        "title": f"ESCALATION: {reason}",
        "description": evidence,
        "priority": "high",
    })
    return {"escalated": True, "reason": reason, "ticket": ticket}


@tool
def diagnostic_runbook(issue_type: str, service: str, symptom: str) -> dict:
    """Run the standard diagnostic sequence: health check, prior tickets, then knowledge base lookup."""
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
