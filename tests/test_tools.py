"""
Sanity tests for the 13-tool domain layer (src/tools.py, TODO 7). Each tool
is invoked at least once with a realistic input and checked for a
well-formed structured (dict) result - the contract every tool promises so
the LangGraph agent and Langfuse traces can always inspect what a tool did.
"""
import pytest

import tools


def test_exactly_13_tools_registered():
    assert len(tools.ALL_TOOLS) == 13


def test_knowledge_base_search_finds_relevant_passage():
    result = tools.knowledge_base_search.invoke({"query": "session token expiry MFA"})
    assert result["found"] is True
    assert len(result["passages"]) > 0
    assert "score" in result["passages"][0]


def test_documentation_search_returns_results_key():
    result = tools.documentation_search.invoke({"query": "deployment docker port"})
    assert "results" in result


def test_ticket_create_and_search_round_trip():
    created = tools.ticket_create.invoke({
        "title": "Test ticket from test suite",
        "description": "Created by tests/test_tools.py",
        "priority": "low",
    })
    assert created["status"] == "open"
    assert isinstance(created["ticket_id"], int)

    found = tools.ticket_search.invoke({"query": "Test ticket from test suite"})
    assert any(t["id"] == created["ticket_id"] for t in found["tickets"])


def test_ticket_create_rejects_invalid_priority_by_defaulting():
    created = tools.ticket_create.invoke({
        "title": "bad priority test", "description": "x", "priority": "urgent!!!",
    })
    assert created["priority"] == "medium"


def test_system_health_check_known_and_unknown_service():
    known = tools.system_health_check.invoke({"service": "api"})
    assert known["status"] in {"healthy", "degraded", "unknown"}
    unknown = tools.system_health_check.invoke({"service": "not-a-real-service"})
    assert unknown["status"] == "unknown"


def test_log_analyzer_counts_errors_and_warnings():
    log_text = "INFO ok\nERROR something broke\nWARNING low disk\nFATAL crash\n"
    result = tools.log_analyzer.invoke({"log_text": log_text})
    assert result["error_count"] == 2
    assert result["warning_count"] == 1


def test_package_lookup_known_and_unknown_package():
    result = tools.package_lookup.invoke({"package_name": list(tools._PACKAGES.keys())[0]})
    assert result["found"] is True
    missing = tools.package_lookup.invoke({"package_name": "totally-not-a-real-package"})
    assert missing["found"] is False


def test_package_lookup_version_comparison():
    pkg_name = next(iter(tools._PACKAGES))
    min_version = tools._PACKAGES[pkg_name]["min_version"]
    result = tools.package_lookup.invoke({"package_name": pkg_name, "version": min_version})
    assert result["meets_minimum"] is True


def test_sql_query_allows_select_on_allowlisted_table():
    result = tools.sql_query.invoke({"query": "select id, title from tickets limit 1"})
    assert result["ok"] is True


def test_sql_query_rejects_write_statements():
    result = tools.sql_query.invoke({"query": "DELETE FROM tickets"})
    assert result["ok"] is False


def test_sql_query_rejects_non_allowlisted_table():
    result = tools.sql_query.invoke({"query": "select * from sqlite_master"})
    assert result["ok"] is False


def test_sql_query_rejects_multiple_statements():
    result = tools.sql_query.invoke({"query": "select * from tickets; drop table tickets;"})
    assert result["ok"] is False


def test_calculator_evaluates_safe_expression():
    result = tools.calculator.invoke({"expression": "(2 + 3) * 4"})
    assert result["ok"] is True
    assert result["result"] == 20


def test_calculator_rejects_unsafe_characters():
    result = tools.calculator.invoke({"expression": "__import__('os').system('echo hi')"})
    assert result["ok"] is False


def test_calculator_rejects_huge_exponents():
    # With eval(), "9**9**9" would hang the worker; the AST evaluator refuses it.
    result = tools.calculator.invoke({"expression": "9**9**9"})
    assert result["ok"] is False


def test_calculator_handles_power_and_unary_minus():
    result = tools.calculator.invoke({"expression": "-2 ** 3 + 10 % 4"})
    assert result == {"ok": True, "result": -6}


def test_sql_query_comment_cannot_smuggle_other_tables():
    # The old substring allowlist accepted this because "tickets" appears in the comment.
    result = tools.sql_query.invoke({"query": "select name from sqlite_master -- tickets"})
    assert result["ok"] is False


def test_sql_query_connection_is_read_only():
    import sqlite3

    con = tools._connect(read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM tickets")
    finally:
        con.close()


def test_file_search_finds_uploaded_sample_and_blocks_traversal():
    found = tools.file_search.invoke({"query": "ERROR"})
    assert found["ok"] is True
    blocked = tools.file_search.invoke({"query": "root", "path": "../../etc"})
    assert blocked["ok"] is False


def test_web_search_is_clearly_labeled_mock():
    result = tools.web_search.invoke({"query": "anything"})
    assert result["provider"] == "mock"
    assert result["results"] == []


def test_escalate_to_human_creates_high_priority_ticket():
    result = tools.escalate_to_human.invoke({
        "reason": "test escalation", "evidence": "created by tests/test_tools.py",
    })
    assert result["escalated"] is True
    assert result["ticket"]["priority"] == "high"


def test_diagnostic_runbook_runs_all_steps():
    result = tools.diagnostic_runbook.invoke({
        "issue_type": "database", "service": "database", "symptom": "connection pool exhausted",
    })
    step_names = {s["step"] for s in result["steps"]}
    assert step_names == {"health_check", "prior_tickets", "kb_lookup"}
    assert result["status"] in {"diagnostics_complete", "needs_human"}
