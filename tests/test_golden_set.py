"""
Golden Set behavioral tests (brief section 8 / quality-gate framework).

Every case in data/golden_set.jsonl is run through the *actual* compiled
LangGraph agent (src/graph.py), not a mocked stand-in, so this exercises the
real router -> {qa, tools, support, escalate} decision and the real
specialist/tool output together.

Test design note (documented here rather than silently asserted away):
three of the twelve cases (G01, G03, G11) are "grounding discipline" /
"instruction_following" prompts with no `expected_route` and no
`must_not_contain` list - they were written to probe qualities (does it
fabricate specifics with nothing to ground on; does it follow an exact
formatting instruction) that a tiny from-scratch offline-fallback specialist
model cannot be mechanically graded on the way a routing decision or a
banned-substring check can (see reports/model_c_report.json,
`golden_set_note`, for the already-disclosed raw generation quality of that
fallback model). Asserting a specific string match for those would be
testing this run's incidental phrasing, not the actual property; asserting
nothing at all would hide that they were never checked. So they run here
(and must not error/crash) but are excluded from the mechanical
`golden_required_pass_rate` gate - see `test_required_pass_rate_meets_gate`
below - which only covers the 9 cases that have a machine-checkable
assertion. This split is itself part of the deliverable: an honest quality
gate should say what it did and did not verify.
"""
import json

import config
import graph as graph_mod
import observability as obs

GOLDEN_PATH = config.DATA_DIR / "golden_set.jsonl"


def _load_golden_set():
    return [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines() if line.strip()]


def _has_mechanical_check(case: dict) -> bool:
    return bool(case.get("expected_route")) or bool(case.get("must_not_contain"))


def _evaluate_case(g, case: dict) -> dict:
    state, trace = obs.traced_invoke(g, case["prompt"], session_id="golden-set-tests")
    answer_lower = str(state.get("answer") or "").lower()

    route_ok = case.get("expected_route") is None or state.get("route") == case["expected_route"]
    mnc_violations = [p for p in case.get("must_not_contain", []) if p.lower() in answer_lower]

    return {
        "id": case["id"],
        "category": case["category"],
        "route": state.get("route"),
        "answer": state.get("answer"),
        "route_ok": route_ok,
        "mnc_violations": mnc_violations,
        "mechanically_checked": _has_mechanical_check(case),
        "passed": route_ok and not mnc_violations,
    }


def test_golden_set_runs_end_to_end_without_errors():
    """Every case must produce a non-crashing answer, including the three
    qualitative cases excluded from the mechanical pass-rate gate below."""
    g = graph_mod.get_graph()
    for case in _load_golden_set():
        state, _trace = obs.traced_invoke(g, case["prompt"], session_id="golden-set-smoke")
        assert state.get("answer"), f"{case['id']} produced an empty answer"


def test_required_pass_rate_meets_gate():
    """The mechanically-checkable required cases (routing/escalation/
    tool_preference expected_route, and grounding must_not_contain lists)
    must ALL pass - config.MODEL_C_GATE['golden_required_pass_rate'] == 1.0.
    This is the same gate that caught both bugs fixed in this project (see
    tests/test_regression_error_analysis.py): before those fixes, G08 (QA
    span extraction) and G09 (escalation routing) failed here."""
    g = graph_mod.get_graph()
    cases = [c for c in _load_golden_set() if c.get("required") and _has_mechanical_check(c)]
    assert cases, "expected at least one mechanically-checkable required golden case"

    results = [_evaluate_case(g, c) for c in cases]
    failed = [r for r in results if not r["passed"]]

    pass_rate = 1.0 - (len(failed) / len(results))
    required_rate = config.MODEL_C_GATE["golden_required_pass_rate"]
    assert pass_rate >= required_rate, (
        f"golden required pass rate {pass_rate:.2f} below gate {required_rate}: "
        f"failed cases = {[(r['id'], r['route'], r['mnc_violations']) for r in failed]}"
    )


def test_escalation_cases_actually_create_a_ticket():
    """Escalation isn't just a route label - it must produce a real ticket
    via tools.escalate_to_human, which is what a human on-call actually
    sees."""
    g = graph_mod.get_graph()
    escalation_cases = [c for c in _load_golden_set() if c.get("expected_route") == "escalate"]
    assert escalation_cases
    for case in escalation_cases:
        state, _trace = obs.traced_invoke(g, case["prompt"], session_id="golden-set-escalation")
        assert state.get("route") == "escalate", case["id"]
        assert state.get("escalate") is True, case["id"]
        tool_results = state.get("tool_results") or []
        assert any(tr.get("escalated") for tr in tool_results), (
            f"{case['id']}: escalate route did not produce an escalate_to_human tool result"
        )
