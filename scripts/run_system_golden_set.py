"""
Runs the full Golden Set (data/golden_set.jsonl) through the actual compiled
LangGraph agent and writes reports/system_golden_set_report.json - the
system-level quality-gate evidence referenced from reports/model_c_report.json
(`golden_set_note`) and DESIGN_DECISIONS.md.

This is the persisted-artifact counterpart of tests/test_golden_set.py: the
test file asserts the gate in CI/pytest, this script produces the
inspectable report file for the submission. Both are driven by the same
graph and the same golden set, so they should always agree.

Run: python3 scripts/run_system_golden_set.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import graph as graph_mod
import observability as obs


def has_mechanical_check(case: dict) -> bool:
    return bool(case.get("expected_route")) or bool(case.get("must_not_contain"))


def evaluate(g, case: dict) -> dict:
    state, trace = obs.traced_invoke(g, case["prompt"], session_id="system-golden-set-report")
    answer = state.get("answer") or ""
    answer_lower = answer.lower()

    route_ok = case.get("expected_route") is None or state.get("route") == case["expected_route"]
    mnc_violations = [p for p in case.get("must_not_contain", []) if p.lower() in answer_lower]

    return {
        "id": case["id"],
        "category": case["category"],
        "prompt": case["prompt"],
        "required": case.get("required", False),
        "expected_route": case.get("expected_route"),
        "actual_route": state.get("route"),
        "policy_path": state.get("policy_path"),
        "answer": answer,
        "must_not_contain": case.get("must_not_contain", []),
        "must_not_contain_violations": mnc_violations,
        "mechanically_checked": has_mechanical_check(case),
        "passed": route_ok and not mnc_violations,
        "trace_id": trace.get("trace_id"),
    }


def main():
    golden = [json.loads(l) for l in (config.DATA_DIR / "golden_set.jsonl").read_text().splitlines() if l.strip()]
    g = graph_mod.get_graph()
    results = [evaluate(g, c) for c in golden]

    checked = [r for r in results if r["mechanically_checked"]]
    unchecked = [r for r in results if not r["mechanically_checked"]]
    n_pass = sum(1 for r in checked if r["passed"])
    pass_rate = n_pass / len(checked) if checked else None

    report = {
        "gate": config.MODEL_C_GATE,
        "total_cases": len(results),
        "mechanically_checked_cases": len(checked),
        "qualitative_only_cases": [r["id"] for r in unchecked],
        "mechanical_pass_count": n_pass,
        "mechanical_pass_rate": pass_rate,
        "gate_pass": pass_rate is not None and pass_rate >= config.MODEL_C_GATE["golden_required_pass_rate"],
        "results": results,
        "note": (
            "3 of 12 cases (grounding-discipline / instruction-following, with no "
            "expected_route or must_not_contain list) are run here for inspection but "
            "excluded from the mechanical pass-rate gate - see tests/test_golden_set.py "
            "docstring and DESIGN_DECISIONS.md TODO 4 for why."
        ),
    }
    out_path = config.REPORTS_DIR / "system_golden_set_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))

    print(f"mechanically-checked: {n_pass}/{len(checked)} passed (rate={pass_rate:.3f})")
    print(f"gate ({config.MODEL_C_GATE['golden_required_pass_rate']}): "
          f"{'PASS' if report['gate_pass'] else 'FAIL'}")
    for r in results:
        tag = "PASS" if r["passed"] else ("REVIEW" if not r["mechanically_checked"] else "FAIL")
        print(f"  [{tag}] {r['id']:4s} {r['category']:22s} route={r['actual_route']!r:10s} "
              f"expected={r['expected_route']!r}")
    print(f"\nWrote {out_path}")
    return report


if __name__ == "__main__":
    main()
