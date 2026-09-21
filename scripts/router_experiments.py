"""
Router experiment comparison (brief section 4 / DESIGN_DECISIONS.md
"Router experiment comparison table") and the classifier confidence
threshold sweep that justifies config.CLASSIFIER_CONFIDENCE_THRESHOLD.

Compares three policies against a hand-labeled routing test set (the
golden-set cases that carry an `expected_route`, plus additional examples
covering intents/phrasings the golden set doesn't exercise):

  - Router A alone: the fine-tuned classifier's intent -> route mapping,
    used unconditionally (no confidence gating, no hard rules) - "what if
    we always trusted the classifier."
  - Router B alone: the small-LLM router (src/routers.llm_router), used
    unconditionally, with no hard-rule short-circuit - "what if we always
    asked the LLM."
  - Hybrid (production policy): src/routers.hybrid_route - hard rules,
    then confident classifier, then LLM router as a fallback for
    low-confidence cases.

Also sweeps CLASSIFIER_CONFIDENCE_THRESHOLD over a range of values and
reports, for each, how many test examples would be deferred to Router B and
what the resulting hybrid accuracy would be - this is the real sweep behind
the 0.55 default in src/config.py, not a value picked by inspection.

Run: python3 scripts/router_experiments.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import routers
import specialists


def _llm_generate(messages: list[dict]) -> str:
    return specialists.generate_from_support_model(messages, max_new_tokens=60)


def load_test_set() -> list[dict]:
    golden = [json.loads(l) for l in (config.DATA_DIR / "golden_set.jsonl").read_text().splitlines() if l.strip()]
    cases = [{"text": c["prompt"], "gold_route": c["expected_route"], "source": f"golden:{c['id']}"}
              for c in golden if c.get("expected_route")]

    extra = [
        ("I'm locked out after too many failed login attempts.", "support"),
        ("How do I enable multi-factor authentication for my account?", "support"),
        ("Our GPU worker keeps falling back to CPU even though CUDA should be available.", "tools"),
        ("What does QLoRA quantize the base model to?", "support"),
        ("The VPN client can't establish a tunnel to the office network.", "tools"),
        ("Is there a public status page for planned network maintenance?", "support"),
        ("Which minimum version of the client library do we require?", "support"),
        ("The deploy pipeline failed because a container exited immediately on startup.", "tools"),
        ("What's the rate limit for the support API per key?", "support"),
        ("Our ticket queue backlog looks unusually high this week, can you check open tickets?", "tools"),
    ]
    cases += [{"text": t, "gold_route": r, "source": "handlabeled"} for t, r in extra]
    return cases


def eval_router_a_only(cases: list[dict]) -> dict:
    correct, rows = 0, []
    for c in cases:
        pred = routers.classifier_route(c["text"])
        route = routers._route_for_intent(pred["intent"])
        ok = route == c["gold_route"]
        correct += ok
        rows.append({**c, "predicted_route": route, "confidence": pred["confidence"], "correct": ok})
    return {"policy": "router_a_only_unconditional", "accuracy": correct / len(cases), "rows": rows}


def eval_router_b_only(cases: list[dict]) -> dict:
    correct, rows, invalid = 0, [], 0
    for c in cases:
        result = routers.llm_router(c["text"], _llm_generate)
        if not result["valid"]:
            invalid += 1
            route = "support"
        else:
            route = "support" if result["route"] == "support_specialist" else result["route"]
        ok = route == c["gold_route"]
        correct += ok
        rows.append({**c, "predicted_route": route, "llm_valid_json": result["valid"], "correct": ok})
    return {"policy": "router_b_only_unconditional", "accuracy": correct / len(cases),
             "invalid_json_count": invalid, "rows": rows}


def eval_hybrid(cases: list[dict]) -> dict:
    correct, rows = 0, []
    for c in cases:
        result = routers.hybrid_route(c["text"], llm_generate_fn=_llm_generate)
        ok = result["route"] == c["gold_route"]
        correct += ok
        rows.append({**c, "predicted_route": result["route"], "policy_path": result["policy_path"], "correct": ok})
    return {"policy": "hybrid_production", "accuracy": correct / len(cases), "rows": rows}


def threshold_sweep(cases: list[dict], thresholds: list[float]) -> list[dict]:
    results = []
    for t in thresholds:
        correct, deferred_to_llm = 0, 0
        for c in cases:
            hard = routers.rule_first(c["text"])
            if hard:
                route = hard["route"]
            else:
                pred = routers.classifier_route(c["text"])
                if pred["confidence"] >= t:
                    route = routers._route_for_intent(pred["intent"])
                else:
                    deferred_to_llm += 1
                    llm_result = routers.llm_router(c["text"], _llm_generate)
                    if llm_result["valid"]:
                        route = "support" if llm_result["route"] == "support_specialist" else llm_result["route"]
                    else:
                        route = routers._route_for_intent(pred["intent"])
            correct += route == c["gold_route"]
        results.append({
            "threshold": t, "accuracy": correct / len(cases),
            "deferred_to_llm_router": deferred_to_llm, "n": len(cases),
        })
    return results


def main():
    cases = load_test_set()
    print(f"routing test set: {len(cases)} labeled examples "
          f"({sum(1 for c in cases if c['source'].startswith('golden'))} from golden set)")

    t0 = time.time()
    router_a = eval_router_a_only(cases)
    router_b = eval_router_b_only(cases)
    hybrid = eval_hybrid(cases)
    sweep = threshold_sweep(cases, [0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90])
    elapsed = time.time() - t0

    print("\n=== Router comparison ===")
    print(f"{'policy':32s} accuracy")
    for r in (router_a, router_b, hybrid):
        print(f"{r['policy']:32s} {r['accuracy']:.3f}  ({sum(row['correct'] for row in r['rows'])}/{len(cases)})")

    print("\n=== Confidence threshold sweep (hybrid policy) ===")
    print(f"{'threshold':>10s} {'accuracy':>10s} {'deferred_to_llm':>16s}")
    for row in sweep:
        print(f"{row['threshold']:>10.2f} {row['accuracy']:>10.3f} {row['deferred_to_llm_router']:>16d}")

    report = {
        "test_set_size": len(cases),
        "test_set": cases,
        "router_a_only": {k: v for k, v in router_a.items() if k != "rows"} | {"rows": router_a["rows"]},
        "router_b_only": {k: v for k, v in router_b.items() if k != "rows"} | {"rows": router_b["rows"]},
        "hybrid": {k: v for k, v in hybrid.items() if k != "rows"} | {"rows": hybrid["rows"]},
        "threshold_sweep": sweep,
        "chosen_threshold": config.CLASSIFIER_CONFIDENCE_THRESHOLD,
        "elapsed_seconds": round(elapsed, 2),
    }
    (config.REPORTS_DIR / "router_experiments.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote reports/router_experiments.json ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
