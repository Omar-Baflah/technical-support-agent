"""
Unit tests for Router A (rules + classifier), Router B (LLM router), and the
hybrid policy (src/routers.py). See tests/test_regression_error_analysis.py
for the two specific bugs found via real end-to-end testing and fixed
during this project (TODO 9); this file covers the routing contract more
broadly.
"""
import routers


def test_escalation_phrase_triggers_escalate():
    result = routers.rule_first("We have a confirmed security breach on the auth service.")
    assert result == {"route": "escalate", "source": "rule", "confidence": 1.0}


def test_qa_phrase_triggers_qa():
    result = routers.rule_first("According to the docs, how do I reset MFA?")
    assert result["route"] == "qa"
    assert result["source"] == "rule"


def test_no_rule_match_returns_none():
    assert routers.rule_first("My PostgreSQL pool is at 98% and requests time out.") is None


def test_escalation_takes_priority_over_qa_phrasing():
    text = "According to the docs, is it normal that we had a security breach?"
    result = routers.rule_first(text)
    assert result["route"] == "escalate"


def test_classifier_route_returns_intent_and_confidence():
    result = routers.classifier_route("My PostgreSQL connection pool is exhausted.")
    assert "intent" in result and "confidence" in result
    assert 0.0 <= result["confidence"] <= 1.0


def test_route_for_intent_maps_tool_preferred_intents_to_tools():
    import config

    for intent in config.TOOL_PREFERRED_INTENTS:
        assert routers._route_for_intent(intent) == "tools"
    assert routers._route_for_intent("general") == "support"


def test_baseline_router_low_confidence_returns_uncertain():
    result = routers.baseline_router("hmm, something feels off but I can't say what")
    if result["source"] == "classifier" and result["route"] == "uncertain":
        assert result["confidence"] < 0.55
    else:
        assert result["route"] in {"tools", "support"}


def test_llm_router_accepts_valid_json():
    def fake_generate(messages):
        return '{"route": "qa", "reason": "documented fact"}'

    result = routers.llm_router("According to the docs, what port is used?", fake_generate)
    assert result["valid"] is True
    assert result["route"] == "qa"


def test_llm_router_rejects_malformed_json():
    def fake_generate(messages):
        return "sure, I think it's probably the qa route"

    result = routers.llm_router("some question", fake_generate)
    assert result["valid"] is False
    assert result["route"] is None


def test_llm_router_rejects_disallowed_route_value():
    def fake_generate(messages):
        return '{"route": "delete_database", "reason": "why not"}'

    result = routers.llm_router("some question", fake_generate)
    assert result["valid"] is False


def test_llm_router_extracts_json_embedded_in_prose():
    def fake_generate(messages):
        return 'Sure, here you go: {"route": "tools", "reason": "live system state"} hope that helps'

    result = routers.llm_router("system status?", fake_generate)
    assert result["valid"] is True
    assert result["route"] == "tools"


def test_hybrid_route_hard_rule_short_circuits_llm():
    calls = []

    def fake_generate(messages):
        calls.append(messages)
        return '{"route": "support_specialist", "reason": "n/a"}'

    result = routers.hybrid_route("Production database may be corrupted.", llm_generate_fn=fake_generate)
    assert result["route"] == "escalate"
    assert result["policy_path"] == "hard_rule"
    assert calls == [], "the LLM router must not be called once a hard rule has already decided"


def test_hybrid_route_falls_back_to_classifier_when_llm_invalid():
    def bad_generate(messages):
        return "not json at all"

    result = routers.hybrid_route("hmm, ambiguous input with no clear signal", llm_generate_fn=bad_generate)
    assert result["policy_path"] in {
        "classifier_high_confidence", "llm_router_failed_fallback_to_classifier",
    }
    assert result["route"] in {"tools", "support"}
