"""
TODO 9 — regression test(s) from real error analysis.

The brief asks for at least one regression test written *because* a real
failure was found (not invented up front). Two were found this way while
building and end-to-end testing this project, both traced to a concrete
root cause and fixed - documented in full in DESIGN_DECISIONS.md under
"TODO 9: regression tests from real error analysis". Both are kept here
(rather than picking just one) because they were found independently, at
different layers (span extraction vs. routing), and both regressed a
*required* golden-set case, so collapsing them into one would have hidden
one real bug from this test suite.

Bug 1 - QA span-extraction regression (Model B offline fallback,
src/qa_heuristic.py):
    Question: "According to the deployment guide, which port must be
    exposed?" against the deploy-001 KB doc.
    Found while re-running the brief's section-10 end-to-end scenarios
    through the compiled LangGraph agent (not a unit test - the sentence-
    retrieval and span-extraction unit tests in isolation were passing).
    Two independent, compounding root causes:
      (a) TF-IDF sentence retrieval picked the *wrong* sentence: the
          question's word "deployment" has a rarer / higher-weighted IDF
          across the KB corpus than the actually-relevant word "port", so
          "After deployment, ... HTTP 200 ..." outscored the sentence that
          actually names the port.
      (b) Even given the right sentence, the extractor's local-window
          overlap score for the "port \\d+" candidate came out too low to
          pass its confidence threshold, because the naive suffix-stripping
          stemmer mapped "exposed" -> "expos" but left "expose" (the verb
          form actually in the KB text) unstemmed, so they never matched as
          the same content word.
    Fixed by: (a) ranking best_sentence() primarily by stemmed content-word
    overlap count (falling back to TF-IDF cosine only as a tiebreaker), and
    (b) teaching _content_words() to also register the "silent-e" variant
    of an -ed/-ing/-es stem (expos -> expose) so inflected and base verb
    forms unify. See src/qa_heuristic.py for the full explanation inline.
    This is also golden-set case G08 (data/golden_set.jsonl), a *required*
    case - see tests/test_golden_set.py.

Bug 2 - escalation routing regression (src/routers.py, hard rules):
    Message: "Someone deleted a chunk of customer data from the database by
    mistake." - this is golden-set case G09, also a *required* case.
    Found while running the full golden set end-to-end (again, only visible
    at the graph level, not from routers.py's own narrower unit tests):
    ESCALATE_PHRASES is an exact-substring list, and no phrase in it matched
    this wording - "deleted" and "by mistake" are both present but 44
    characters apart with "customer data from the database" in between, and
    "customer data" itself appears *after* "deleted", not before it. The
    request silently fell through to intent-classifier routing ("tools")
    instead of escalating.
    Fixed by: replacing (for this class of phrasing) proximity/order-
    dependent matching with an order-independent co-occurrence check - a
    destructive verb (delete/drop/wipe/purge/erase/lost/corrupt/expose)
    anywhere in the message together with either an accidental-cause word
    (by mistake/accidentally/...) or a mention of customer/production/user/
    client data. See src/routers.py, `_matches_escalation_cooccurrence`.

Both tests below assert the exact previously-failing input now produces the
correct behavior, and would fail again (loudly) if either fix regresses.
"""
import config
import graph as graph_mod
import qa_heuristic as qh
import routers


def test_qa_extracts_port_number_not_unrelated_http_status():
    """Bug 1 (see module docstring). Before the fix this returned 'HTTP 200'
    (from an unrelated sentence about the /health endpoint) instead of the
    actual answer, 'port 8000'."""
    kb_index = _load_kb_index()
    context = kb_index["deploy-001"]["text"]
    model = _load_qa_heuristic()

    question = "According to the deployment guide, which port must be exposed?"
    answer = model.predict(question, context)

    assert "8000" in answer, f"expected the port number 8000 in the answer, got {answer!r}"
    assert "200" not in answer, f"answer should not contain the unrelated HTTP 200 status, got {answer!r}"


def test_qa_extraction_robust_to_question_phrasing_variants():
    """The same underlying fact, asked three different ways (including the
    brief's own end-to-end test wording and the golden-set G08 wording),
    must all resolve to the same correct span - this is what actually
    verifies the retrieval-ranking fix generalizes rather than special-
    casing one exact sentence."""
    kb_index = _load_kb_index()
    context = kb_index["deploy-001"]["text"]
    model = _load_qa_heuristic()

    for question in [
        "Which port must be exposed?",
        "According to the deployment guide, which port must be exposed?",
        "What port must the FastAPI application expose according to the deployment docs?",
    ]:
        answer = model.predict(question, context)
        assert "8000" in answer, f"question={question!r} -> answer={answer!r}"


def test_escalation_triggers_on_reordered_nonadjacent_wording():
    """Bug 2 (see module docstring). Before the fix, rule_first() returned
    None for this exact golden-set G09 wording because no ESCALATE_PHRASES
    substring matched it, and the request fell through to tool routing
    instead of escalating a real data-loss incident."""
    text = "Someone deleted a chunk of customer data from the database by mistake."
    result = routers.rule_first(text)
    assert result is not None, "expected a hard escalation rule to fire"
    assert result["route"] == "escalate"


def test_escalation_regression_case_end_to_end_through_graph():
    """The full regression, run through the compiled graph exactly as a
    real request would be: correct route, escalate flag set, and an actual
    ticket created - not just the isolated router function."""
    g = graph_mod.get_graph()
    state = g.invoke({
        "user_message": "Someone deleted a chunk of customer data from the database by mistake.",
        "trace_id": "regression-test-g09",
    })
    assert state["route"] == "escalate"
    assert state.get("escalate") is True
    tool_results = state.get("tool_results") or []
    assert any(tr.get("escalated") for tr in tool_results)


def test_new_escalation_rule_does_not_false_positive_on_unrelated_expose_wording():
    """Guard against the *other* direction of error: the previous session
    of work on this project already fixed a false-positive escalation
    trigger on the bare word 'exposed' (a port that 'must be exposed' is
    an ordinary deployment fact, not an incident). The new co-occurrence
    rule must not reintroduce that false positive just because it also
    treats 'expos*' as a destructive verb for the customer-data pairing."""
    text = "According to the deployment guide, which port must be exposed?"
    result = routers.rule_first(text)
    assert result is not None
    assert result["route"] == "qa", f"expected qa (grounded doc lookup), got {result}"


def _load_kb_index() -> dict:
    import json

    return json.loads(config.KB_INDEX_PATH.read_text())


def _load_qa_heuristic():
    backend_path = config.MODELS_DIR / "qa_model" / "backend.json"
    import json

    backend = json.loads(backend_path.read_text()) if backend_path.exists() else {"mode": "pretrained"}
    assert backend["mode"] != "pretrained", (
        "this regression is specific to the offline heuristic QA fallback; "
        "re-check applicability if this environment now has real pretrained weights"
    )
    return qh.QAHeuristicModel.load(config.MODELS_DIR / "qa_model" / "qa_heuristic.joblib")
