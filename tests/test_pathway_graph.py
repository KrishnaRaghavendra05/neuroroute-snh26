"""Pathway graph (dashboard/pathway_graph.py): trace -> nodes and edges, offline. Every scenario trace is built by
the real pipeline with scripted FIXTURE replies (dashboard/scenarios.py); edge cases use hand-written traces."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import pathway_graph as pg  # noqa: E402
import scenarios  # noqa: E402


@pytest.fixture(scope="module")
def traces():
    return {k: scenarios.run(s) for k, s in scenarios.SCENARIOS.items()}


def graph(trace, **kw):
    return pg.build(trace, provenance=kw.pop("provenance", "offline_fixture"), **kw)


def types(g, executed_only=False):
    return [n["type"] for n in g["nodes"] if not executed_only or n["seq"] is not None]


def by_type(g, t):
    return [n for n in g["nodes"] if n["type"] == t]


# ---- structure invariants, every scenario ------------------------------------------------------------------

@pytest.mark.parametrize("key", list(scenarios.SCENARIOS))
def test_every_scenario_shows_what_it_is_meant_to(traces, key):
    g = graph(traces[key])
    assert all(t in types(g) for t in scenarios.SCENARIOS[key].expect), types(g)
    assert g["nodes"][0]["type"] == "user_input" and g["nodes"][-1]["type"] in pg.TERMINAL_TYPES
    assert sum(n["type"] in pg.TERMINAL_TYPES for n in g["nodes"]) == 1


@pytest.mark.parametrize("key", list(scenarios.SCENARIOS))
def test_executed_path_is_one_sequential_chain(traces, key):
    """No invented parallelism: executed nodes have consecutive execution numbers and columns, each with at
    most one executed edge in and out; nodes that never ran have no execution number and sit off the path."""
    g = graph(traces[key])
    ids = {n["id"] for n in g["nodes"]}
    assert len(ids) == len(g["nodes"])
    ran = [n for n in g["nodes"] if n["seq"] is not None]
    assert [n["seq"] for n in ran] == list(range(1, len(ran) + 1))
    assert [n["col"] for n in ran] == [float(i) for i in range(len(ran))] and all(n["lane"] == 0 for n in ran)
    live = [e for e in g["edges"] if e["executed"]]
    assert all(e["from"] in ids and e["to"] in ids for e in g["edges"])
    assert len(live) == len(ran) - 1
    for n in ran:
        assert sum(e["to"] == n["id"] for e in live) <= 1 and sum(e["from"] == n["id"] for e in live) <= 1
    for n in g["nodes"]:
        if n["seq"] is None:
            assert n["lane"] >= 1 and n["state"] in ("skipped", "blocked", "unavailable")
            assert all(not e["executed"] for e in g["edges"] if n["id"] in (e["from"], e["to"]))


def test_node_order_follows_the_trace(traces):
    g = graph(traces["handbook"])
    assert types(g, executed_only=True) == ["user_input", "complexity_estimator", "knowledge_assessment",
                                            "dynamic_router", "handbook_retrieval", "calculator", "model_small",
                                            "confidence_check", "released_answer"]


def test_confidence_check_follows_its_independent_check(traces):
    order = types(graph(traces["crosscheck"]), executed_only=True)
    assert order.index("model_small") < order.index("independent_check") < order.index("confidence_check")


# ---- never imply an unexecuted model ran -------------------------------------------------------------------

@pytest.mark.parametrize("key", ["reference", "arithmetic", "clarification"])
def test_zero_call_routes_show_the_planned_model_as_skipped(traces, key):
    g = graph(traces[key])
    models = [n for n in g["nodes"] if n["group"] == "model"]
    assert models and all(n["seq"] is None and n["state"] == "skipped" for n in models)
    assert all(n["budget"] is None and "none: this call never ran" in dict(n["facts"]).values() for n in models)
    m = dict((k, v) for k, v, _ in g["metrics"])
    assert m["Model calls (used / allowed)"].startswith("0 /") and m["Models used"] == "none" and m["Output tokens"] == "0"


def test_deterministic_completion_is_its_own_node(traces):
    g = graph(traces["reference"])
    done = by_type(g, "deterministic_completion")[0]
    facts = dict(done["facts"])
    assert done["seq"] is not None and facts["Model calls"] == "0" and facts["Source"] == "trusted reference"
    assert "elements.json#26" in facts["Evidence"] and facts["Validation"] != "none recorded"
    assert any(lk["url"].startswith("https://pubchem.ncbi.nlm.nih.gov") for lk in done["links"])


def test_budget_blocked_call_is_drawn_blocked_never_run():
    t = scenarios.run(scenarios.Scenario("x", "x", "x", "Explain briefly why the sky looks blue during the day.",
                                         scenarios.OPTIMIZED,
                                         answers=(scenarios.Reply("Sunlight scatters", finish="length"),)))
    assert t["stop_code"] == "budget_exhausted"
    g = graph(t)
    blocked = [n for n in g["nodes"] if n["state"] == "blocked"]
    assert len(blocked) == 1 and blocked[0]["seq"] is None and g["terminal"]["type"] == "budget_stop"
    assert ["budget_exhaustion", "A needed call was blocked by the request budget"] in g["evidence"]["flags"]
    assert ["truncation", "At least one call was cut off at its token cap"] in g["evidence"]["flags"]


# ---- retry vs escalation -----------------------------------------------------------------------------------

def test_same_model_retry_is_not_an_escalation(traces):
    g = graph(traces["retry"])
    assert "retry_same_model" in types(g) and "escalation_stronger_model" not in types(g)
    assert [e["kind"] for e in g["edges"] if e["kind"] != "flow"] == ["retry"]
    m = dict((k, v) for k, v, _ in g["metrics"])
    assert (m["Same-model retries"], m["Tier escalations"]) == ("1", "0")
    first = by_type(g, "model_small")[0]
    assert first["state"] == "rejected" and "cut off" in first["badges"]
    assert dict(first["facts"])["Finish reason"] == "length (cut off at the cap)"


def test_stronger_model_escalation(traces):
    g = graph(traces["escalation"])
    esc = by_type(g, "escalation_stronger_model")[0]
    assert dict(esc["facts"])["Role"] == "escalation small → medium" and esc["state"] == "executed"
    assert [e["kind"] for e in g["edges"] if e["kind"] != "flow"] == ["escalation"]
    m = dict((k, v) for k, v, _ in g["metrics"])
    assert (m["Same-model retries"], m["Tier escalations"]) == ("0", "1")
    rej = g["evidence"]["rejected"]
    assert len(rej) == 1 and rej[0]["text"] == "The answer is 110874." and rej[0]["decision"] == "escalate"


def test_rejected_draft_text_is_collapsed_and_never_the_released_answer(traces):
    g = graph(traces["escalation"])
    small = by_type(g, "model_small")[0]
    assert small["texts"] == [{"title": "Rejected draft (not released)", "body": "The answer is 110874.",
                               "collapsed": True}]
    esc = by_type(g, "escalation_stronger_model")[0]
    assert esc["texts"][0]["title"] == "Released answer" and not esc["texts"][0]["collapsed"]


# ---- terminal states ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("key,term", [("direct", "released_answer"), ("clarification", "clarification"),
                                      ("withhold", "withheld_answer")])
def test_terminal_states(traces, key, term):
    g = graph(traces[key])
    assert g["terminal"]["type"] == term


def test_withheld_draft_is_flagged_contradiction(traces):
    g = graph(traces["withhold"])
    ev = g["evidence"]
    assert ev["flags"][0][0] == "contradiction" and ev["independent"]["answer"] == '{"answer": "Roald Amundsen", ' \
                                                                                    '"certain": true}'
    term = g["nodes"][-1]
    assert term["texts"][-1]["title"] == "Withheld draft (not released)" and term["texts"][-1]["collapsed"]


def test_execution_failure_terminal():
    t = {"query": "q", "status": "failed", "stop_code": "step_failed", "steps": [
        {"step": {"kind": "model", "tier": "small", "args": {}}, "status": "failed", "model": "m", "max_tokens": 64,
         "error": "provider timeout", "provider_error": {"category": "timeout", "http_status": None,
                                                         "message": "raw detail never shown"}}]}
    g = graph(t)
    assert g["terminal"]["type"] == "execution_failure"
    node = by_type(g, "model_small")[0]
    assert node["state"] == "failed" and dict(node["facts"])["Provider error"] == "timeout"
    assert "raw detail never shown" not in json.dumps(g)


# ---- budgets and tokens ------------------------------------------------------------------------------------

def test_reasoning_tokens_are_a_subset_never_added(traces):
    g = graph(traces["retry"])
    b = g["budget"]
    assert b["output_reported"] == 128 + 188 and b["reasoning"] == 121 + 181
    for c in b["per_call"]:
        assert c["visible"] == c["output"] - c["reasoning"] and c["reasoning"] <= c["output"]
    m = dict((k, v) for k, v, _ in g["metrics"])
    assert m["Output tokens"] == "316" and m["Reasoning tokens"] == "302"
    assert b["per_call"][0]["utilization"] == 1.0 and b["per_call"][0]["truncated"]


def test_charged_reservation_is_not_reported_usage():
    """A failed call reserves its cap against the budget; the provider reported nothing for it."""
    t = {"query": "q", "status": "failed", "stop_code": "step_failed",
         "budget": {"limits": {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256},
                    "model_calls_used": 1, "output_tokens_charged": 128, "output_tokens_reported": 0,
                    "model_calls_remaining": 1, "output_tokens_remaining": 128},
         "steps": [{"step": {"kind": "model", "tier": "small", "args": {}}, "status": "failed", "model": "m",
                    "max_tokens": 128, "output_tokens": 0, "usage_missing": ["input_tokens", "output_tokens"],
                    "cost_usd": None, "cost_unknown_reason": "missing_usage"}]}
    g = graph(t)
    b = g["budget"]
    # the ledger's 0 is a sum over no reported counts: shown as unavailable, never as "0 reported"
    assert (b["output_reported"], b["output_charged"], b["output_remaining"]) == (None, 128, 128)
    assert b["output_status"] == "unavailable"
    node = by_type(g, "model_small")[0]
    facts = dict(node["facts"])
    assert facts["Output tokens"] == "not reported" and facts["Cost (estimate)"] == "unknown (missing_usage)"
    assert node["budget"]["output"] is None and node["budget"]["utilization"] is None


def test_cost_incomplete_never_shows_zero():
    t = {"query": "q", "status": "complete", "answer": "a", "steps": [], "total_cost_usd": None,
         "priced_cost_usd": 0.0001}
    m = dict((k, (v, n)) for k, v, n in graph(t)["metrics"])
    assert m["Estimated cost"] == ("Estimate incomplete", "known subtotal $0.0001")


# ---- unavailable and partial input -------------------------------------------------------------------------

@pytest.mark.parametrize("trace", [{}, {"steps": None}, {"steps": [None, 3, "x"]}, {"estimate": None, "plan": None},
                                   {"status": "complete", "steps": [{"step": None}]},
                                   {"steps": [{"step": {"kind": "model"}, "status": "ok"}]}])
def test_missing_or_partial_traces_are_safe(trace):
    g = graph(trace)
    assert g["nodes"][0]["type"] == "user_input" and g["nodes"][-1]["type"] in pg.TERMINAL_TYPES
    json.dumps(g)  # serializable for the renderer


def test_missing_estimate_and_plan_are_marked_unavailable():
    g = graph({"query": "q", "status": "failed", "steps": []})
    est, router = by_type(g, "complexity_estimator")[0], by_type(g, "dynamic_router")[0]
    assert est["state"] == router["state"] == "unavailable" and est["seq"] is None and router["seq"] is None
    assert not by_type(g, "knowledge_assessment")


def test_pre_execution_stages_have_no_invented_duration(traces):
    g = graph(traces["direct"])
    for t in ("complexity_estimator", "knowledge_assessment", "dynamic_router", "confidence_check"):
        n = by_type(g, t)[0]
        assert n["duration_ms"] is None and not n["timed"]
    assert by_type(g, "model_small")[0]["timed"]


def test_policy_match_names_only_a_match_on_recorded_settings(traces):
    assert graph(traces["direct"])["policy"]["match"] == "standard"
    assert graph(traces["retry"])["policy"]["match"] == "optimized"
    assert graph(traces["reference"])["policy"]["match"] == "reliable"
    assert graph({"query": "q", "plan": {"steps": []}})["policy"]["match"] == "not recorded"


# ---- compact benchmark traces ------------------------------------------------------------------------------

COMPACT = {"arm": "reliable", "status": "failed", "stop_code": "answer_withheld", "elapsed_ms": 2500.0, "calls": 2,
           "http_attempts": 2, "cost_known_usd": 0.0001,
           "estimate": {"level": "easy", "difficulty": 0.15, "knowledge": {"kind": "named_entity",
                                                                           "evidence_route": "cross_check"}},
           "plan": {"steps": [{"kind": "model", "tier": "small", "args": {}}], "budget": {"max_model_calls": 3},
                    "fact_policy": "knowledge_checks", "completion_policy": "deterministic",
                    "truncation_retry": "same_model_larger_cap", "medium_drafter": "price_dominant",
                    "token_policy": "adaptive_first_call"},
           "executed_steps": [
               {"kind": "model", "tier": "small", "status": "ok", "model": "s", "max_tokens": 128, "finish": "stop",
                "input_tokens": 9, "output_tokens": 40, "reasoning_tokens": 30, "cost_usd": 0.00001,
                "latency_ms": 900, "output": "draft"},
               {"kind": "verify", "tier": "large", "against": "independent_answer", "status": "ok", "model": "l",
                "max_tokens": 256, "finish": "stop", "input_tokens": 9, "output_tokens": 50, "cost_usd": 0.00009,
                "latency_ms": 1500, "check_outcome": None, "output": "{}"}],
           "confidence": {"score": 0.5, "decision": "withhold", "evidence": "insufficient_information",
                          "reasons": ["r"]},
           "knowledge_verification": {"required": True, "method": "independent_answer", "outcome": "inconclusive",
                                      "detail": "d", "released": False},
           "answer": ""}


def test_compact_trace_normalizes_and_marks_absent_fields():
    g = pg.build(COMPACT, provenance="recorded_live")
    assert g["compact"] and g["provenance_label"] == "Recorded live execution"
    assert types(g, executed_only=True)[4:] == ["model_small", "independent_check", "confidence_check",
                                                "withheld_answer"]
    small = by_type(g, "model_small")[0]
    assert dict(small["facts"])["Attempt"] == pg.NOT_IN_EVIDENCE and small["state"] == "rejected"
    m = dict((k, (v, n)) for k, v, n in g["metrics"])
    assert m["Total time"] == ("2,500 ms", "recorded in the benchmark") and m["Model calls (used / allowed)"][0] == "2 / 3"
    assert by_type(g, "independent_check")[0]["state"] == "rejected"
    assert g["policy"]["match"] == "reliable"


# ---- plain text and safe links only ------------------------------------------------------------------------

def test_untrusted_text_stays_plain_and_links_are_http_only():
    evil = '<img src=x onerror=alert(1)><script>alert(2)</script>"\u0000'
    t = {"query": evil, "status": "complete", "answer": evil, "steps": [
        {"step": {"kind": "tool", "tool": "trusted_reference", "args": {}}, "status": "ok", "output": evil,
         "source_urls": ["javascript:alert(1)", "https://example.org/ok", "data:text/html,<b>", "http://a b"],
         "evidence": {"answer": evil, "source_urls": ["vbscript:x", "https://example.org/ok"]}}]}
    g = graph(t)
    blob = json.dumps(g)
    assert "\\u0000" not in blob  # control characters dropped
    ref = by_type(g, "trusted_reference")[0]
    assert [lk["url"] for lk in ref["links"]] == ["https://example.org/ok"]
    assert g["evidence"]["sources"][0]["urls"] == ["https://example.org/ok"]
    # the text itself is carried verbatim (renderers insert it as text, never as markup)
    assert ref["texts"][0]["body"] == evil.replace("\u0000", "")


def test_long_text_is_capped():
    g = graph({"query": "x" * 10000, "steps": []})
    body = g["nodes"][0]["texts"][0]["body"]
    assert len(body) == pg.MAX_TEXT + 1 and body.endswith("…")


def test_graph_does_not_mutate_the_trace(traces):
    t = copy.deepcopy(traces["escalation"])
    graph(t)
    assert t == traces["escalation"]
