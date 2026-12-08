"""Trace-display honesty: token totals show only what the provider reported, and an answer is labelled
deterministic only with evidence of a deterministic completion. Fully offline: traces come from the real
executor driven by scripted FIXTURE providers (dashboard/scenarios.py), hand-written FIXTURE traces, or the
packaged v6 compact traces; Live Ask posts go through a mock transport."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_view  # noqa: E402
import pathway_graph as pg  # noqa: E402
import pathway_view  # noqa: E402
import scenarios as S  # noqa: E402
from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.models.gateway import Gateway, ProviderReply  # noqa: E402
from neuroroute.planning import plan_request  # noqa: E402
from strip_helpers import components, html_text, metric_notes, metric_strip  # noqa: E402
from test_live_ask_budget import ask, budget, calls, canned, table_with  # noqa: E402,F401

TRACES = ROOT / "demo_data" / "benchmark_v6" / "traces"
MONA = "Who painted the Mona Lisa?"
MULT = "What is 2359 * 47?"


# ---- offline traces from the real executor ----------------------------------------------------------------

class FailingProvider(S.ScriptedProvider):
    """Every call raises: the executor stores 0 placeholders and lists both counts in usage_missing."""
    def complete(self, model, messages, *, max_tokens, temperature):
        raise RuntimeError("provider timeout (FIXTURE)")


class UsageProvider(S.ScriptedProvider):
    """Answer calls return scripted (text, input_tokens, output_tokens); None means the provider sent no count."""
    def __init__(self, sc, replies):
        super().__init__(sc)
        self.replies = list(replies)

    def complete(self, model, messages, *, max_tokens, temperature):
        if messages[0].content.startswith("You check another model's draft") or not self.replies:
            return super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)
        text, i, o = self.replies.pop(0)
        self.calls.append(model)
        return ProviderReply(text, i, o, "stop")


def run(question, provider_cls, *args):
    provider = provider_cls(S.Scenario("t", "t", "t", question, S.STANDARD), *args)
    gw = Gateway(provider, S.SETTINGS)
    est = estimate(question)
    plan = plan_request(est, "auto", gw.spec, S.STANDARD)
    t = execute(gw, question, plan, retriever=S.get_retriever(), tools=dict(S.TOOLS), estimate=est,
                references=S.get_references())
    return json.loads(t.model_dump_json())


@pytest.fixture(scope="module")
def failed():
    return run(MONA, FailingProvider)


@pytest.fixture(scope="module")
def partial():
    return run(MULT, UsageProvider, [("The answer is 110874.", None, None), ("The answer is 110873.", 20, 9)])


@pytest.fixture(scope="module")
def zero_reported():
    return run(MONA, UsageProvider, [("Leonardo da Vinci painted the Mona Lisa.", 0, 0)])


@pytest.fixture(scope="module")
def zero_call():
    return S.run(S.SCENARIOS["reference"])


NO_STEPS = {"query": MONA, "answer": "Leonardo da Vinci painted the Mona Lisa.", "status": "complete", "steps": []}


def strip(g):
    return {k: (v, n) for k, v, n in g["metrics"]}


def node_types(g):
    return [n["type"] for n in g["nodes"] if n["seq"]]


def compact(name, arm="reliable"):
    d = json.loads((TRACES / name).read_text(encoding="utf-8"))
    return pg.from_compact(d[arm], d["question"])


# ---- 1. token totals: the graph data ----------------------------------------------------------------------

def test_failed_call_placeholders_are_not_reported_usage(failed):
    step = next(s for s in failed["steps"] if s["step"]["kind"] == "model")
    assert (step["status"], step["output_tokens"], step["input_tokens"]) == ("failed", 0, 0)  # stored placeholders
    assert set(step["usage_missing"]) == {"input_tokens", "output_tokens"}
    g = pg.build(failed, provenance="new_live")
    m = strip(g)
    assert m["Input tokens"] == ("unavailable", "not reported by the provider (1 call)")
    assert m["Output tokens"] == ("unavailable", "not reported by the provider (1 call)")
    b = g["budget"]
    assert b["output_status"] == "unavailable" and b["output_reported"] is None
    assert b["output_charged"] == 128  # the reservation is still shown, separately from reported usage
    facts = dict(next(n for n in g["nodes"] if n["type"] == "model_small")["facts"])
    assert facts["Input tokens"] == facts["Output tokens"] == "not reported"
    assert [c["output"] for c in b["per_call"]] == [None]


def test_partial_usage_across_two_calls_is_a_labelled_subtotal(partial):
    ran = [s for s in partial["steps"] if s["step"]["kind"] == "model" and s["status"] == "ok"]
    assert [s["usage_missing"] for s in ran] == [["input_tokens", "output_tokens"], []]
    g = pg.build(partial, provenance="new_live")
    m = strip(g)
    assert m["Input tokens"] == ("20 known", "incomplete: 1 of 2 calls did not report input tokens")
    assert m["Output tokens"] == ("9 known", "incomplete: 1 of 2 calls did not report output tokens")
    b = g["budget"]
    assert (b["output_status"], b["output_reported"], b["output_calls_missing"], b["output_calls"]) == ("partial", 9, 1, 2)
    assert [c["output"] for c in b["per_call"]] == [None, 9]


def test_explicitly_reported_zero_is_kept(zero_reported):
    step = next(s for s in zero_reported["steps"] if s["step"]["kind"] == "model")
    assert (step["output_tokens"], step["usage_missing"]) == (0, [])
    g = pg.build(zero_reported, provenance="new_live")
    m = strip(g)
    assert m["Input tokens"] == m["Output tokens"] == ("0", "provider-reported")
    assert (g["budget"]["output_status"], g["budget"]["output_reported"]) == ("complete", 0)
    facts = dict(next(n for n in g["nodes"] if n["type"] == "model_small")["facts"])
    assert facts["Output tokens"] == "0"


def test_confirmed_zero_call_route_shows_zero_tokens(zero_call):
    g = pg.build(zero_call, provenance="new_live")
    m = strip(g)
    assert m["Input tokens"] == m["Output tokens"] == ("0", "no model call reached the provider")
    assert m["Verification calls"][1] == "outcome: deterministic validation"
    assert (g["budget"]["output_status"], g["budget"]["output_reported"]) == ("none", 0)
    assert "deterministic_completion" in node_types(g)


def test_older_trace_without_token_fields_says_not_recorded():
    t = {"query": "q", "status": "complete", "answer": "x",
         "budget": {"limits": {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256},
                    "model_calls_used": 1, "output_tokens_charged": 9},
         "steps": [{"step": {"kind": "model", "tier": "small"}, "status": "ok", "output": "x", "model": "m"}]}
    m = strip(pg.build(t))
    assert m["Output tokens"] == ("unavailable", "not recorded in this trace")
    assert pg.budget(t)["output_status"] == "not_recorded"


# ---- 2. deterministic label needs evidence: the graph data ------------------------------------------------

def test_answer_without_steps_or_completion_is_not_called_deterministic():
    g = pg.build(dict(NO_STEPS), provenance="new_live")
    types = node_types(g)
    assert "deterministic_completion" not in types and types == ["user_input", "execution_unavailable", "released_answer"]
    assert g["terminal"]["type"] == "released_answer"
    m = strip(g)
    assert m["Verification calls"] == ("unavailable", "outcome: not recorded")
    assert m["Model calls (used / allowed)"] == ("unavailable", "no execution record in this trace")
    assert m["Input tokens"][0] == m["Output tokens"][0] == "unavailable"
    assert "deterministic validation" not in json.dumps(g)
    assert g["evidence"]["completion"] is None
    assert "execution_unavailable" in [f[0] for f in g["evidence"]["flags"]]
    assert g["evidence"]["execution_recorded"] is False and g["replay"]["recorded_ms"] is None
    assert (g["budget"]["output_status"], g["budget"]["calls_used"]) == ("unknown", None)


def test_outcome_card_keeps_the_answer_and_says_execution_is_unavailable():
    t = dict(NO_STEPS)
    out = pathway_view.outcome_html(t, pg.build(t, provenance="new_live"))
    assert "Leonardo da Vinci painted the Mona Lisa." in out and "Answer released" in out
    assert "Execution details unavailable" in out and "without a model call" not in out


@pytest.mark.parametrize("name", ["1_kp-e7.json", "2_kp-u1.json"])
def test_packaged_zero_call_answers_stay_deterministic(name):
    t = compact(name)
    assert "completion" not in t  # the compact v6 format omits the completion record
    g = pg.build(t, provenance="recorded_live")
    assert node_types(g)[-2:] == ["deterministic_completion", "released_answer"]
    node = next(n for n in g["nodes"] if n["type"] == "deterministic_completion")
    facts = dict(node["facts"])
    assert facts["Source"] == "trusted reference" and facts["Completion record"] == "not in the packaged evidence"
    assert facts["Validation"].startswith("re-running the tool")
    assert strip(g)["Verification calls"][1] == "outcome: deterministic validation"
    assert strip(g)["Output tokens"] == ("0", "no model call reached the provider")
    assert "execution_unavailable" not in node_types(g)


def test_compact_answer_with_omitted_fields_still_needs_validation():
    d = json.loads((TRACES / "1_kp-e7.json").read_text(encoding="utf-8"))["reliable"]
    slim = {k: v for k, v in d.items() if k not in ("cost_known_usd", "http_attempts", "elapsed_ms", "estimate",
                                                   "knowledge_verification", "outcome_frozen_grading")}
    slim["executed_steps"] = [{k: v for k, v in e.items() if v is not None} for e in d["executed_steps"]]
    assert "deterministic_completion" in node_types(pg.build(pg.from_compact(slim, "q")))
    unvalidated = dict(slim, confidence=dict(slim["confidence"], reasons=[r for r in slim["confidence"]["reasons"]
                                                                         if not r.startswith("validated:")]))
    g = pg.build(pg.from_compact(unvalidated, "q"))
    assert "deterministic_completion" not in node_types(g)
    assert strip(g)["Verification calls"][1] != "outcome: deterministic validation"


def test_recorded_clarification_stays_a_clarification():
    g = pg.build(compact("3_kp-c2.json"), provenance="recorded_live")
    assert g["terminal"]["type"] == "clarification" and "deterministic_completion" not in node_types(g)
    assert "execution_unavailable" not in node_types(g)


# ---- 3. the visible labels on Live Ask --------------------------------------------------------------------

def test_live_ask_failed_call_shows_unavailable_tokens(canned, failed):
    canned(failed)
    at = ask(MONA)
    m, notes = metric_strip(at), metric_notes(at)
    assert (m["Input tokens"], m["Output tokens"]) == ("unavailable", "unavailable")
    assert notes["Output tokens"] == "not reported by the provider (1 call)"
    assert budget(at)["Output tokens reported"] == ("unavailable: the provider reported no output count for the "
                                                    "call (128 charged against the budget)")
    assert list(calls(at)["tokens reported"]) == ["not reported"]
    g = components(at)[0]["data"]["graph"]
    assert g["budget"]["output_reported"] is None


def test_live_ask_partial_usage_shows_known_subtotal(canned, partial):
    canned(partial)
    at = ask(MULT)
    m, notes = metric_strip(at), metric_notes(at)
    assert (m["Input tokens"], m["Output tokens"]) == ("20 known", "9 known")
    assert notes["Output tokens"] == "incomplete: 1 of 2 calls did not report output tokens"
    assert budget(at)["Output tokens reported"].startswith(
        "9 known; incomplete: 1 of 2 calls did not report output tokens (")
    assert list(calls(at)["tokens reported"]) == ["not reported", "9"]


def test_live_ask_explicit_zero_and_zero_call(canned, zero_reported, zero_call):
    canned(zero_reported)
    at = ask(MONA)
    assert (metric_strip(at)["Output tokens"], metric_notes(at)["Output tokens"]) == ("0", "provider-reported")
    assert budget(at)["Output tokens reported"].startswith("0 reported by the provider")
    canned(zero_call)
    at = ask("Which element has the symbol Fe?")
    assert (metric_strip(at)["Output tokens"], metric_notes(at)["Output tokens"]) == (
        "0", "no model call reached the provider")
    assert budget(at)["Output tokens reported"].startswith("0 (no model call reached the provider)")
    assert "deterministic_completion" in node_types(components(at)[0]["data"]["graph"])


def test_live_ask_answer_without_steps_is_shown_but_not_labelled_deterministic(canned):
    canned(dict(NO_STEPS))
    at = ask(MONA)
    assert any("Leonardo da Vinci painted the Mona Lisa." in s.value for s in at.success)
    text = html_text(at) + " ".join(c.value for c in at.caption) + " ".join(m.value for m in at.markdown)
    assert any(c.value.startswith("Execution details unavailable: the response recorded no steps") for c in at.caption)
    assert "nswered without a model call" not in text and "deterministic validation" not in text
    m, notes = metric_strip(at), metric_notes(at)
    assert m["Model calls (used / allowed)"] == "unavailable" and notes["Verification calls"] == "outcome: not recorded"
    assert m["Output tokens"] == "unavailable"
    assert (m["Models used"], notes["Models used"]) == ("unavailable", "no execution record in this trace")
    assert (m["Estimated cost"], notes["Estimated cost"]) == ("unavailable", "no execution record in this trace")
    assert any(c.value == "Cost unavailable: the response recorded no execution steps." for c in at.caption)
    assert any(m.value == "**Evidence:** unavailable: the response recorded no execution steps" for m in at.markdown)
    assert "some call's cost is unknown" not in text + " ".join(c.value for c in at.caption)
    g = components(at)[0]["data"]["graph"]
    assert "deterministic_completion" not in node_types(g) and "execution_unavailable" in node_types(g)
    t = table_with(at, "aspect")
    why = dict(zip(t.index if t.index.name == "aspect" else t["aspect"], t["detail"]))
    assert why["Deterministic or model"] == "unavailable: the response recorded no execution steps"
    assert not any(v.startswith("deterministic") for v in why.values())


def test_why_rows_keep_their_wording_for_traces_with_steps_or_no_answer(failed):
    rows = {r["aspect"]: r["detail"] for r in live_view.why_rows(failed)}
    assert rows["Deterministic or model"] == "model (1 answer call)"  # the attempted call is still shown
    rows = {r["aspect"]: r["detail"] for r in live_view.why_rows({"query": "q", "status": "failed", "steps": []})}
    assert rows["Deterministic or model"] == "no answer was produced"
