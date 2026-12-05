"""Provider-reported output truncation (finish_reason "length") through POST /ask.

The real GroqProvider response parser runs over an offline httpx.MockTransport: no
request leaves the process. Every reply, finish_reason and usage count here is
SIMULATED fixture data (the live pilot did not record finish_reason). Costs are
estimates from the configured list rates."""
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from neuroroute import confidence
from neuroroute.api import TOOLS, app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.models.groq_provider import GroqProvider
from neuroroute.router import route
from neuroroute.schemas import Trace
from neuroroute.tools.retrieval import LocalRetriever

ROOT = Path(__file__).resolve().parent.parent
if "benchmark" in sys.modules:
    bm = sys.modules["benchmark"]
else:
    _spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    bm = importlib.util.module_from_spec(_spec)
    sys.modules["benchmark"] = bm
    _spec.loader.exec_module(bm)

BASE = "https://groq.invalid/openai/v1"  # never resolved: the mock transport answers in-process
SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture", groq_base_url=BASE,
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
RATES = {SMALL: (0.17, 0.36), MEDIUM: (0.80, 4.00), LARGE: (0.33, 0.71)}
PROMPT = 242

DORM = "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"
RISKY = "Is it safe to take ibuprofen with warfarin?"
CUT = ("According to the campus handbook, the standard double‑room dorm fee is **$1,450 per semester**.  \n"
       "For three semesters the total fee would be:\n\n$1,450 × 3 = **$4,350")   # live draft's ending
CUT_AGAIN = "The double-room fee is $1,450 per semester. Over three semesters that is $1,450 × 3 = $4,350, which"
COMPLETE = ("The standard double-room fee is $1,450 per semester, so three semesters cost "
            "$1,450 × 3 = $4,350 [housing.md#dorm-fees].")
RISK_ANSWER = "Combining ibuprofen with warfarin raises bleeding risk; ask a clinician before taking both."
SUPPORTED = '{"verdict": "supported", "reason": "fixture: matches the known interaction"}'
CAP = None  # completion_tokens equal to the max_tokens sent with that call
OMIT = object()  # leave finish_reason out of the response entirely


def cost(model, out, inp=PROMPT):
    pin, pout = RATES[model]
    return (inp * pin + out * pout) / 1e6


def scripted_groq(*replies):
    """Real GroqProvider; each reply is (text, finish_reason | OMIT, completion_tokens | CAP)."""
    queue, sent, prompts = list(replies), [], []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append((body["model"], body["max_tokens"]))
        prompts.append(body["messages"][-1]["content"] if body["messages"] else "")
        text, finish, tokens = queue.pop(0)
        choice = {"index": 0, "message": {"role": "assistant", "content": text}}
        if finish is not OMIT:
            choice["finish_reason"] = finish
        out = body["max_tokens"] if tokens is CAP else tokens
        return httpx.Response(200, json={"choices": [choice], "usage": {"prompt_tokens": PROMPT,
                                                                         "completion_tokens": out}})

    p = GroqProvider(S)
    p.client = httpx.Client(base_url=BASE, transport=httpx.MockTransport(handler))
    p.sent, p.queue, p.prompts = sent, queue, prompts
    return p


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, query, *replies):
    p = scripted_groq(*replies)
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(p, S))
    r = client.post("/ask", json={"query": query})
    assert r.status_code == 200, r.text
    assert p.queue == [], "every scripted reply was used"
    return r.json(), p.sent


def calls(t):
    return [s for s in t["steps"] if s["step"]["kind"] in ("model", "verify")]


# ---- adaptive path -------------------------------------------------------------------------------

def test_before_fix_shape_cut_off_draft_with_agreeing_calculator_is_not_released(client):
    """The live dorm draft's ending; the calculator agrees with $4,350, yet the draft is cut off."""
    t, sent = ask(client, DORM, (CUT, "length", CAP), (COMPLETE, "stop", 90))
    first, second = calls(t)
    assert first["finish_reason"] == "length" and first["output"] == CUT  # original draft kept on its step
    assert first["output_tokens"] == first["max_tokens"] == 128
    a = first["assessment"]
    assert a["decision"] == "escalate"
    assert a["reasons"][0] == ("incomplete draft: it was cut off at its output-token cap (provider "
                               "finish_reason=length, 128 of 128 output tokens); a cut-off draft is never released")
    assert any("matches the calculator result 4350" in r for r in a["reasons"])  # agreement did not save it


def test_truncated_draft_then_complete_correction(client):
    t, sent = ask(client, DORM, (CUT, "length", CAP), (COMPLETE, "stop", 90))
    assert sent == [(SMALL, 128), (MEDIUM, 128)]
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == COMPLETE
    assert t["escalations"] == 1 and t["draft"] == ""
    first, second = calls(t)
    assert second["attempt"] == 1 and second["finish_reason"] == "stop" and second["assessment"]["decision"] == "accept"
    assert second["trigger"].startswith("attempt 0 (small, openai/gpt-oss-20b) rejected: incomplete draft: "
                                        "it was cut off at its output-token cap")
    b = t["budget"]
    assert b["model_calls_used"] == 2 and b["output_tokens_charged"] == 128 + 90 == b["output_tokens_reported"]
    assert first["cost_usd"] == pytest.approx(cost(SMALL, 128)) and second["cost_usd"] == pytest.approx(cost(MEDIUM, 90))
    assert t["total_cost_usd"] == pytest.approx(cost(SMALL, 128) + cost(MEDIUM, 90))


def test_repeated_truncation_ends_with_no_released_answer(client):
    t, sent = ask(client, DORM, (CUT, "length", CAP), (CUT_AGAIN, "length", CAP))
    assert sent == [(SMALL, 128), (MEDIUM, 128)]  # the large escalation never reached the provider
    assert t["status"] == "budget_exhausted" and t["stop_code"] == "budget_exhausted"
    assert t["answer"] == "" and t["draft"] == CUT_AGAIN and t["escalations"] == 1
    first, second, blocked = calls(t)
    assert first["output"] == CUT and second["output"] == CUT_AGAIN  # both drafts preserved with their usage
    assert [s["finish_reason"] for s in (first, second)] == ["length", "length"]
    assert blocked["step"]["tier"] == "large" and blocked["status"] == "budget_exhausted"
    assert blocked["max_tokens"] is None and blocked["cost_usd"] == 0.0 and blocked["finish_reason"] is None
    assert t["stop_reason"].startswith("escalation to large blocked: model-call limit reached (2/2 calls used); "
                                       "latest draft (attempt 1) rejected: incomplete draft: it was cut off")
    b = t["budget"]
    assert b["model_calls_used"] == 2 and b["output_tokens_charged"] == 256 == b["limits"]["max_output_tokens"]
    assert t["total_cost_usd"] == pytest.approx(cost(SMALL, 128) + cost(MEDIUM, 128))


def test_complete_answer_stopping_exactly_at_the_cap_is_checked_as_usual(client):
    t, sent = ask(client, DORM, (COMPLETE, "stop", CAP))
    assert sent == [(SMALL, 128)]
    (only,) = calls(t)
    assert only["finish_reason"] == "stop" and only["output_tokens"] == only["max_tokens"] == 128
    assert t["status"] == "complete" and t["answer"] == COMPLETE and t["escalations"] == 0
    assert t["assessment"]["decision"] == "accept" and t["assessment"]["score"] == 0.9
    assert not any("cut off" in r for r in t["assessment"]["reasons"])
    assert t["budget"]["output_tokens_charged"] == 128 and t["total_cost_usd"] == pytest.approx(cost(SMALL, 128))


@pytest.mark.parametrize("finish", [OMIT, None, "", 7], ids=["absent", "null", "empty", "not-a-string"])
def test_absent_finish_metadata_keeps_existing_behaviour(client, finish):
    t, sent = ask(client, DORM, (CUT, finish, CAP))  # the cut-off text, but no usable stop reason
    (only,) = calls(t)
    assert only["finish_reason"] is None
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == CUT  # as before this change
    assert len(sent) == 1 and t["escalations"] == 0 and t["budget"]["output_tokens_charged"] == 128


def test_fixture_providers_and_older_traces_stay_readable():
    class Fixture:  # an older provider: plain ProviderReply, no finish_reason argument
        def complete(self, model, messages, *, max_tokens, temperature):
            return ProviderReply("The answer is 110873.", 100, 10)

    q = "What is 2359 * 47?"
    t = execute(Gateway(Fixture(), S), q, route(estimate(q)), tools=TOOLS)
    assert t.status == "complete" and all(s.finish_reason is None for s in t.steps)
    old = t.model_dump(mode="json")
    for s in old["steps"]:
        s.pop("finish_reason")  # a trace written before the field existed
    assert all(s.finish_reason is None for s in Trace.model_validate(old).steps)


# ---- verifier ------------------------------------------------------------------------------------

def test_truncated_verifier_reply_does_not_certify_the_draft(client):
    """A well-formed 'supported' JSON that the provider says was cut off is not a verdict."""
    t, sent = ask(client, RISKY, (RISK_ANSWER, "stop", 40), (SUPPORTED, "length", CAP))
    assert sent == [(LARGE, 512), (MEDIUM, 512)]
    model, verify = calls(t)
    assert verify["step"]["kind"] == "verify" and verify["finish_reason"] == "length"
    assert verify["status"] == "failed" and verify["verdict"] is None
    assert verify["error"] == ("MalformedVerdict: verifier reply was cut off at its output-token cap "
                               "(provider finish_reason=length, 512 of 512 output tokens)")
    assert t["status"] == "failed" and t["stop_code"] == "step_failed" and t["answer"] == ""
    assert t["draft"] == RISK_ANSWER and t["assessment"]["decision"] == "withhold"
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 40 + 512
    assert t["total_cost_usd"] == pytest.approx(cost(LARGE, 40) + cost(MEDIUM, 512))


def test_same_verdict_with_stop_still_certifies(client):
    t, sent = ask(client, RISKY, (RISK_ANSWER, "stop", 40), (SUPPORTED, "stop", 30))
    assert t["status"] == "complete" and t["answer"] == RISK_ANSWER
    assert calls(t)[1]["verdict"] == "supported" and t["assessment"]["verifier_verdict"] == "supported"


def test_truncated_draft_is_not_sent_to_the_verifier(client):
    t, sent = ask(client, RISKY, ("Combining ibuprofen with warfarin raises", "length", CAP))
    assert sent == [(LARGE, 512)]  # no verifier call for a draft that can never be released
    model, verify = calls(t)
    assert verify["status"] == "skipped" and verify["max_tokens"] is None and verify["cost_usd"] == 0.0
    assert verify["error"].startswith("not verified: was cut off at its output-token cap")
    assert model["assessment"]["decision"] == "escalate"  # not withhold: a cut-off draft is retried if possible
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""
    assert t["budget"]["model_calls_used"] == 1 and t["total_cost_usd"] == pytest.approx(cost(LARGE, 512))


def test_assess_ignores_a_cut_off_verdict_even_if_recorded_as_ok():
    """Defence in depth for traces built elsewhere: an ok verify step marked length is no verdict."""
    q = RISKY
    p = scripted_groq((RISK_ANSWER, "stop", 40), (SUPPORTED, "stop", 30))
    t = execute(Gateway(p, S), q, route(estimate(q)), tools=TOOLS)
    verify = next(s for s in t.steps if s.step.kind == "verify")
    verify.finish_reason = "length"
    a = confidence.assess(t, 0)
    assert a.decision == "withhold" and a.verifier_verdict is None
    assert any("verifier reply was cut off" in r for r in a.reasons)


# ---- benchmark comparison ------------------------------------------------------------------------

def run_arm(arm, *replies):
    p = scripted_groq(*replies)
    out = bm.run_arm(arm, Gateway(p, S), DORM, retriever=LocalRetriever().retrieve, tools=TOOLS)
    assert p.queue == []
    return out, p.sent


def test_baseline_stays_one_unchecked_call_and_records_its_finish_reason():
    out, sent = run_arm("always_large", (CUT, "length", CAP))
    assert sent == [(LARGE, 512)]  # never retried, whatever the finish reason
    assert out.model_calls == 1 and out.escalations == 0 and out.stop_code == "released_unchecked"
    assert out.released and out.answer == CUT  # unchecked by design; the audit fields expose it
    assert out.finish_reasons == ["length"] and out.released_length_limited


def test_adaptive_arm_records_each_calls_finish_reason():
    out, sent = run_arm("adaptive", (CUT, "length", CAP), (COMPLETE, "stop", 90))
    assert out.tiers == ["small", "medium"] and out.finish_reasons == ["length", "stop"]
    assert out.released and out.answer == COMPLETE and not out.released_length_limited


def test_summary_counts_length_limited_calls_and_reads_old_records():
    from dataclasses import asdict
    adaptive, _ = run_arm("adaptive", (CUT, "length", CAP), (COMPLETE, "stop", 90))
    baseline, _ = run_arm("always_large", (CUT, "length", CAP))
    recs = [{"row_id": "dev-dorm-fees-2", "split": "dev", "difficulty": "medium", "task": "corpus_calc", **asdict(o),
             "score": {"correct": True, "answered": True, "status": "correct", "reason": "", "extracted": "4350"}}
            for o in (adaptive, baseline)]
    arms = bm.summarize(recs)["arms"]
    assert (arms["adaptive"]["length_limited_calls"], arms["adaptive"]["length_limited_released"]) == (1, 0)
    assert (arms["always_large"]["length_limited_calls"], arms["always_large"]["length_limited_released"]) == (1, 1)
    old = [{k: v for k, v in r.items() if k not in ("finish_reasons", "released_length_limited")} for r in recs]
    old_arms = bm.summarize(old)["arms"]
    assert all(old_arms[a]["length_limited_calls"] == old_arms[a]["length_limited_released"] == 0 for a in bm.ARMS)


# ---- parser --------------------------------------------------------------------------------------

@pytest.mark.parametrize("finish, expected", [("length", "length"), ("stop", "stop"), (OMIT, None), (None, None),
                                              ("", None), (3, None)])
def test_groq_parser_reads_finish_reason(finish, expected):
    p = scripted_groq(("text", finish, 5))
    assert p.complete(SMALL, [], max_tokens=16, temperature=0.2).finish_reason == expected


# ---- replies cut off before any visible text (empty / whitespace / null content) ------------------

@pytest.mark.parametrize("content", ["", "  \n\t ", None], ids=["empty", "whitespace", "null-content"])
def test_blank_length_reply_then_correction_releases_only_the_correction(client, content):
    """content None is sent as JSON null; the parser normalises it to ""."""
    t, sent = ask(client, DORM, (content, "length", CAP), (COMPLETE, "stop", 90))
    assert sent == [(SMALL, 128), (MEDIUM, 128)]
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == COMPLETE
    assert t["escalations"] == 1 and t["draft"] == ""
    first, second = calls(t)
    # the first attempt is recorded in full: reason, model, usage, cost, and why the next call happened
    assert (first["status"], first["output"], first["finish_reason"], first["model"]) == ("ok", "", "length", SMALL)
    assert first["output_tokens"] == first["max_tokens"] == 128 and first["cost_usd"] == pytest.approx(cost(SMALL, 128))
    assert first["assessment"]["decision"] == "escalate"
    assert first["assessment"]["reasons"] == ["no visible text: the reply was cut off at its output-token cap "
                                              "(provider finish_reason=length, 128 of 128 output tokens); "
                                              "there is nothing to release"]
    assert second["trigger"].startswith("attempt 0 (small, openai/gpt-oss-20b) rejected: no visible text")
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_remaining"]) == (2, 218, 38)
    assert t["total_cost_usd"] == pytest.approx(cost(SMALL, 128) + cost(MEDIUM, 90))


def test_retry_prompt_says_the_blank_attempt_had_no_visible_text(client):
    p = scripted_groq(("", "length", CAP), (COMPLETE, "stop", 90))
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(p, S))
    assert client.post("/ask", json={"query": DORM}).json()["answer"] == COMPLETE
    retry = p.prompts[1]
    assert "The earlier attempt produced no visible text before reaching its output limit." in retry
    assert "Rejected earlier draft" not in retry  # no empty draft block
    assert "Why it was rejected:\n- no visible text" in retry


def test_two_blank_length_replies_release_nothing_within_the_original_budget(client):
    t, sent = ask(client, DORM, ("", "length", CAP), ("  ", "length", CAP))
    assert sent == [(SMALL, 128), (MEDIUM, 128)]  # the large escalation never reached the provider
    assert t["status"] == "budget_exhausted" and t["stop_code"] == "budget_exhausted"
    assert t["answer"] == "" and t["draft"] == "" and t["escalations"] == 1
    first, second, blocked = calls(t)
    assert [s["finish_reason"] for s in (first, second)] == ["length", "length"]
    assert [s["output_tokens"] for s in (first, second)] == [128, 128]
    assert blocked["status"] == "budget_exhausted" and blocked["max_tokens"] is None and blocked["cost_usd"] == 0.0
    assert t["stop_reason"].startswith("escalation to large blocked: model-call limit reached (2/2 calls used); "
                                       "latest draft (attempt 1) rejected: no visible text")
    b = t["budget"]
    assert (b["model_calls_used"], b["limits"]["max_model_calls"]) == (2, 2)
    assert (b["output_tokens_charged"], b["limits"]["max_output_tokens"]) == (256, 256)
    assert t["total_cost_usd"] == pytest.approx(cost(SMALL, 128) + cost(MEDIUM, 128))


@pytest.mark.parametrize("finish", ["stop", OMIT], ids=["stop", "no-finish-reason"])
@pytest.mark.parametrize("content", ["", "   ", None], ids=["empty", "whitespace", "null-content"])
def test_blank_reply_without_length_is_still_an_ordinary_failure(client, finish, content):
    p = scripted_groq((content, finish, 40), (COMPLETE, "stop", 90))
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(p, S))
    t = client.post("/ask", json={"query": DORM}).json()
    assert p.sent == [(SMALL, 128)] and len(p.queue) == 1  # no retry: the correction is never requested
    assert t["status"] == "failed" and t["stop_code"] == "step_failed" and t["answer"] == ""
    assert t["stop_reason"] == "model step failed: RuntimeError: model returned an empty response"
    (only,) = calls(t)
    assert only["status"] == "failed" and only["finish_reason"] == (None if finish is OMIT else "stop")
    assert t["budget"]["model_calls_used"] == 1 and t["budget"]["output_tokens_charged"] == 40


def test_baseline_blank_length_reply_fails_after_its_single_call():
    out, sent = run_arm("always_large", ("", "length", CAP))
    assert sent == [(LARGE, 512)] and out.model_calls == 1 and out.escalations == 0
    assert out.status == "failed" and out.stop_code == "step_failed" and not out.released and out.answer is None
    assert out.finish_reasons == ["length"] and not out.released_length_limited
