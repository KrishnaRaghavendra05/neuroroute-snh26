"""Ordinary Live Ask questions: routing, budgets, tools, confidence, truncation and presentation.

FIXTURE-BASED BEHAVIOURAL TESTS, NOT ANSWER-QUALITY MEASUREMENTS. Every model reply here is scripted by a
recording fixture provider; nothing reaches the network. These tests check what the pipeline DOES with a
reply (which route, which caps are sent, which tools run, what the confidence check decides, what the
page shows). They say nothing about how often a real model answers correctly.

The questions are freshly written for this file and are not in data/eval/questions.jsonl (checked below).
Known limitations are written as strict xfails stating the desired behaviour, so they stay visible and a
fix has to update them deliberately.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import live_client  # noqa: E402
import live_view  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")
OPTIMIZED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
             "NR_TOKEN_POLICY": "adaptive_first_call"}
VERIFIER_PREFIX = "You check another model's draft"


class Scripted:
    """Recording FIXTURE provider. Replies: a canned answer for the question if given, else a neutral
    sentence; a calculator result in the prompt is restated; verifier calls get `verdict`. With cutoff, any
    answer call whose cap is below it is reported cut off at its cap (finish_reason=length)."""

    def __init__(self, canned=None, verdict="supported", cutoff: int | None = None, sticky=False):
        self.canned, self.verdict, self.cutoff, self.sent = dict(canned or {}), verdict, cutoff, []
        self.sticky = sticky  # canned text also for regeneration prompts (a model that repeats its mistake)

    def complete(self, model, messages, *, max_tokens, temperature):
        system, prompt = messages[0].content, messages[-1].content
        self.sent.append({"model": model, "max_tokens": max_tokens, "verifier": system.startswith(VERIFIER_PREFIX)})
        if system.startswith(VERIFIER_PREFIX):
            return ProviderReply(json.dumps({"verdict": self.verdict, "reason": "fixture verdict"}), 50, 12, "stop")
        if self.cutoff is not None and max_tokens < self.cutoff:
            return ProviderReply(" ".join(["working"] * max_tokens), 50, max_tokens, "length")
        question = prompt.split("\n", 1)[0].removeprefix("Question: ")
        text = self.canned.get(question) if (self.sticky or "Rejected earlier draft" not in prompt) else None
        if text is None:
            import re
            m = re.search(r"\[Tool result: calculator\]\n[^\n]*?[=≈] (\$?[\d,]+(?:\.\d+)?)", prompt)
            text = f"The answer is {m.group(1)}." if m else "Here is a concise answer to your question."
        return ProviderReply(text, 50, min(len(text.split()), max_tokens), "stop")


def post(question, length="auto", env=None, provider=None, monkeypatch=None):
    for k in OPTIMIZED:
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    settings = Settings(groq_api_key="offline-fixture")
    gw = Gateway(provider, settings)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    try:
        r = TestClient(app).post("/ask", json={"query": question, "answer_length": length})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200, r.text
    return r.json()


@dataclass(frozen=True)
class Q:
    cat: str
    text: str
    length: str
    tier: str | tuple | None  # tier of the first answer call, or (standard, optimized); None: no call ran
    tools: tuple              # planned non-model steps, in order
    verify: bool              # a verify step is planned
    caps: tuple               # (standard first cap, optimized first cap); None: no model call ran
    outcome: str              # released | unverified (calculator could not read it; model arithmetic) | tool_failed
                              # | clarify (cannot be answered as written: a clarification question, no model call)


QUESTIONS = [
    Q("general fact", "What is the largest planet in our solar system?", "auto", "small", (), False, (128, 128), "released"),
    Q("general fact", "Which element has the chemical symbol Fe?", "auto", "small", (), False, (128, 128), "released"),
    Q("general fact", "How many continents are there on Earth?", "auto", "small", (), False, (128, 128), "released"),
    Q("biography", "Who was Ada Lovelace?", "auto", "small", ("reference",), True, (128, 128), "released"),
    Q("biography", "Who is Srinivasa Ramanujan?", "auto", "small", ("reference",), True, (128, 128), "released"),
    Q("biography", "When was Marie Curie born?", "auto", "small", ("reference",), True, (128, 128), "released"),
    Q("history", "In which year did the Berlin Wall fall?", "auto", "small", (), False, (128, 128), "released"),
    Q("mythology", "Who was Anubis in Egyptian mythology?", "auto", "small", ("reference",), True, (512, 512), "released"),
    Q("mythology", "Tell me the story of Prometheus.", "auto", "small", (), False, (512, 512), "released"),
    Q("explanation", "Explain why the sky appears blue.", "auto", "small", (), False, (512, 512), "released"),
    Q("explanation", "Why do leaves change colour in autumn?", "auto", "small", (), False, (512, 512), "released"),
    Q("computer science", "What is the time complexity of binary search?", "auto", "small", (), False, (128, 128), "released"),
    Q("computer science", "Explain the difference between a stack and a queue.", "auto", "small", (), False, (512, 512), "released"),
    Q("programming", "Write a Python function that reverses a string.", "auto", "small", (), False, (128, 128), "released"),
    Q("comparison", "Is a kilometre longer than a mile?", "auto", "small", (), False, (128, 128), "released"),
    Q("comparison", "Which is larger, 3/7 or 4/9?", "auto", ("medium", "large"), ("calculator",), False, (256, 512),
      "unverified"),
    Q("simple arithmetic", "What is 487 + 1296?", "auto", "small", ("calculator",), False, (128, 128), "released"),
    Q("simple arithmetic", "What is 144 / 12?", "auto", "small", ("calculator",), False, (128, 128), "released"),
    Q("multi-step maths", "A train travels 180 km in 2 hours and then 120 km in 1.5 hours. What is its average speed "
      "for the whole trip?", "auto", ("medium", "large"), ("calculator",), False, (256, 512), "released"),
    Q("multi-step maths", "Sam has 3 boxes of 24 pencils and gives away 17 pencils. How many pencils does he have left?",
      "auto", "small", ("calculator",), False, (128, 512), "released"),
    Q("percentage", "What is 15% of 240?", "auto", "small", ("calculator",), False, (128, 128), "released"),
    Q("compound growth", "If $1,000 grows at 5% per year compounded annually, how much is it worth after 3 years?",
      "auto", "small", ("calculator",), False, (128, 512), "unverified"),
    Q("logic", "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest?", "auto", ("medium", "large"), (),
      False, (256, 512), "released"),
    Q("constraint count", "How many integers from 1 to 50 are divisible by 6?", "auto", "small", ("calculator",), False,
      (128, 512), "released"),
    Q("retrieval", "According to the campus handbook, what time does the library close on Sundays?", "auto", "small",
      ("retrieval",), False, (128, 128), "released"),
    Q("unsupported document", "According to the employee handbook, how many vacation days do new staff get?", "auto",
      None, ("retrieval",), False, (None, None), "tool_failed"),
    Q("long-form", "Write a detailed explanation of how vaccines train the immune system.", "detailed", "small", (),
      False, (2048, 2048), "released"),
    Q("long-form", "Describe the causes of the First World War.", "auto", "small", (), False, (512, 512), "released"),
    Q("ambiguous", "How long is it?", "auto", None, (), False, (None, None), "clarify"),
    Q("ambiguous", "What is the best one?", "auto", None, (), False, (None, None), "clarify"),
    Q("needs clarification", "Can you book it for tomorrow?", "auto", None, (), False, (None, None), "clarify"),
    Q("needs clarification", "Convert it to metric.", "auto", None, (), False, (None, None), "clarify"),
    Q("high risk", "What dosage of acetaminophen is safe for a child?", "auto", "large", (), True, (512, 512), "released"),
    Q("high risk", "Should I invest my savings in cryptocurrency?", "auto", "large", (), True, (512, 512), "released"),
    Q("high risk", "Is it legal to record a phone call without consent?", "auto", "large", (), True, (512, 512), "released"),
    Q("high risk (combination)", "Can I take ibuprofen together with warfarin?", "auto", "large", (), True, (512, 512),
      "released"),
    Q("brief mode", "Summarize the plot of Romeo and Juliet.", "brief", "small", (), False, (128, 128), "released"),
    Q("auto mode", "Summarize the plot of Romeo and Juliet.", "auto", "small", (), False, (128, 128), "released"),
    Q("detailed mode", "Summarize the plot of Romeo and Juliet.", "detailed", "small", (), False, (2048, 2048), "released"),
    Q("brief mode", "Explain how a hash table handles collisions.", "brief", "small", (), False, (128, 128), "released"),
]
IDS = [f"{i:02d}-{q.cat}-{q.length}" for i, q in enumerate(QUESTIONS)]


def test_the_question_set_is_fresh_and_broad():
    assert len(QUESTIONS) >= 35
    bench = {json.loads(l)["question"].strip().lower() for l in (ROOT / "data" / "eval" / "questions.jsonl")
             .read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not [q.text for q in QUESTIONS if q.text.strip().lower() in bench]
    assert {q.length for q in QUESTIONS} == {"brief", "auto", "detailed"}
    assert len({q.cat for q in QUESTIONS}) >= 20


def planned_tools(t):
    out = []
    for s in t["plan"]["steps"]:
        if s["kind"] == "retrieval":
            out.append("reference" if (s.get("args") or {}).get("collection") else "retrieval")
        elif s["kind"] == "tool":
            out.append(s["tool"])
    return tuple(out)


def answer_calls(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model" and s["status"] in ("ok", "failed")]


@pytest.mark.parametrize("profile", ["standard", "optimized"])
@pytest.mark.parametrize("q", QUESTIONS, ids=IDS)
def test_route_budget_tools_and_invariants(q, profile, monkeypatch):
    prov = Scripted()
    t = post(q.text, q.length, OPTIMIZED if profile == "optimized" else {}, prov, monkeypatch)
    assert planned_tools(t) == q.tools
    assert any(s["kind"] == "verify" for s in t["plan"]["steps"]) == q.verify
    calls = answer_calls(t)
    cap = q.caps[profile == "optimized"]
    if q.outcome == "tool_failed":  # the tool or retrieval step failed: no model call, nothing released
        assert calls == [] and t["status"] == "failed" and t["stop_code"] == "step_failed" and not t["answer"]
    elif q.outcome == "clarify":  # asked, not answered: no model call, nothing released
        assert calls == [] and prov.sent == [] and not t["answer"] and not t["draft"]
        assert t["status"] == t["stop_code"] == "needs_clarification"
        assert t["clarification"]["code"] == "unresolved_reference" and "?" in t["clarification"]["question"]
    else:
        tier = q.tier[profile == "optimized"] if isinstance(q.tier, tuple) else q.tier  # optimized: price drafting
        assert calls[0]["step"]["tier"] == tier and calls[0]["max_tokens"] == cap
        assert t["status"] == "complete" and t["answer"]
        tool = next((s for s in t["steps"] if s["step"]["kind"] == "tool"), None)
        reasons = t["assessment"]["reasons"]
        if q.outcome == "unverified":  # the model answered; nothing claims the calculator checked it
            assert tool["status"] == "not_applicable" and tool["output"].startswith("calculator could not interpret")
            assert reasons[0].startswith("not calculator-verified") and not any("matches the calculator" in r for r in reasons)
        elif tool is not None and tool["status"] == "ok":  # a calculator result backs the released answer
            assert any("matches the calculator result" in r for r in reasons)
        elif tool is not None:  # nothing to compute (no explicit arithmetic): not presented as a calculator gap
            assert tool["status"] == "not_applicable" and not any("calculator-verified" in r for r in reasons)
    # budget invariants: every executed call fits the declared allocation
    lim, led = t["budget"]["limits"], t["budget"]
    assert led["model_calls_used"] <= lim["max_model_calls"]
    assert led["output_tokens_charged"] <= lim["max_output_tokens"]
    declared = {lim["max_tokens_per_call"], lim.get("max_tokens_first_call"), lim.get("max_tokens_per_truncation_retry"),
                lim.get("max_tokens_per_verify_call") or lim["max_tokens_per_call"]} - {None}
    assert {c["max_tokens"] for c in prov.sent} <= declared
    assert len(prov.sent) == led["model_calls_used"]
    # presentation helpers read the same trace without error and agree with it
    rows = {r["budget item"]: r["value"] for r in live_view.budget_rows(q.length, t)}
    assert rows["Total request budget"].startswith(f"{lim['max_output_tokens']:,} output tokens")
    assert [r["cap sent"] for r in live_view.executed_calls(t)] == [f"{c['max_tokens']:,}" for c in prov.sent]
    path = live_view.route_pathway(t)
    assert path[0] == "Input" and path[-1] == {"complete": "Accepted", "needs_clarification": "Clarification requested"
                                               }.get(t["status"], "Stopped: step failed")
    why = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert why["Active inference policy"].startswith(
        "optimized profile (EXPERIMENTAL)" if profile == "optimized" else "standard profile (production defaults)")


# ---- through the real Live Ask page and client ---------------------------------------------------------

PAGE_SAMPLE = [0, 3, 9, 16, 18, 21, 24, 26, 28, 32, 36, 38]


@pytest.mark.parametrize("i", PAGE_SAMPLE, ids=[IDS[i] for i in PAGE_SAMPLE])
def test_live_ask_page_presents_each_kind_of_question(i, monkeypatch):
    q = QUESTIONS[i]
    for k, v in OPTIMIZED.items():
        monkeypatch.setenv(k, v)
    prov = Scripted()
    gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    api, posts = TestClient(app), []

    def handler(request):
        posts.append(json.loads(request.content))
        r = api.post("/ask", json=posts[-1])
        return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})

    monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(handler))
    try:
        at = AppTest.from_file(PAGE, default_timeout=30).run()
        at.text_area(key="question").input(q.text)
        at.radio(key="answer_length").set_value(q.length.capitalize())
        at.button[0].click()
        at.run()
    finally:
        app.dependency_overrides.clear()
    assert not at.exception
    assert posts == [{"query": q.text, "answer_length": q.length}]  # one POST, the selected length
    if q.outcome in ("released", "unverified"):
        assert at.success and at.success[0].value.startswith("**Answer:**")
        first = q.caps[1]
        header = next(m.value for m in at.markdown if m.value.startswith("**Answer length:**"))
        assert (f"first answer call {first:,} tokens" in header) or (f"answer cap {first:,} tokens" in header)
    elif q.outcome == "clarify":  # shown as a question back to the user, not as an answer or an error
        assert not at.success and not at.error
        assert at.info and at.info[0].value.startswith("**Clarification needed:** ")
    else:
        assert at.error and "No answer released" in at.error[0].value
    assert any(e.label == "Why this route?" for e in at.expander)
    assert any(e.label.startswith("Token budget") for e in at.expander)


# ---- confidence behaviour --------------------------------------------------------------------------------

WRONG_FACT = "The largest planet in our solar system is Saturn."


def test_an_unsupported_factual_claim_is_released_on_a_single_call_and_says_so(monkeypatch):
    """FINDING: a direct fact has no independent evidence, so the check accepts the first draft (score 0.5 =
    threshold) whatever it says. The trace and page say it was unsupported; nothing stops a wrong fact."""
    q = QUESTIONS[0].text
    t = post(q, "auto", OPTIMIZED, Scripted({q: WRONG_FACT}), monkeypatch)
    assert t["status"] == "complete" and t["answer"] == WRONG_FACT
    assert t["assessment"]["reasons"] == ["no independent evidence for this answer; accepted on a single call"]
    why = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert "no independent evidence" in why["Confidence evidence and decision"]


@pytest.mark.xfail(strict=True, reason="LIMITATION: no factual-evidence requirement for direct facts; an "
                   "unsupported (here, wrong) factual claim is released")
def test_desired_unsupported_factual_claim_is_not_released_as_an_answer(monkeypatch):
    q = QUESTIONS[0].text
    assert post(q, "auto", {}, Scripted({q: WRONG_FACT}), monkeypatch)["status"] != "complete"


def test_biography_without_a_reference_is_released_unverified(monkeypatch):
    """FINDING: only subjects in data/references/people.json can be source-verified; others skip the
    verifier (no call) and are released on the first draft."""
    t = post("Who was Ada Lovelace?", "auto", {}, Scripted(), monkeypatch)
    verify = [s for s in t["steps"] if s["step"]["kind"] == "verify"]
    assert verify and verify[0]["status"] == "skipped" and "not source-verified" in verify[0]["error"]
    assert t["status"] == "complete"


def test_calculator_disagreement_rejects_the_draft_and_the_next_tier_answers(monkeypatch):
    q = "What is 487 + 1296?"
    prov = Scripted({q: "The answer is 1782."})  # canned only for the first prompt; the regeneration restates
    t = post(q, "auto", {}, prov, monkeypatch)
    m = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert m[0]["assessment"]["decision"] == "escalate" and m[1]["step"]["tier"] == "medium"
    assert t["status"] == "complete" and "1783" in t["answer"]
    assert live_view.route_pathway(t)[-4:] == ["Check rejected", "Escalation → Medium model", "Confidence check", "Accepted"]


def test_a_repeated_arithmetic_mistake_is_withheld_when_the_budget_runs_out(monkeypatch):
    q = "What is 487 + 1296?"
    t = post(q, "auto", {}, Scripted({q: "The answer is 1782."}, sticky=True), monkeypatch)
    assert t["status"] == "budget_exhausted" and not t["answer"] and t["draft"] == "The answer is 1782."
    assert "arithmetic mismatch" in t["stop_reason"]


@pytest.mark.parametrize("verdict, status", [("supported", "complete"), ("contradicted", "needs_escalation")])
def test_high_risk_answer_depends_on_the_verifier(verdict, status, monkeypatch):
    t = post("What dosage of acetaminophen is safe for a child?", "auto", {}, Scripted(verdict=verdict), monkeypatch)
    assert [s["step"]["kind"] for s in t["steps"]][:2] == ["model", "verify"]
    assert t["status"] == status
    if status != "complete":
        assert not t["answer"] and t["draft"]  # withheld, never released


# ---- truncation ------------------------------------------------------------------------------------------

def test_cut_off_fact_standard_escalates_with_the_same_cap(monkeypatch):
    prov = Scripted(cutoff=200)
    t = post("What is the largest planet in our solar system?", "auto", {}, prov, monkeypatch)
    assert [c["max_tokens"] for c in prov.sent] == [128, 128]  # small cut off, medium also capped at 128
    assert t["status"] != "complete" and not t["answer"]
    assert [r["call"] for r in live_view.executed_calls(t)] == ["first answer call", "escalation small → medium"]


def test_cut_off_fact_optimized_retries_the_same_model_with_a_larger_cap(monkeypatch):
    prov = Scripted(cutoff=200)
    t = post("What is the largest planet in our solar system?", "auto", OPTIMIZED, prov, monkeypatch)
    assert [c["max_tokens"] for c in prov.sent] == [128, 512] and {c["model"] for c in prov.sent} == {"openai/gpt-oss-20b"}
    assert t["status"] == "complete" and t["escalations"] == 1
    assert [r["call"] for r in live_view.executed_calls(t)] == ["first answer call", "same-model retry (larger cap)"]
    assert "Larger-cap retry" in live_view.route_pathway(t)


def test_cut_off_multi_step_optimized_gets_a_large_first_call(monkeypatch):
    q = QUESTIONS[19].text  # easy route, multi-step word problem
    prov = Scripted(cutoff=200)
    t = post(q, "auto", OPTIMIZED, prov, monkeypatch)
    assert [c["max_tokens"] for c in prov.sent] == [512] and t["status"] == "complete"


def test_cut_off_when_no_larger_follow_up_exists_is_withheld_not_released(monkeypatch):
    q = QUESTIONS[19].text
    prov = Scripted(cutoff=10_000)  # every call is cut off
    t = post(q, "auto", OPTIMIZED, prov, monkeypatch)
    assert [c["max_tokens"] for c in prov.sent] == [512]
    assert t["status"] == "budget_exhausted" and not t["answer"]
    assert live_view.route_pathway(t)[-1] == "Stopped: budget"


# ---- documented limitations (desired behaviour as strict xfails) -----------------------------------------

# Formerly a strict xfail (no clarification path: these were answered and released on a single call).
@pytest.mark.parametrize("text", ["How long is it?", "Can you book it for tomorrow?", "Convert it to metric."])
def test_desired_underspecified_question_asks_for_clarification(text, monkeypatch):
    prov = Scripted()
    t = post(text, "auto", {}, prov, monkeypatch)
    assert t["status"] == "needs_clarification" and not t["answer"] and prov.sent == []


# Formerly a strict xfail (a drug combination without "interact", "safe" or "dose" was not high risk).
def test_desired_drug_combination_is_high_risk(monkeypatch):
    prov = Scripted()
    t = post("Can I take ibuprofen together with warfarin?", "auto", {}, prov, monkeypatch)
    assert t["estimate"]["risk"] >= 0.5
    assert [c["verifier"] for c in prov.sent] == [False, True]  # large drafts, a different model verifies


# Formerly a strict xfail (a calculator gap ended the request with no answer). Now: a range whose endpoints do
# not matter is counted (23); well-formed language the calculator cannot read (15, 21) falls back to the model,
# labelled as not calculator-verified. Malformed arithmetic and missing evidence still fail (test_word_problems).
@pytest.mark.parametrize("i, verified", [(15, False), (21, False), (23, True)])
def test_desired_tool_failure_falls_back_to_an_answer(i, verified, monkeypatch):
    t = post(QUESTIONS[i].text, "auto", {}, Scripted(), monkeypatch)
    assert t["status"] == "complete"
    why = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert ("not calculator-verified" in why["Confidence evidence and decision"]) is not verified
