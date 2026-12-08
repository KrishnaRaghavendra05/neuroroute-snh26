"""Clarification pathway: questions that cannot be answered as written get a specific question back.

FIXTURE-BASED: model replies are scripted and nothing reaches the network. The questions were written for
this file. Two sources of clarification, both deterministic (no model call):
  * neuroroute.clarify.detect, run by the estimator: a pronoun with nothing to refer to, or an image or
    recording that is mentioned but not attached;
  * the calculator's "ambiguous" result: a money or counting question that leaves something essential open.
The outcome is trace.status == trace.stop_code == "needs_clarification", with trace.clarification holding
the question and the reason. It is never an answer: benchmarks count it as unanswered.
"""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from neuroroute.api import app, get_gateway_provider
from neuroroute.clarify import detect
from neuroroute.config import Settings
from neuroroute.estimator import estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.schemas import Trace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT / "scripts"))
import live_client  # noqa: E402
import live_view  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")
POLICY_VARS = ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY")


# ---- the detector ------------------------------------------------------------------------------------

@pytest.mark.parametrize("query, asks_for", [
    ("How long is it?", "length or duration"),
    ("Convert it to metric.", "value with its unit"),
    ("Can you compare these?", "Which things would you like compared?"),
    ("How much will that cost?", "What would you like the cost of?"),
    ("Which one is better?", "Which options are you choosing between"),
    ("How heavy is it?", "weight"),
    ("Is that one cheaper?", "What would you like the cost of?"),
    ("Can you reserve it for Friday?", None),   # "friday" is a word the detector does not know: answered as usual
    ("Who is she?", "Who does 'she' refer to?"),
    ("What does this mean?", "What does 'this' refer to?"),
    ("Translate it.", "into which language"),
])
def test_underspecified_questions_get_a_specific_question(query, asks_for):
    c = detect(query)
    if asks_for is None:
        assert c is None
        return
    assert c is not None and c.code == "unresolved_reference"
    assert asks_for in c.question and "?" in c.question
    assert "nothing to refer to" in c.reason


@pytest.mark.parametrize("query", [
    "How long is the Danube?",
    "Convert 12 kilograms to pounds.",
    "Can you compare oak and pine for outdoor furniture?",
    "How much does a cup of tea cost in London?",
    "Which one is better for beginners, chess or go?",
    "Is it safe to swim after eating?",
    "What time is it in Tokyo?",
    "Is it going to rain tomorrow in Lima?",
    "How are you?",
    "Why is the sea salty?",
    "Who painted it, Monet or Manet?",
    "Explain how it works: a refrigerator.",
    "What is 18 × 7?",
])
def test_complete_standalone_questions_are_never_held_back(query):
    assert detect(query) is None


@pytest.mark.parametrize("query, has_image, has_audio, clarifies", [
    ("Does red or blue cover more of this picture?", False, False, True),
    ("Does red or blue cover more of this picture?", True, False, False),
    ("Is the second half of the attached recording louder?", False, False, True),
    ("Is the second half of the attached recording louder?", False, True, False),
    ("What is a picture frame made of?", False, False, False),
])
def test_a_mentioned_attachment_must_be_attached(query, has_image, has_audio, clarifies):
    c = detect(query, has_image=has_image, has_audio=has_audio)
    assert (c is not None) is clarifies
    if c:
        assert c.code == "missing_attachment" and "Please attach" in c.question


def test_the_estimate_records_the_reason_and_changes_nothing_else():
    est, plain = estimate("How long is it?"), estimate("How long is the Danube?")
    assert est.clarification is not None and plain.clarification is None
    assert any(r.startswith("clarification: ") for r in est.reasons)
    assert (est.level, est.risk, est.needs_tools) == (plain.level, plain.risk, plain.needs_tools)


# ---- through POST /ask ---------------------------------------------------------------------------------

class Recorder:
    def __init__(self, text="A fixture answer."):
        self.text, self.calls = text, 0

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls += 1
        return ProviderReply(self.text, 40, 4, "stop")


@pytest.fixture
def post(monkeypatch):
    for k in POLICY_VARS:
        monkeypatch.delenv(k, raising=False)
    client = TestClient(app)

    def _post(query, prov, env=None):
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
        r = client.post("/ask", json={"query": query})
        assert r.status_code == 200, r.text
        return r.json()

    yield _post
    app.dependency_overrides.clear()


OPTIMIZED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
             "NR_TOKEN_POLICY": "adaptive_first_call"}


@pytest.mark.parametrize("env", [{}, OPTIMIZED], ids=["standard", "optimized"])
def test_ask_returns_a_clarification_without_any_model_call(post, env):
    prov = Recorder()
    t = post("Can you compare these?", prov, env)
    assert prov.calls == 0
    assert (t["status"], t["stop_code"], t["answer"], t["draft"]) == ("needs_clarification", "needs_clarification", "", "")
    assert t["clarification"]["question"].startswith("Which things would you like compared?")
    assert t["stop_reason"].startswith("needs clarification: ")
    assert all(s["status"] == "skipped" for s in t["steps"]) and t["budget"]["model_calls_used"] == 0
    assert t["total_cost_usd"] == 0


def test_ask_answers_the_same_kind_of_question_when_it_is_complete(post):
    prov = Recorder("Oak is heavier and more durable; pine is cheaper.")
    t = post("Can you compare oak and pine for outdoor furniture?", prov)
    assert prov.calls == 1 and t["status"] == "complete" and t["clarification"] is None


def test_ask_turns_an_ambiguous_calculation_into_a_clarification(post):
    prov = Recorder()
    t = post("Muffins are sold at 4 for $6. Ray buys 6 muffins. What is the total cost?", prov)
    assert prov.calls == 0 and t["status"] == "needs_clarification"
    c = t["clarification"]
    assert c["code"] == "ambiguous_calculation"
    assert c["question"] == "Muffins are priced 4 for $6, but 6 are bought. What does a single muffin cost?"
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "not_applicable" and tool["output"].startswith("needs clarification: ")
    assert [s["status"] for s in t["steps"] if s["step"]["kind"] == "model"] == ["skipped"]


# ---- the Live Ask page -----------------------------------------------------------------------------------

def run_page(question, monkeypatch):
    for k in POLICY_VARS:
        monkeypatch.delenv(k, raising=False)
    gw = Gateway(Recorder(), Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    api = TestClient(app)

    def handler(request):
        r = api.post("/ask", json=json.loads(request.content))
        return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})

    monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(handler))
    try:
        at = AppTest.from_file(PAGE, default_timeout=30).run()
        at.text_area(key="question").input(question)
        at.button[0].click()
        at.run()
    finally:
        app.dependency_overrides.clear()
    assert not at.exception
    return at


def test_page_shows_the_clarification_as_a_question_not_an_answer_or_error(monkeypatch):
    at = run_page("How much will that cost?", monkeypatch)
    assert not at.success and not at.error
    assert at.info[0].value.startswith("**Clarification needed:** What would you like the cost of?")
    assert any("nothing to refer to" in m.value for m in at.markdown)
    why = next(e for e in at.expander if e.label == "Why this route?")
    assert "Clarification requested" in why.markdown[0].value


def test_page_shows_an_ambiguous_calculation_question(monkeypatch):
    at = run_page("Muffins are sold at 4 for $6. Ray buys 6 muffins. What is the total cost?", monkeypatch)
    assert not at.success and not at.error
    # "$" is markdown-escaped (no LaTeX from model or user text); it still displays as "$6"
    assert at.info[0].value == ("**Clarification needed:** Muffins are priced 4 for \\$6, but 6 are bought. "
                                "What does a single muffin cost?")
    why = next(e for e in at.expander if e.label == "Why this route?")
    assert "Calculator (needs clarification)" in why.markdown[0].value


# ---- history and benchmarks ------------------------------------------------------------------------------

def test_historical_traces_still_load_and_render():
    path = ROOT.parent / "neuroroute_eval_logs" / "live-ask-general12" / "rehearsal_fixture" / "results.jsonl"
    if not path.exists():
        pytest.skip("historical rehearsal records not present")
    for line in path.read_text(encoding="utf-8").splitlines():  # read only; never written
        raw = json.loads(line)["trace"]
        assert "clarification" not in raw  # written before the field existed
        t = Trace.model_validate(raw)
        assert t.clarification is None and t.status == raw["status"]
        assert live_view.route_pathway(raw)[0] == "Input" and live_view.why_rows(raw)


def test_a_legacy_trace_without_any_new_field_validates():
    legacy = {"query": "q", "steps": [{"step": {"kind": "model", "tier": "small"}, "output": "a"}],
              "status": "complete", "answer": "a"}
    t = Trace.model_validate(legacy)
    assert t.clarification is None and t.estimate is None


def test_benchmarks_count_a_clarification_as_unanswered():
    import benchmark
    import score_eval
    t = Trace.model_validate({"query": "How long is it?", "status": "needs_clarification",
                              "stop_code": "needs_clarification",
                              "clarification": {"question": "Which thing?", "reason": "r",
                                                "code": "unresolved_reference"}})
    out = benchmark._outcome("routed", t, 1.0)
    assert out.released is False and out.answer is None and out.status == "needs_clarification"
    row = {"answer_type": "text", "answer": "x"}
    assert score_eval.score_answer(row, answer=out.answer, released=out.released).status == "unanswered"
