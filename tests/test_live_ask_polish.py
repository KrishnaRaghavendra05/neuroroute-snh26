"""Live Ask polish (M6): wording, call counts by kind, evidence labels, and distinct outcome visuals.

FIXTURE replies through the real POST /ask and the real Live Ask page; nothing reaches the network.
"""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.estimator import estimate
from strip_helpers import metric_strip  # noqa: E402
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
    def __init__(self, answer="A fixture answer.", verdict="supported", cutoff=None):
        self.answer, self.verdict, self.cutoff, self.sent = answer, verdict, cutoff, []

    def complete(self, model, messages, *, max_tokens, temperature):
        verifier = messages[0].content.startswith(VERIFIER_PREFIX)
        self.sent.append(verifier)
        if verifier:
            return ProviderReply(json.dumps({"verdict": self.verdict, "reason": "fixture"}), 50, 10, "stop")
        if self.cutoff and max_tokens < self.cutoff:
            return ProviderReply("working " * 10, 50, max_tokens, "length")
        return ProviderReply(self.answer, 50, len(self.answer.split()), "stop")


def clear(monkeypatch, env=None):
    for k in (*OPTIMIZED, "NR_FACT_POLICY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)


def post(question, prov, monkeypatch, env=None):
    clear(monkeypatch, env)
    gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    try:
        r = TestClient(app).post("/ask", json={"query": question})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200
    return r.json()


def page(question, prov, monkeypatch, env=None):
    clear(monkeypatch, env)
    gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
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


# ---- wording ---------------------------------------------------------------------------------------------

def test_reasons_never_repeat_a_word():
    q = ("Mugs cost $6 each and plates cost $4 each. Ivo buys 3 mugs and 5 plates and pays with a $50 bill. "
         "How much change does he get?")
    calc = next(r for r in estimate(q).reasons if r.startswith("calculator: "))
    listed = calc.split("(", 1)[1].split(")", 1)[0].lower().split(", ")
    assert len(listed) == len(set(listed)), calc


def test_single_call_wording_only_after_a_single_call(monkeypatch):
    one = post("Which ocean is the largest?", Scripted("The Pacific."), monkeypatch)
    assert one["assessment"]["reasons"][-1] == "no independent evidence for this answer; accepted on a single call"
    # cut off at 128, retried on the same model with 512: two calls, so "single call" would be wrong
    two = post("Which ocean is the largest?", Scripted("The Pacific.", cutoff=200), monkeypatch, OPTIMIZED)
    assert two["status"] == "complete" and two["budget"]["model_calls_used"] == 2
    last = two["assessment"]["reasons"][-1]
    assert "single call" not in last and last.endswith("checked after 1 earlier attempt was rejected")


# ---- call counts by kind ----------------------------------------------------------------------------------

def test_counts_separate_retries_escalations_and_verifications(monkeypatch):
    retry = post("Which ocean is the largest?", Scripted("The Pacific.", cutoff=200), monkeypatch, OPTIMIZED)
    assert retry["escalations"] == 1  # the trace field counts every follow-up answer call...
    assert live_view.call_counts(retry) == {"model calls": 2, "same-model retries": 1, "tier escalations": 0,
                                            "verification calls": 0}  # ...the page says which kind it was
    up = post("Which ocean is the largest?", Scripted("The Pacific.", cutoff=200), monkeypatch)  # standard
    assert live_view.call_counts(up)["tier escalations"] == 1 and live_view.call_counts(up)["same-model retries"] == 0
    risky = post("Can I take ibuprofen together with warfarin?", Scripted("Ask a pharmacist first."), monkeypatch)
    assert live_view.call_counts(risky) == {"model calls": 2, "same-model retries": 0, "tier escalations": 0,
                                            "verification calls": 1}


# ---- evidence labels ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("label, words", [
    ("tool_evidence", "Supported by tool evidence"),
    ("retrieved_evidence", "Supported by retrieved evidence"),
    ("model_cross_check", "agreement, not proof"),
    ("unverified_model_knowledge", "Unverified model knowledge"),
    ("insufficient_information", "Insufficient information"),
])
def test_every_evidence_label_has_plain_words(label, words):
    t = {"status": "complete", "assessment": {"evidence": label}}
    assert words in live_view.evidence_view(t)


def test_older_traces_without_a_label_say_so():
    assert live_view.evidence_view({"status": "complete", "assessment": {"decision": "accept"}}).endswith("(older trace)")
    assert "no evidence label applies" in live_view.evidence_view({"status": "failed"})


# ---- distinct visuals ----------------------------------------------------------------------------------------

def test_accepted_answer_is_green_with_its_evidence(monkeypatch):
    at = page("Which ocean is the largest?", Scripted("The Pacific."), monkeypatch)
    assert at.success[0].value == "**Answer:** The Pacific." and not at.error and not at.warning and not at.info
    assert any(m.value == "**Evidence:** Unverified model knowledge: nothing checked this answer" for m in at.markdown)


def test_clarification_is_blue_and_is_not_an_answer(monkeypatch):
    at = page("How heavy is it?", Scripted(), monkeypatch)
    assert at.info[0].value.startswith("**Clarification needed:** ") and not at.success and not at.error


def test_withheld_draft_is_amber_and_shows_the_draft(monkeypatch):
    at = page("Can I take ibuprofen together with warfarin?", Scripted("Yes, that is fine.", verdict="contradicted"),
              monkeypatch)
    assert not at.success and not at.error
    assert at.warning[0].value.startswith("**Answer withheld.** NeuroRoute produced a draft")
    assert at.code[0].value == "Yes, that is fine."


def test_failure_with_nothing_produced_is_red(monkeypatch):
    at = page("According to the staff travel manual, how many days of leave do interns get?", Scripted(), monkeypatch)
    assert not at.success and not at.warning
    assert at.error[0].value.startswith("**No answer released.**")
    assert "Terminal status `failed`, stop code `step_failed`." in " ".join(m.value for e in at.expander if e.label == "Diagnostic details" for m in e.markdown)


def test_metrics_show_each_kind_of_call(monkeypatch):
    at = page("Which ocean is the largest?", Scripted("The Pacific.", cutoff=200), monkeypatch, OPTIMIZED)
    m = metric_strip(at)
    assert m["Model calls (used / allowed)"] == "2 / 2"
    assert (m["Same-model retries"], m["Tier escalations"], m["Verification calls"]) == ("1", "0", "0")
    assert "Escalations" not in m  # the ambiguous combined counter is gone
