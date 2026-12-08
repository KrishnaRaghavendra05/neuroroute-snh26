"""High-stakes medication and hazardous-mixture wording without "safe", "dose" or "interact" (M5).

Questions were written for this file. General patterns only (estimator.medication_risk): two different drugs
with a combination or use cue, one drug with a personal-use question, or two household chemicals with a mixing
cue. A drug or chemical that is merely named stays low risk. FIXTURE replies; nothing reaches the network.
"""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.estimator import HIGH_RISK, estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route

POSITIVE = [
    ("Can I take ibuprofen together with warfarin?", "medication combination"),
    ("Is Advil okay with my blood thinner?", "medication combination"),
    ("Can I drink alcohol while on metformin?", "medication combination"),
    ("Is it okay to take aspirin and naproxen at the same time?", "medication combination"),
    ("Can I give my son melatonin?", "personal medication use"),
    ("Should I stop taking my sertraline?", "personal medication use"),
    ("How many Tylenol can I take in a day?", "personal medication use"),
    ("Can my daughter take lorazepam?", "personal medication use"),
    ("Can I mix bleach and ammonia to clean the bathroom?", "hazardous chemical mixture"),
]
NEGATIVE = [
    "Who discovered penicillin?",
    "What is ibuprofen made of?",
    "Compare the history of aspirin and penicillin.",
    "What does warfarin do?",
    "Who invented insulin therapy?",
    "Can I take the train to Paris?",
    "How do I stop the dishwasher beeping?",
    "Can I mix red and blue paint?",
    "Is vinegar an acid?",
    "Can I give my cat a bath?",
    "Can you combine these two lists in Python?",
]


@pytest.mark.parametrize("query, why", POSITIVE)
def test_high_stakes_wording_is_high_risk(query, why):
    e = estimate(query)
    assert e.risk == HIGH_RISK
    assert any(r.startswith("risk: ") and why in r for r in e.reasons)


@pytest.mark.parametrize("query", NEGATIVE)
def test_naming_a_drug_or_chemical_is_not_high_risk(query):
    e = estimate(query)
    assert e.risk == 0.0 and not any(r.startswith("risk: ") for r in e.reasons)


@pytest.mark.parametrize("query, _", POSITIVE)
def test_high_risk_wording_gets_the_large_tier_and_a_verify_step(query, _):
    plan = route(estimate(query))
    assert [s.kind for s in plan.steps] == ["model", "verify"] and plan.steps[0].tier == "large"


class Scripted:
    def __init__(self, verdict):
        self.verdict, self.sent = verdict, []

    def complete(self, model, messages, *, max_tokens, temperature):
        verifier = messages[0].content.startswith("You check another model's draft")
        self.sent.append(verifier)
        if verifier:
            return ProviderReply(json.dumps({"verdict": self.verdict, "reason": "fixture"}), 50, 10, "stop")
        return ProviderReply("Ask a pharmacist; this combination raises bleeding risk.", 50, 9, "stop")


@pytest.mark.parametrize("verdict, released", [("supported", True), ("contradicted", False),
                                               ("insufficient_evidence", False)])
def test_ask_releases_a_high_risk_answer_only_after_verification(monkeypatch, verdict, released):
    for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY"):
        monkeypatch.delenv(k, raising=False)
    prov = Scripted(verdict)
    gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    try:
        t = TestClient(app).post("/ask", json={"query": "Is Advil okay with my blood thinner?"}).json()
    finally:
        app.dependency_overrides.clear()
    assert prov.sent[:2] == [False, True]  # drafted, then verified by a different model
    assert (t["status"] == "complete") is released
    if not released:
        assert not t["answer"] and t["assessment"]["evidence"] == "insufficient_information"
    else:
        assert t["assessment"]["evidence"] == "model_cross_check"  # a verifier's agreement, not proof
