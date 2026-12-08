"""Reliable profile: a knowledge-dependent answer that REQUIRES an independent check is withheld when the check
cannot complete or does not agree (independent review, 2026-12-07).

Reproduced defects: "The Rhine." and "It fell in 1991." were released as unverified when the independent
answerer timed out. Every case runs the real pipeline with SCRIPTED provider replies; no reply comes from a model."""
import pytest
from fastapi.testclient import TestClient

from neuroroute import reliability
from neuroroute.api import TOOLS, app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.models.provider_errors import ProviderError, classify
from neuroroute.planning import plan_request
from test_knowledge_aware_scenarios import PROFILES, S, Scripted, _api, ind, kinds, run

BERLIN = "In what year did the Berlin Wall fall?"
BUDAPEST = "Which river flows through Budapest?"


class Truncated(Scripted):
    """The independent reply is cut off at the token cap (finish_reason "length")."""

    def complete(self, model, messages, *, max_tokens, temperature):
        reply = super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)
        if self.calls[-1][0] == "independent":
            return ProviderReply(reply.text, 40, max_tokens, "length")
        return reply


def assert_withheld(t, outcome, calls_made):
    assert t.status == "failed" and t.answer == "" and t.stop_code == "answer_withheld", (t.status, t.answer)
    assert t.assessment.decision == "withhold" and t.assessment.evidence == "insufficient_information"
    kv = t.knowledge_verification
    assert kv is not None and kv.required and kv.method == "independent_answer"
    assert kv.outcome == outcome, kv
    assert not kv.released and kv.stop_reason and "withheld" in kv.stop_reason
    assert t.draft, "the held-back draft stays in the trace for inspection"
    assert t.budget.model_calls_used == calls_made <= t.budget.limits.max_model_calls


# ---------------------------------------------------------------- the reproduced defects

@pytest.mark.parametrize("q,draft", [(BUDAPEST, "The Rhine."), (BERLIN, "It fell in 1991.")],
                         ids=["rhine_timeout", "berlin_1991_timeout"])
def test_timeout_withholds_the_draft(q, draft):
    t, prov = run(q, "reliable", Scripted((draft,), (TimeoutError("read timed out"),)))
    assert kinds(prov) == ["draft", "independent"]
    assert_withheld(t, "timeout", 2)
    assert "timed out" in t.knowledge_verification.detail


def test_a_correct_draft_is_also_withheld_when_the_check_times_out():
    """Never manufacture success: the check did not happen, whatever the draft says."""
    t, _ = run(BUDAPEST, "reliable", Scripted(("The Danube.",), (TimeoutError("read timed out"),)))
    assert_withheld(t, "timeout", 2)


# ---------------------------------------------------------------- every failure mode

@pytest.mark.parametrize("cid,draft,independent,outcome", [
    ("malformed", "The Danube.", ("Danube",), "malformed"),
    ("malformed_json", "The Danube.", ('{"answer": "Danube"',), "malformed"),
    ("missing_certainty", "The Danube.", ('{"answer": "Danube"}',), "malformed"),
    ("provider_5xx", "The Danube.", (ProviderError(classify(status=503, body={"error": {"message": "overloaded"}})),),
     "provider_error"),
    ("rate_limit", "The Danube.", (ProviderError(classify(status=429, body={"error": {"message": "Rate limit"}})),),
     "provider_error"),
    ("auth", "The Danube.", (ProviderError(classify(status=401, body={"error": {"message": "Invalid API Key"}})),),
     "provider_error"),
    ("unexpected_exception", "The Danube.", (RuntimeError("connection reset"),), "provider_error"),
    ("explicit_disagreement", "The Rhine.", (ind("Danube"),), "conflict"),
    ("uncertain_independent", "The Danube.", (ind("Danube", False),), "unsupported"),
    ("independent_says_unknown", "The Danube.", (ind("I don't know"),), "unsupported"),
    ("inconclusive_comparison", "It flows through the middle of the city.", (ind("Danube"),), "inconclusive"),
    ("rejected_alternative", "It is the Rhine, not the Danube.", (ind("Danube"),), "conflict"),
], ids=lambda v: v if isinstance(v, str) and v.isidentifier() else None)
def test_required_check_failure_withholds(cid, draft, independent, outcome):
    t, prov = run(BUDAPEST, "reliable", Scripted((draft,), independent))
    assert kinds(prov) == ["draft", "independent"]
    assert_withheld(t, outcome, 2)


def test_truncated_independent_answer_withholds():
    t, prov = run(BUDAPEST, "reliable", Truncated(("The Danube.",), (ind("Danube"),)))
    assert kinds(prov) == ["draft", "independent"]
    assert_withheld(t, "truncated", 2)
    step = next(s for s in t.steps if s.step.args.get("against") == "independent_answer")
    assert step.check_outcome == "truncated" and step.cost_usd and step.cost_usd > 0  # still charged


def test_budget_exhausted_withholds_without_a_call():
    t, prov = run(BUDAPEST, "reliable", Scripted(("The Danube.",)), budget_calls=1)
    assert kinds(prov) == ["draft"]
    assert_withheld(t, "budget_exhausted", 1)


def test_missing_verifier_model_withholds():
    same = Settings(groq_api_key="offline-fixture", tiers={t: spec_for("openai/gpt-oss-20b")
                                                           for t in ("small", "medium", "large")})
    est = estimate(BUDAPEST)
    plan = plan_request(est, "auto", lambda t: same.tiers[t], PROFILES["reliable"])
    prov = Scripted(("The Danube.",))
    t = execute(Gateway(prov, same), BUDAPEST, plan, tools=TOOLS, estimate=est)
    assert kinds(prov) == ["draft"]
    assert_withheld(t, "no_verifier", 1)


def test_duplicate_model_identity_withholds_and_stays_charged(monkeypatch):
    monkeypatch.setattr(reliability, "cheapest_cross_checker", lambda gw, tier: (tier, "forced same tier"))
    t, prov = run(BUDAPEST, "reliable", Scripted(("The Danube.",), (ind("Danube"),)))
    (_, drafter), (_, checker) = prov.calls
    assert drafter == checker
    assert_withheld(t, "duplicate_model", 2)
    assert "not independent" in t.knowledge_verification.detail


def test_failed_independent_call_is_charged():
    t, _ = run(BUDAPEST, "reliable", Scripted(("The Danube.",), (TimeoutError("read timed out"),)))
    step = next(s for s in t.steps if s.step.args.get("against") == "independent_answer")
    assert step.status == "failed" and step.check_outcome == "timeout" and step.max_tokens
    assert t.budget.model_calls_used == 2


# ---------------------------------------------------------------- what still releases

def test_agreement_releases_as_a_model_cross_check():
    t, _ = run(BUDAPEST, "reliable", Scripted(("The Danube.",), (ind("Danube"),)))
    assert t.status == "complete" and t.assessment.evidence == "model_cross_check"
    kv = t.knowledge_verification
    assert kv.outcome == "agree" and kv.released and kv.stop_reason is None


def test_trusted_evidence_needs_no_independent_check():
    t, prov = run("Which element has the symbol Fe?", "knowledge_only", Scripted(("Iron.",)))
    assert kinds(prov) == ["draft"] and t.status == "complete"
    assert t.assessment.evidence == "retrieved_evidence"
    if t.knowledge_verification is not None:
        assert t.knowledge_verification.outcome == "trusted_evidence"


@pytest.mark.parametrize("profile", ["standard", "optimized"])
def test_standard_and_optimized_are_unchanged(profile):
    t, prov = run(BUDAPEST, profile, Scripted(("The Rhine.",)))
    assert kinds(prov) == ["draft"] and t.status == "complete" and t.answer == "The Rhine."
    assert t.knowledge_verification is None
    assert "knowledge_verification" not in t.model_dump()


# ---------------------------------------------------------------- POST /ask

def test_api_records_the_requirement_outcome_and_stop_reason(monkeypatch):
    prov = Scripted(("The Rhine.",), (TimeoutError("read timed out"),))
    t = _api(BUDAPEST, "reliable", prov, monkeypatch)
    assert t["status"] == "failed" and t["answer"] == ""
    kv = t["knowledge_verification"]
    assert kv["required"] is True and kv["outcome"] == "timeout" and kv["released"] is False
    assert kv["stop_reason"].startswith("answer withheld")
    step = next(s for s in t["steps"] if s["step"].get("args", {}).get("against") == "independent_answer")
    assert step["check_outcome"] == "timeout"


def test_api_standard_profile_has_no_knowledge_record(monkeypatch):
    t = _api(BUDAPEST, "standard", Scripted(("The Danube.",)), monkeypatch)
    assert "knowledge_verification" not in t and t["status"] == "complete"
