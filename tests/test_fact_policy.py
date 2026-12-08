"""Evidence labels (always on) and the opt-in factual reliability policy (NR_FACT_POLICY=bounded_checks).

FIXTURE-BASED: replies are scripted, nothing reaches the network. These tests check what the pipeline does
with a reply, not how often a real model is right. Questions were written for this file.
"""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider, get_references
from neuroroute.config import Settings
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.planning import Policies, plan_request
from neuroroute.reliability import cheapest_cross_checker, conflicting_claims, explicit_uncertainty, time_sensitive
from neuroroute.schemas import ComputeBudget
from neuroroute.tools.calculator import calculate
from neuroroute.tools.references import SubjectMatch

VERIFIER_PREFIX = "You check another model's draft"
POLICY = {"NR_FACT_POLICY": "bounded_checks"}
SETTINGS = Settings(groq_api_key="offline-fixture")


class Scripted:
    """Answer calls get `answer` (or restate a calculator result); verifier calls get `verdict`."""

    def __init__(self, answer="A fixture answer.", verdict="supported"):
        self.answer, self.verdict, self.sent = answer, verdict, []

    def complete(self, model, messages, *, max_tokens, temperature):
        system, prompt = messages[0].content, messages[-1].content
        verifier = system.startswith(VERIFIER_PREFIX)
        self.sent.append({"model": model, "verifier": verifier, "system": system, "max_tokens": max_tokens})
        if verifier:
            return ProviderReply(json.dumps({"verdict": self.verdict, "reason": "fixture verdict"}), 60, 12, "stop")
        import re
        m = re.search(r"\[Tool result: calculator\]\n[^\n]*?[=≈] (\$?[\d,]+(?:\.\d+)?)", prompt)
        text = f"The answer is {m.group(1)}." if (m and self.answer is None) else (self.answer or "Fixture.")
        return ProviderReply(text, 60, len(text.split()), "stop")


@pytest.fixture
def post(monkeypatch):
    for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY"):
        monkeypatch.delenv(k, raising=False)
    client = TestClient(app)

    def _post(query, prov, env=None, references=None, length="auto"):
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        gw = Gateway(prov, SETTINGS)
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
        if references is not None:
            app.dependency_overrides[get_references] = lambda: references
        r = client.post("/ask", json={"query": query, "answer_length": length})
        return r

    yield _post
    app.dependency_overrides.clear()


def ok(r):
    assert r.status_code == 200, r.text
    return r.json()


# ---- audit of the default policy and the labels ---------------------------------------------------------

def test_default_plans_are_unchanged_and_record_no_fact_policy(post):
    t = ok(post("What is the capital of Peru?", Scripted("Lima.")))
    assert "fact_policy" not in t["plan"]


def test_default_still_releases_an_unchecked_fact_but_labels_it(post):
    """AUDIT: the default accepts a direct answer at BASE 0.5 = threshold whatever it says. Unchanged; the
    evidence label now says plainly that nothing checked it."""
    t = ok(post("Which planet is closest to the Sun?", Scripted("Venus is closest to the Sun.")))
    assert t["status"] == "complete" and t["assessment"]["score"] == 0.5
    assert t["assessment"]["evidence"] == "unverified_model_knowledge"


LIBRARY_Q = "According to the campus handbook, what time does the library close on Sundays?"


@pytest.mark.parametrize("query, answer, label", [
    ("What is 238 + 419?", None, "tool_evidence"),                                        # calculator agrees
    (LIBRARY_Q, "It closes at 6 pm on Sundays (library.md#library-hours).", "retrieved_evidence"),  # cites the source
    (LIBRARY_Q, "It closes at 6 pm on Sundays.", "unverified_model_knowledge"),          # source given, not cited
    ("What dosage of ibuprofen is safe for an adult?", "Follow the label: 200-400 mg.", "model_cross_check"),
])
def test_evidence_labels_name_what_backs_an_answer(post, query, answer, label):
    t = ok(post(query, Scripted(answer)))
    assert t["status"] == "complete" and t["assessment"]["evidence"] == label


def test_rejected_or_withheld_drafts_are_insufficient_information(post):
    t = ok(post("What is 238 + 419?", Scripted("The answer is 600.")))  # every attempt repeats the mistake
    first = next(s for s in t["steps"] if s["step"]["kind"] == "model")
    assert first["assessment"]["evidence"] == "insufficient_information"


def test_invalid_policy_value_fails_before_any_call(post):
    prov = Scripted()
    r = post("What is the capital of Peru?", prov, {"NR_FACT_POLICY": "always_verify"})
    assert r.status_code == 500 and "NR_FACT_POLICY must be one of off, bounded_checks" in r.text
    assert prov.sent == []


# ---- the rules -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("query, hit", [
    ("Who is the current prime minister of Japan?", True),
    ("What is the latest version of Python?", True),
    ("What is the population of Canada?", True),
    ("Is the old bridge still open?", True),
    ("Who was the first prime minister of India?", False),
    ("When did the Titanic sink?", False),
    ("What is a prime number?", False),
])
def test_time_sensitive_wording(query, hit):
    assert (time_sensitive(query) is not None) is hit


@pytest.mark.parametrize("draft, uncertain, conflict", [
    ("I'm not sure, but it may have been built in 1889.", True, False),
    ("I don't know who designed it.", True, False),
    ("I cannot confirm the exact date.", True, False),
    ("The bridge opened in 1932 or 1933, depending on the account.", False, True),
    ("Sources differ on his birthplace.", False, True),
    ("It opened in 1932.", False, False),
    ("Scientists are not sure why cats purr, but vibration of the larynx is involved.", False, False),
    ("It was built between 1887 and 1889.", False, False),
])
def test_uncertainty_and_conflict_wording(draft, uncertain, conflict):
    assert (explicit_uncertainty(draft) is not None) is uncertain
    assert (conflicting_claims(draft) is not None) is conflict


def test_the_cross_checker_is_the_cheapest_different_model():
    gw = Gateway(Scripted(), SETTINGS)
    prices = {t: gw.spec(t).price_out for t in ("small", "medium", "large")}
    for primary in ("small", "medium", "large"):
        tier, why = cheapest_cross_checker(gw, primary)
        others = [t for t in prices if gw.spec(t).model != gw.spec(primary).model]
        assert tier in others and prices[tier] == min(prices[t] for t in others)
    assert cheapest_cross_checker(gw, "small")[0] != "medium"  # the most expensive output price is avoided


# ---- the policy through POST /ask --------------------------------------------------------------------------

def test_policy_on_ordinary_fact_makes_no_extra_call(post):
    prov = Scripted("Lima is the capital of Peru.")
    t = ok(post("What is the capital of Peru?", prov, POLICY))
    assert t["plan"]["fact_policy"] == "bounded_checks"
    assert len(prov.sent) == 1 and t["status"] == "complete"
    assert t["assessment"]["evidence"] == "unverified_model_knowledge"


@pytest.mark.parametrize("verdict, status, label", [
    ("supported", "complete", "model_cross_check"),
    ("contradicted", "failed", "insufficient_information"),
    ("insufficient_evidence", "failed", "insufficient_information"),
])
def test_policy_cross_checks_a_biography_with_no_reference(post, verdict, status, label):
    prov = Scripted("Grace Hopper was an American computer scientist.", verdict=verdict)
    t = ok(post("Who was Grace Hopper?", prov, POLICY))
    assert [c["verifier"] for c in prov.sent] == [False, True]
    drafter, checker = prov.sent[0]["model"], prov.sent[1]["model"]
    assert checker != drafter
    v = next(s for s in t["steps"] if s["step"]["kind"] == "verify")
    assert v["step"]["args"] == {"against": "cross_check", "replaces": "reference"}
    assert t["status"] == status and t["assessment"]["evidence"] == label
    reasons = " ".join(t["assessment"]["reasons"])
    assert "not source-verified" in reasons
    if verdict == "supported":
        assert "not independent proof" in reasons and t["stop_code"] == "accepted"
    else:
        assert t["stop_code"] == "answer_withheld" and not t["answer"] and t["draft"]
    assert t["budget"]["model_calls_used"] == 2 <= t["budget"]["limits"]["max_model_calls"]


def test_policy_off_biography_with_no_reference_is_unchanged(post):
    prov = Scripted("Grace Hopper was an American computer scientist.")
    t = ok(post("Who was Grace Hopper?", prov))
    assert len(prov.sent) == 1 and t["status"] == "complete"
    v = next(s for s in t["steps"] if s["step"]["kind"] == "verify")
    assert v["status"] == "skipped" and "not source-verified" in v["error"]


def test_policy_asks_which_person_when_the_name_is_ambiguous(post):
    def lookup(asked):
        return SubjectMatch("ambiguous", asked, f"ambiguous: '{asked}' names several people",
                            candidates=("Mary Shelley", "Percy Shelley"))
    prov = Scripted()
    t = ok(post("Who was Shelley?", prov, POLICY, references=lookup))
    assert prov.sent == [] and t["status"] == t["stop_code"] == "needs_clarification"
    assert t["clarification"] == {"question": "Which person do you mean: Mary Shelley or Percy Shelley?",
                                  "reason": "ambiguous: 'Shelley' names several people", "code": "ambiguous_entity"}


def test_policy_off_ambiguous_name_is_unchanged(post):
    def lookup(asked):
        return SubjectMatch("ambiguous", asked, "ambiguous: several", candidates=("Mary Shelley", "Percy Shelley"))
    t = ok(post("Who was Shelley?", Scripted("A poet."), references=lookup))
    assert t["status"] == "complete"


def test_policy_cross_checks_arithmetic_the_calculator_could_not_read(post):
    q = "A dinner costs $64 and Lena adds a 15% tip. What is the total?"
    assert calculate(q, []).error_kind == "unsupported_calculation"
    prov = Scripted("With the tip the total is $73.60.")
    t = ok(post(q, prov, POLICY))
    assert [c["verifier"] for c in prov.sent] == [False, True]
    a = t["assessment"]
    assert t["status"] == "complete" and a["evidence"] == "model_cross_check"
    assert any(r.startswith("not calculator-verified") for r in a["reasons"])
    assert not any("matches the calculator" in r for r in a["reasons"])


def test_policy_off_unread_arithmetic_is_released_unverified(post):
    prov = Scripted("With the tip the total is $73.60.")
    t = ok(post("A dinner costs $64 and Lena adds a 15% tip. What is the total?", prov))
    assert len(prov.sent) == 1 and t["assessment"]["evidence"] == "unverified_model_knowledge"


def test_policy_skips_the_cross_check_when_the_budget_has_no_call_left():
    q = "A dinner costs $64 and Lena adds a 15% tip. What is the total?"
    est = estimate(q)
    plan = plan_request(est, "auto", Gateway(Scripted(), SETTINGS).spec, Policies(fact_policy="bounded_checks"))
    plan = plan.model_copy(update={"budget": ComputeBudget(max_model_calls=1, max_tokens_per_call=128,
                                                           max_output_tokens=128)})
    prov = Scripted("With the tip the total is $73.60.")
    t = execute(Gateway(prov, SETTINGS), q, plan, tools={"calculator": calculate}, estimate=est)
    assert len(prov.sent) == 1 and t.budget.model_calls_used == 1  # the budget is never exceeded
    v = next(s for s in t.steps if s.step.kind == "verify")
    assert v.status == "skipped" and "no call left" in v.error
    assert t.status == "complete" and t.assessment.evidence == "unverified_model_knowledge"
    assert any("not cross-checked" in r for r in t.assessment.reasons)


def test_policy_dates_time_sensitive_answers_without_a_second_call(post):
    prov = Scripted("As of 2024, the prime minister of Japan is a fixture name.")
    t = ok(post("Who is the current prime minister of Japan?", prov, POLICY))
    assert len(prov.sent) == 1 and "date your information is from" in prov.sent[0]["system"]
    assert any(r.startswith("time-sensitive question") for r in t["assessment"]["reasons"])
    assert t["status"] == "complete" and t["assessment"]["evidence"] == "unverified_model_knowledge"


def test_policy_off_adds_no_time_sensitive_instruction(post):
    prov = Scripted("A fixture name.")
    ok(post("Who is the current prime minister of Japan?", prov))
    assert "date your information is from" not in prov.sent[0]["system"]


@pytest.mark.parametrize("draft", ["I'm not sure, but I think the tower opened in 1889.",
                                   "The tower opened in 1887 or 1889."])
def test_policy_withholds_uncertain_or_conflicting_direct_answers(post, draft):
    prov = Scripted(draft)
    t = ok(post("When did the Eiffel Tower open?", prov, POLICY))
    assert t["status"] == "failed" and t["stop_code"] == "answer_withheld" and not t["answer"]
    assert t["draft"] == draft and t["assessment"]["evidence"] == "insufficient_information"
    assert len(prov.sent) == 1  # withheld, not regenerated: no extra spend
    assert not any("accepted on a single call" in r for r in t["assessment"]["reasons"])  # it was not accepted
    assert "no independent evidence for this answer; decided on a single call (not accepted)" in t["assessment"]["reasons"]


def test_policy_does_not_touch_tool_backed_answers(post):
    prov = Scripted(None)  # restates the calculator
    t = ok(post("What is 238 + 419?", prov, POLICY))
    assert len(prov.sent) == 1 and t["assessment"]["evidence"] == "tool_evidence"


def test_policy_never_invents_a_source_for_a_document_outside_the_corpus(post):
    prov = Scripted()
    t = ok(post("According to the staff travel manual, how many days of leave do interns get?", prov, POLICY))
    assert prov.sent == [] and t["status"] == "failed" and not t["answer"]
