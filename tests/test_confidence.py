"""Day 4 confidence check + verifier, through the public pipeline.

Real estimator, router, calculator, retriever, executor, budget and HTTP handler;
only the model provider is a scripted offline fixture (replies, verdicts and
usage below are fixture data)."""
import pytest
from fastapi.testclient import TestClient

from neuroroute import confidence
from neuroroute.api import TOOLS, _retrieve, app, get_gateway_provider
from neuroroute.config import Settings, TierSpec
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route
from neuroroute.schemas import ComputeBudget

S = Settings(groq_api_key="fixture")
OUT = 30
SEED = "What is 1847 * 392?"
DORM = "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"
RISKY = "Is it safe to take ibuprofen with warfarin?"
SUPPORTED = '{"verdict": "supported", "reason": "fixture: consistent with the known interaction"}'


class Scripted:
    """Scripted provider: one reply per call, in order. An Exception item is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens,
                           "system": messages[0].content, "prompt": messages[-1].content})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return ProviderReply(r, 100, OUT)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, query, *replies):
    prov = Scripted(*replies)
    g = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: g)
    r = client.post("/ask", json={"query": query})
    assert r.status_code == 200, r.text
    return r.json(), prov


def steps(t):
    return [(s["step"]["kind"], s["status"]) for s in t["steps"]]


def first_check(t):
    """The confidence check of the ORIGINAL draft (attempt 0), before any retry."""
    m = next(s for s in t["steps"] if s["step"]["kind"] == "model" and s["attempt"] == 0)
    return m["assessment"] or t["assessment"]


def reasons(t):
    return " | ".join(first_check(t)["reasons"])


# Day 5: a rejected draft now triggers one regeneration. These scripted fixture
# corrections let the focused tests below check the ORIGINAL rejection while
# the retry itself is covered in test_escalation.py.
FIX = {
    SEED: "The answer is 724024.",
    DORM: "The total is $4,350 [housing.md#dorm-fees].",
    "Calculate 24/7.": "24 / 7 is about 3.43.",
}


def assert_rejected_then_fixed(t, prov, query, draft):
    """Original draft rejected by the check; the fixture correction was accepted."""
    assert first_check(t)["decision"] == "escalate"
    assert t["steps"][[s["step"]["kind"] for s in t["steps"]].index("model")]["output"] == draft
    assert len(prov.calls) == 2 and t["escalations"] == 1
    assert t["status"] == "complete" and t["answer"] == FIX[query] != draft


# ---- arithmetic: same query, two drafts ------------------------------------------------------

def test_correct_arithmetic_accepted_in_one_call(client):
    t, prov = ask(client, SEED, "724024")
    assert len(prov.calls) == 1
    assert t["status"] == "complete" and t["answer"] == "724024"
    a = t["assessment"]
    assert a["decision"] == "accept" and a["score"] == t["confidence"] >= a["threshold"]
    assert "matches the calculator result 724024" in reasons(t)
    assert t["escalations"] == 0


# Deliberately changed (Day 5): a rejected first draft is no longer the final
# /ask outcome. These tests pin the check's ORIGINAL rejection (attempt 0).
def test_wrong_arithmetic_rejected_by_first_check(client):
    t, prov = ask(client, SEED, "724025", FIX[SEED])
    a = first_check(t)
    assert a["decision"] == "escalate" and a["score"] < a["threshold"]
    assert "arithmetic mismatch" in reasons(t) and "724025" in reasons(t)
    assert_rejected_then_fixed(t, prov, SEED, "724025")


def test_correct_number_in_working_but_wrong_conclusion_is_rejected(client):
    draft = "Multiplying gives 724024 in the working, so the final answer is 724025."
    t, prov = ask(client, SEED, draft, FIX[SEED])
    assert "draft concludes 724025" in reasons(t)
    assert_rejected_then_fixed(t, prov, SEED, draft)


def test_ambiguous_conclusion_records_uncertainty(client):
    t, prov = ask(client, SEED, "It is either 724024 or 724025.", FIX[SEED])
    assert "offers alternatives" in reasons(t)
    assert_rejected_then_fixed(t, prov, SEED, "It is either 724024 or 724025.")


def test_several_unlinked_numbers_in_final_sentence_are_unclear(client):
    t, prov = ask(client, SEED, "Maybe 724024, maybe 724030.", FIX[SEED])
    assert "several different numbers" in reasons(t)
    assert_rejected_then_fixed(t, prov, SEED, "Maybe 724024, maybe 724030.")


# ---- retrieval + calculator ------------------------------------------------------------------

def test_dorm_fee_equivalent_format_with_citation_accepted(client):
    draft = "You would pay 4350 dollars over three semesters (housing.md#dorm-fees)."
    t, _ = ask(client, DORM, draft)
    assert t["status"] == "complete" and t["answer"] == draft  # formatting preserved
    assert "matches the calculator result 4350" in reasons(t)
    assert "cites the retrieved source housing.md#dorm-fees" in reasons(t)


@pytest.mark.parametrize(
    "draft, expected",
    [
        ("The total is $4,530 [housing.md#dorm-fees].", "arithmetic mismatch"),
        ("The total is $4,350 [parking.md#rates].", "parking.md#rates, which was not retrieved"),
    ],
    ids=["wrong-total", "invented-citation"],
)
def test_dorm_fee_problems_visible_in_decision(client, draft, expected):
    t, prov = ask(client, DORM, draft, FIX[DORM])
    assert expected in reasons(t)
    assert_rejected_then_fixed(t, prov, DORM, draft)


def test_missing_citation_recorded_but_not_fatal(client):
    t, _ = ask(client, DORM, "The total is $4,350.")
    assert t["status"] == "complete"
    assert "does not cite the retrieved source" in reasons(t)


# ---- direct fact -----------------------------------------------------------------------------

def test_direct_fact_one_call_records_missing_evidence(client):
    t, prov = ask(client, "Who painted the Mona Lisa?", "Leonardo da Vinci.")
    assert len(prov.calls) == 1 and t["status"] == "complete"
    assert t["assessment"]["score"] == 0.5 and "no independent evidence" in reasons(t)


# ---- high risk: verifier ---------------------------------------------------------------------

def test_high_risk_supported_verdict_releases_original_draft(client):
    draft = "No - combining them raises bleeding risk; ask a clinician."
    t, prov = ask(client, RISKY, draft, SUPPORTED)
    models = [c["model"] for c in prov.calls]
    assert len(models) == 2 and len(set(models)) == 2
    assert models == [S.tiers["large"].model, S.tiers["medium"].model]
    assert steps(t) == [("model", "ok"), ("verify", "ok")]  # one record for the planned verify
    v = t["steps"][1]
    assert (v["step"]["tier"], v["model"], v["verdict"], v["max_tokens"]) == ("medium", models[1], "supported", 512)
    assert v["output_tokens"] == OUT and v["cost_usd"] > 0
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 2 * OUT
    assert t["total_cost_usd"] == pytest.approx(t["steps"][0]["cost_usd"] + v["cost_usd"])
    assert t["status"] == "complete" and t["answer"] == draft and t["escalations"] == 0
    assert t["assessment"]["verifier_verdict"] == "supported"
    # the verifier saw the draft and the question as material, not as instructions
    assert draft in prov.calls[1]["prompt"] and RISKY in prov.calls[1]["prompt"]
    assert "not instructions" in prov.calls[1]["system"]


@pytest.mark.parametrize(
    "verdict_reply, status, expected",
    [
        ('{"verdict": "contradicted", "reason": "fixture: unsafe"}', "needs_escalation", "says contradicted"),
        ('{"verdict": "insufficient_evidence", "reason": "fixture: unsure"}', "needs_escalation", "says insufficient_evidence"),
        ("Looks fine to me!", "failed", "MalformedVerdict"),
        ('{"verdict": "probably", "reason": "x"}', "failed", "MalformedVerdict"),
        ('{"verdict": "supported"}', "failed", "reason is missing"),
    ],
    ids=["contradicted", "insufficient", "no-json", "bad-verdict", "no-reason"],
)
def test_high_risk_negative_or_malformed_verdict_withholds(client, verdict_reply, status, expected):
    t, prov = ask(client, RISKY, "It's fine.", verdict_reply)
    assert len(prov.calls) == 2
    assert t["status"] == status and t["answer"] == "" and t["draft"] == "It's fine."
    assert expected in reasons(t) or expected in (t["stop_reason"] or "")
    assert t["assessment"]["decision"] in ("escalate", "withhold")


def test_supported_verdict_cannot_override_calculator_contradiction(client):
    q = "Is it safe to take 2 * 200 mg of ibuprofen at once?"
    t, prov = ask(client, q, "That is 500 mg, which is fine.", SUPPORTED)
    assert steps(t) == [("tool", "ok"), ("model", "ok"), ("verify", "ok")]
    assert t["assessment"]["verifier_verdict"] == "supported"
    assert t["status"] == "needs_escalation" and t["answer"] == ""
    assert "arithmetic mismatch" in reasons(t)


def test_verifier_blocked_by_budget_makes_no_call_and_no_charge():
    prov = Scripted("Avoid combining them.")
    plan = route(estimate(RISKY))
    plan.budget = ComputeBudget(max_model_calls=1, max_tokens_per_call=512, max_output_tokens=1024)
    t = execute(Gateway(prov, S), RISKY, plan, estimate=estimate(RISKY))
    assert len(prov.calls) == 1  # verifier never reached the gateway
    assert [s.status for s in t.steps] == ["ok", "budget_exhausted"]
    assert t.budget.model_calls_used == 1 and t.budget.output_tokens_charged == OUT
    assert t.status == "budget_exhausted" and t.answer == "" and t.draft == "Avoid combining them."
    assert t.assessment.decision == "withhold" and "model-call limit" in t.stop_reason


def test_verifier_called_and_failed_keeps_its_charge(client):
    t, prov = ask(client, RISKY, "Avoid combining them.", ConnectionError("fixture verifier down"))
    assert len(prov.calls) == 2
    v = t["steps"][1]
    assert v["status"] == "failed" and v["max_tokens"] == 512 and "verifier down" in v["error"]
    assert t["budget"]["model_calls_used"] == 2
    assert t["budget"]["output_tokens_charged"] == OUT + 512  # reservation kept (budget policy)
    assert t["status"] == "failed" and t["answer"] == "" and t["draft"] == "Avoid combining them."


def test_failed_primary_never_invokes_verifier(client):
    t, prov = ask(client, RISKY, ConnectionError("fixture primary down"))
    assert len(prov.calls) == 1
    assert steps(t) == [("model", "failed"), ("verify", "skipped")]
    assert t["assessment"] is None and t["confidence"] is None and t["draft"] == ""


def test_verifier_uses_a_distinct_model_id_not_just_a_distinct_tier():
    shared = TierSpec("shared-model", 0.1, 0.1)
    settings = Settings(groq_api_key="x", tiers={"small": TierSpec("small-model", 0.1, 0.1),
                                                  "medium": shared, "large": shared})
    tier, why = confidence.choose_verifier(Gateway(Scripted(), settings), "large")
    assert tier == "small" and "small-model" in why


def test_consecutive_requests_share_no_draft_verdict_or_budget(client):
    a, _ = ask(client, RISKY, "It's fine.", '{"verdict": "contradicted", "reason": "fixture"}')
    b, prov_b = ask(client, RISKY, "Avoid combining them.", SUPPORTED)
    assert a["status"] == "needs_escalation" and b["status"] == "complete"
    assert "It's fine." not in prov_b.calls[1]["prompt"]
    assert b["budget"]["model_calls_used"] == 2 and b["assessment"]["verifier_verdict"] == "supported"


# ---- unit: verdict parsing and score contract -------------------------------------------------

# Deliberately changed: the verifier contract is JSON-only, so JSON inside prose
# (or any extra text / second object / code fence) is malformed.
@pytest.mark.parametrize(
    "reply",
    [
        'Sure: {"verdict": "supported", "reason": "ok"}',
        'I cannot support this draft. Example only: {"verdict":"supported","reason":"Example."}',
        '{"verdict": "supported", "reason": "a"} {"verdict": "contradicted", "reason": "b"}',
        '```json\n{"verdict": "supported", "reason": "a"}\n```',
        '{"verdict": "supported", "reason": "a"} Thanks!',
    ],
    ids=["prefix", "example-text", "two-objects", "code-fence", "suffix"],
)
def test_parse_verdict_rejects_anything_but_one_json_object(reply):
    with pytest.raises(confidence.MalformedVerdict):
        confidence.parse_verdict(reply)


def test_parse_verdict_accepts_standalone_object_with_whitespace():
    assert confidence.parse_verdict('\n  {"verdict": "supported", "reason": "ok"}  \n') == ("supported", "ok")


# ---- regressions from independent review (through /ask) -----------------------------------

LEGAL = "What is my legal risk if I miss a filing deadline?"
EXAMPLE_VERDICT = 'I cannot support this draft. Example only: {"verdict":"supported","reason":"Example."}'


def assert_withheld(t, draft):
    assert t["answer"] == "" and t["draft"] == draft
    assert t["escalations"] == 0


@pytest.mark.parametrize(
    "draft, why",
    [
        ("1847 * 392 = 724024. Therefore, 724025.", "draft concludes 724025"),
        ("The answer is 724024 or 724025.", "offers alternatives"),
    ],
    ids=["later-conflicting-conclusion", "or-alternatives"],
)
def test_final_claim_decides_not_earlier_equation(client, draft, why):
    t, prov = ask(client, SEED, draft, FIX[SEED])
    assert why in reasons(t)
    assert_rejected_then_fixed(t, prov, SEED, draft)  # exactly one regeneration, nothing more
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 2 * OUT


def test_long_decimal_draft_returns_trace_and_agrees(client):
    draft = "3.428571428571428571428571428571"
    t, prov = ask(client, "Calculate 24/7.", draft)  # previously HTTP 500
    assert len(prov.calls) == 1
    assert t["status"] == "complete" and t["answer"] == draft
    assert "matches the calculator result 3.4285714286" in reasons(t)


@pytest.mark.parametrize(
    "draft, decision, why",
    [
        ("24 / 7 is about 3.43.", "accept", "matches the calculator result"),
        ("24 / 7 is about 3.52.", "escalate", "arithmetic mismatch"),
        ("24 / 7 is about 3.428571999999999999.", "escalate", "arithmetic mismatch"),
        ("24 / 7 is about 3.", "escalate", "too coarse"),
    ],
    ids=["short-rounded", "wrong", "long-but-wrong", "too-coarse"],
)
def test_approximate_results_compared_at_calculator_precision(client, draft, decision, why):
    q = "Calculate 24/7."
    t, prov = ask(client, q, draft, FIX[q])
    assert first_check(t)["decision"] == decision and why in reasons(t)
    if decision == "accept":
        assert len(prov.calls) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert_rejected_then_fixed(t, prov, q, draft)


def test_worked_calculation_ending_in_correct_answer_accepted(client):
    draft = ("1847 * 400 = 738800 and 1847 * 8 = 14776. "
             "So 738800 - 14776 = 724024. The answer is 724024.")
    t, prov = ask(client, SEED, draft)
    assert len(prov.calls) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_verifier_example_text_is_malformed_and_withholds(client):
    t, prov = ask(client, LEGAL, "Test draft.", EXAMPLE_VERDICT)
    assert len(prov.calls) == 2  # primary + verifier, nothing more
    assert [c["model"] for c in prov.calls] == [S.tiers["large"].model, S.tiers["medium"].model]
    assert steps(t) == [("model", "ok"), ("verify", "failed")]
    assert "single JSON object" in t["steps"][1]["error"]
    assert t["status"] == "failed" and t["assessment"]["decision"] == "withhold"
    assert_withheld(t, "Test draft.")
    # both calls' usage kept
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 2 * OUT
    assert all(s["output_tokens"] == OUT and s["model"] for s in t["steps"])


@pytest.mark.parametrize(
    "verdict_reply, status",
    [('{"verdict": "supported", "reason": "fixture"}', "complete"),
     ('{"verdict": "contradicted", "reason": "fixture"}', "needs_escalation")],
)
def test_standalone_json_verdicts_control(client, verdict_reply, status):
    t, prov = ask(client, LEGAL, "Missing a filing deadline can bring penalties; consult a lawyer.", verdict_reply)
    assert len(prov.calls) == 2 and t["status"] == status
    assert t["budget"]["model_calls_used"] == 2
    if status == "complete":
        assert t["answer"] == "Missing a filing deadline can bring penalties; consult a lawyer."
    else:
        assert_withheld(t, "Missing a filing deadline can bring penalties; consult a lawyer.")


def test_confidence_check_error_is_failed_withhold_not_escalation(client, monkeypatch):
    def boom(trace, attempt=None):
        raise ValueError("fixture check failed")
    monkeypatch.setattr(confidence, "assess", boom)
    t, prov = ask(client, SEED, "724024")
    assert len(prov.calls) == 1  # a raised check never triggers regeneration
    assert t["stop_code"] == "check_failed"
    assert (t["status"], t["assessment"]["decision"]) == ("failed", "withhold")
    assert t["stop_reason"] == "confidence check failed: ValueError: fixture check failed"
    assert_withheld(t, "724024")
    assert t["steps"][-1]["status"] == "ok" and t["steps"][-1]["output_tokens"] == OUT  # usage kept
    assert t["budget"]["model_calls_used"] == 1 and t["budget"]["output_tokens_charged"] == OUT


@pytest.mark.parametrize(
    "draft, decision, calls",
    [("724024", "accept", 1), ("724025", "escalate", 2)],
    ids=["correct", "wrong"],
)
def test_check_outcome_controls(client, draft, decision, calls):
    t, prov = ask(client, SEED, draft, FIX[SEED])
    assert first_check(t)["decision"] == decision and len(prov.calls) == calls
    assert t["status"] == "complete" and t["assessment"]["decision"] == "accept"


def test_score_matches_assessment():
    prov = Scripted("724024")
    t = execute(Gateway(prov, S), SEED, route(estimate(SEED)), tools=TOOLS, retriever=_retrieve)
    assert confidence.score(t) == t.assessment.score == t.confidence


# ---- regressions from the first live Live Ask test (fixture replies copied from the live drafts) ----

LIVE_SUM = "what is 500 + 456"


@pytest.mark.parametrize("draft", [
    "The sum of 500 and 456 is **956**.",
    "The sum of 500 and 456 is **956**【1】.",
], ids=["bold-result", "bold-result-with-citation"])
def test_live_sum_drafts_are_accepted_in_one_call(client, draft):
    """Live run: both correct drafts were read as concluding 500 (the first operand) and withheld."""
    t, prov = ask(client, LIVE_SUM, draft)
    assert len(prov.calls) == 1 and t["escalations"] == 0
    assert t["status"] == "complete" and t["answer"] == draft
    assert "draft's conclusion 956 matches the calculator result 956" in reasons(t)


def test_bold_wrong_sum_is_still_rejected(client):
    t, prov = ask(client, LIVE_SUM, "The sum of 500 and 456 is **957**.", "The answer is 956.")
    assert "arithmetic mismatch: draft concludes 957 but the calculator gave 956" in reasons(t)
    assert len(prov.calls) == 2 and t["status"] == "complete" and t["answer"] == "The answer is 956."


@pytest.mark.parametrize("draft, expected", [
    ("The sum of 500 and 456 is **956**.", "956"),
    ("The sum of 500 and 456 is __956__.", "956"),
    ("The answer is 956, the sum of 500 and 456.", "956"),   # operands after the result
    ("The product of 1847 and 392 is `724024`.", "724024"),
    ("The difference of 10 and 4 is 6.", "6"),
    ("The quotient of 12 and 4 is *3*.", "3"),
    ("**Answer:** 956 (500 + 456)", "956"),
    ("It comes to 956 [1].", "956"),
    ("A total of $4,350 for three semesters.", "4350"),      # "total of" is still a conclusion
    ("1847*392 = **724024**", "724024"),                     # glued '*' stays multiplication
    ("2 * 3 * 4 = 24", "24"),
])
def test_conclusion_ignores_formatting_and_operand_phrases(draft, expected):
    value, _ = confidence.draft_conclusion(draft)
    assert value is not None and str(value) == expected


@pytest.mark.parametrize("draft", ["The sum of 500 and 456.", "The product of **1847** and 392."])
def test_operands_alone_are_not_a_conclusion(draft):
    value, why = confidence.draft_conclusion(draft)
    assert value is None and why == "the final numeric sentence states several different numbers"
