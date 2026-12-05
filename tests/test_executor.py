"""Offline executor tests: real Gateway + recording fake provider + fixture handlers."""
import re

import pytest

from neuroroute.config import Settings, TierSpec
from neuroroute.estimator import estimate
from neuroroute.executor import InvalidPlanError, execute
from neuroroute.models.gateway import Gateway, ProviderReply, cost_usd
from neuroroute.router import route
from neuroroute.schemas import Passage, Plan, PlanStep, ToolResult, Trace

SETTINGS = Settings(groq_api_key="test")
IN_TOK, OUT_TOK = 120, 30
DORM_Q = "According to the campus handbook, what is the total dorm fee for three semesters?"


class RecordingProvider:
    """Fake provider: records every call, returns fixed usage."""

    def __init__(self, reply="fixture answer", fail=False):
        self.reply, self.fail = reply, fail
        self.calls = []  # (model, user_prompt)

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, messages[-1].content))
        if self.fail:
            raise ConnectionError("provider down")
        return ProviderReply(self.reply, IN_TOK, OUT_TOK)


def gateway(**kw):
    prov = RecordingProvider(**kw)
    return Gateway(prov, SETTINGS), prov


def handbook(fee):
    """Fixture retriever: one passage with a semester fee and a source id."""
    def retrieve(query):
        return Passage(source="campus-handbook#housing-fees", text=f"Dorm fee: ${fee:,} per semester.")
    return retrieve


def fee_calculator(query, passages):
    """Fixture calculator: semester count from the query x fee from evidence."""
    words = {"two": 2, "three": 3, "four": 4}
    n = next((v for w, v in words.items() if w in query.lower()), None)
    fee = next((m.group(1) for p in passages if (m := re.search(r"\$([\d,]+)", p.text))), None)
    if n is None or fee is None:
        return ToolResult(status="not_applicable", detail="no fee x count in request")
    total = n * int(fee.replace(",", ""))
    return ToolResult(status="ok", output=f"{n} x {fee} = {total}")


def no_arithmetic(query, passages):
    return ToolResult(status="not_applicable", detail="price limit only, nothing to compute")


def statuses(trace):
    return [(s.step.kind, s.status) for s in trace.steps]


# ---- 1. direct fact ---------------------------------------------------------------

def test_direct_fact_three_arg_call():
    gw, prov = gateway()
    q = "Who painted the Mona Lisa?"
    t = execute(gw, q, route(estimate(q)))
    spec = SETTINGS.tiers["small"]
    assert len(prov.calls) == 1
    model, prompt = prov.calls[0]
    assert model == spec.model and q in prompt
    assert t.status == "complete" and t.answer == "fixture answer" and t.draft == ""
    # Day 4: a confidence check now runs; no independent evidence -> baseline score, accepted.
    assert t.confidence == 0.5 and t.assessment.decision == "accept"
    assert any("no independent evidence" in r for r in t.assessment.reasons)
    (step,) = t.steps
    assert (step.status, step.model, step.input_tokens, step.output_tokens) == ("ok", spec.model, IN_TOK, OUT_TOK)
    assert step.cost_usd == pytest.approx(cost_usd(spec, IN_TOK, OUT_TOK))
    assert t.total_cost_usd == pytest.approx(step.cost_usd)
    assert step.latency_ms >= 0 and step.started_at is not None


# ---- 2. retrieval -> calculator -> model (central acceptance) ---------------------

@pytest.mark.parametrize("fee, total", [(1200, "3600"), (1450, "4350")])
def test_retrieval_feeds_calculator_feeds_model(fee, total):
    gw, prov = gateway(reply=f"The total is {total}.")  # Day 4: draft must state the result
    plan = route(estimate(DORM_Q))
    assert [s.kind for s in plan.steps] == ["retrieval", "tool", "model"]
    t = execute(gw, DORM_Q, plan, retriever=handbook(fee), tools={"calculator": fee_calculator})

    assert t.status == "complete" and t.answer
    assert statuses(t) == [("retrieval", "ok"), ("tool", "ok"), ("model", "ok")]
    retr, calc, _ = t.steps
    assert retr.source == "campus-handbook#housing-fees" and f"{fee:,}" in retr.output
    assert calc.output.endswith(f"= {total}")
    (_, prompt), = prov.calls
    assert DORM_Q in prompt
    assert "campus-handbook#housing-fees" in prompt and f"${fee:,}" in prompt
    assert f"= {total}" in prompt


# ---- 3. inapplicable calculator ---------------------------------------------------

def test_inapplicable_calculator_recorded_and_model_still_runs():
    q = "Find a study room that costs under $50 near the library."
    plan = route(estimate(q))
    assert any(s.tool == "calculator" for s in plan.steps)  # estimator hint fires
    gw, prov = gateway()
    t = execute(gw, q, plan, tools={"calculator": no_arithmetic})
    assert ("tool", "not_applicable") in statuses(t)
    assert t.status == "complete" and t.answer
    (_, prompt), = prov.calls
    assert q in prompt and "Tool result" not in prompt


# ---- 4. missing handler / handler failure -----------------------------------------

def test_missing_calculator_blocks_and_preserves_evidence():
    gw, prov = gateway()
    t = execute(gw, DORM_Q, route(estimate(DORM_Q)), retriever=handbook(1200))
    assert statuses(t) == [("retrieval", "ok"), ("tool", "failed"), ("model", "skipped")]
    assert "calculator" in t.steps[1].error
    assert t.steps[0].source == "campus-handbook#housing-fees"
    assert t.status == "failed" and t.answer == "" and prov.calls == []


def test_missing_retriever_blocks_first_step():
    gw, prov = gateway()
    t = execute(gw, DORM_Q, route(estimate(DORM_Q)), tools={"calculator": fee_calculator})
    assert statuses(t)[0] == ("retrieval", "failed")
    assert all(s.status == "skipped" for s in t.steps[1:])
    assert prov.calls == []


@pytest.mark.parametrize(
    "calculator",
    [
        lambda q, p: (_ for _ in ()).throw(ZeroDivisionError("division by zero")),
        lambda q, p: ToolResult(status="error", detail="bad expression"),
    ],
    ids=["raises", "reports-error"],
)
def test_calculator_error_stops_before_model(calculator):
    gw, prov = gateway()
    t = execute(gw, DORM_Q, route(estimate(DORM_Q)), retriever=handbook(1200), tools={"calculator": calculator})
    assert t.steps[1].status == "failed" and t.steps[1].error
    assert t.steps[0].status == "ok" and prov.calls == []
    assert t.status == "failed"


# ---- 5. provider error ------------------------------------------------------------

def test_provider_error_recorded_and_verify_skipped():
    gw, prov = gateway(fail=True)
    plan = Plan(steps=[PlanStep(kind="model", tier="large"), PlanStep(kind="verify")])
    t = execute(gw, "Is it safe to take ibuprofen with warfarin?", plan)
    assert len(prov.calls) == 1
    assert statuses(t) == [("model", "failed"), ("verify", "skipped")]
    assert "provider down" in t.steps[0].error and t.steps[0].model == SETTINGS.tiers["large"].model
    assert t.status == "failed" and t.answer == "" and t.draft == ""


# ---- 5b. blank model output is a failure, not an answer ---------------------------

MODEL_ONLY = Plan(steps=[PlanStep(kind="model", tier="small")])
WITH_VERIFY = Plan(steps=[PlanStep(kind="model", tier="large"), PlanStep(kind="verify")])


@pytest.mark.parametrize(
    "reply, plan, tier, expected_steps",
    [
        ("", MODEL_ONLY, "small", [("model", "failed")]),
        ("   ", WITH_VERIFY, "large", [("model", "failed"), ("verify", "skipped")]),
        ("\n\t ", WITH_VERIFY, "large", [("model", "failed"), ("verify", "skipped")]),
    ],
)
def test_blank_model_reply_fails_but_keeps_metrics(reply, plan, tier, expected_steps):
    gw, prov = gateway(reply=reply)
    t = execute(gw, "What is the capital of Peru?", plan)
    assert len(prov.calls) == 1
    assert statuses(t) == expected_steps
    assert t.status == "failed" and t.answer == "" and t.draft == ""
    m, spec = t.steps[0], SETTINGS.tiers[tier]
    assert "empty response" in m.error
    assert (m.model, m.input_tokens, m.output_tokens) == (spec.model, IN_TOK, OUT_TOK)
    assert m.cost_usd == pytest.approx(cost_usd(spec, IN_TOK, OUT_TOK)) and m.cost_usd > 0
    assert m.started_at is not None and m.latency_ms >= 0
    assert t.total_cost_usd == pytest.approx(m.cost_usd)


# Day 4: with verify, the same "  Lima.\n" reply also reaches the verifier, which
# cannot parse it as a verdict -> withheld as failed; the draft keeps its formatting.
@pytest.mark.parametrize("plan, status, field", [(MODEL_ONLY, "complete", "answer"), (WITH_VERIFY, "failed", "draft")])
def test_nonblank_reply_keeps_original_formatting(plan, status, field):
    gw, _ = gateway(reply="  Lima.\n")
    t = execute(gw, "What is the capital of Peru?", plan)
    assert t.status == status and getattr(t, field) == "  Lima.\n"


# ---- 6. high risk, no distinct verifier model configured --------------------------

def test_high_risk_holds_draft_when_no_distinct_verifier():
    same = TierSpec("one-model-for-all-tiers", 0.1, 0.1)
    settings = Settings(groq_api_key="test", tiers={"small": same, "medium": same, "large": same})
    prov = RecordingProvider(reply="draft: avoid combining them")
    q = "Is it safe to take ibuprofen with warfarin?"
    t = execute(Gateway(prov, settings), q, route(estimate(q)))
    assert len(prov.calls) == 1
    assert statuses(t) == [("model", "ok"), ("verify", "pending")]
    assert t.status == "awaiting_verification"
    assert t.draft == "draft: avoid combining them" and t.answer == ""
    verify = t.steps[1]
    assert "verification unavailable" in verify.error
    assert verify.started_at is None and verify.latency_ms == 0 and verify.cost_usd == 0
    assert t.assessment.decision == "withhold" and t.budget.model_calls_used == 1


# ---- 7. malformed plans -----------------------------------------------------------

@pytest.mark.parametrize(
    "steps",
    [
        [PlanStep(kind="model")],                                            # no tier
        [PlanStep(kind="verify"), PlanStep(kind="model", tier="large")],     # verify first
        [PlanStep(kind="model", tier="small"), PlanStep(kind="retrieval")],  # retrieval after model
        [PlanStep(kind="retrieval")],                                        # no model
        [PlanStep(kind="model", tier="small"), PlanStep(kind="model", tier="large")],
        [PlanStep(kind="tool"), PlanStep(kind="model", tier="small")],       # unnamed tool
    ],
)
def test_malformed_plan_rejected_before_any_call(steps):
    gw, prov = gateway()
    called = []
    with pytest.raises(InvalidPlanError):
        execute(gw, "q", Plan(steps=steps), retriever=lambda q: called.append(q))
    assert prov.calls == [] and called == []


def test_caller_plan_not_mutated():
    plan = route(estimate(DORM_Q))
    before = plan.model_dump()
    gw, _ = gateway()
    execute(gw, DORM_Q, plan, retriever=handbook(1200), tools={"calculator": fee_calculator})
    assert plan.model_dump() == before


# ---- 7b. legacy trace loading ------------------------------------------------------

def _legacy(step_extra):
    return Trace.model_validate({
        "query": "legacy", "answer": "",
        "steps": [{"step": {"kind": "model", "tier": "small"}, "started_at": 1, "latency_ms": 2, **step_extra}],
    })


def test_legacy_step_with_error_loads_as_failed_and_round_trips():
    t = _legacy({"error": "upstream 503"})
    step = t.steps[0]
    assert (step.status, step.error) == ("failed", "upstream 503")
    assert t.status is None  # not enough info for an overall outcome
    back = Trace.model_validate_json(t.model_dump_json())
    assert back.steps[0].status == "failed" and back.steps[0].error == "upstream 503"


@pytest.mark.parametrize(
    "extra, status",
    [
        ({"output": "old answer"}, "ok"),                                  # legacy success
        ({"error": None}, "ok"),
        ({"error": "", "output": "x"}, "ok"),
        ({"error": "noted", "status": "not_applicable"}, "not_applicable"),  # explicit wins
        ({"error": "x", "status": "skipped"}, "skipped"),
    ],
)
def test_legacy_status_derivation_respects_explicit_and_success(extra, status):
    assert _legacy(extra).steps[0].status == status


# ---- 8. isolation + serialization -------------------------------------------------

def test_consecutive_requests_do_not_share_evidence_and_round_trip():
    gw, prov = gateway(reply="The total is 3600.")  # Day 5: agrees with the calculator, no regeneration
    first = execute(gw, DORM_Q, route(estimate(DORM_Q)), retriever=handbook(1200), tools={"calculator": fee_calculator})
    q2 = "Who painted the Mona Lisa?"
    second = execute(gw, q2, route(estimate(q2)))
    second_prompt = prov.calls[1][1]
    assert "campus-handbook" not in second_prompt and "1,200" not in second_prompt
    assert all(s.source is None for s in second.steps)

    for t in (first, second):
        back = Trace.model_validate_json(t.model_dump_json())
        assert back == t
        assert back.status == t.status and back.assessment == t.assessment  # outcome survives
        assert [(s.status, s.model, s.input_tokens, s.output_tokens, s.cost_usd) for s in back.steps] == [
            (s.status, s.model, s.input_tokens, s.output_tokens, s.cost_usd) for s in t.steps
        ]
        assert back.total_cost_usd == pytest.approx(t.total_cost_usd)
