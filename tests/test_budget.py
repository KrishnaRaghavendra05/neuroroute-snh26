"""Compute budget: router allocation, enforcement, and the /ask HTTP boundary.
Usage numbers come from offline fixture providers."""
import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.budget import BudgetExhausted, ModelCallError, generate_within_budget, new_ledger
from neuroroute.config import Settings
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import BUDGETS, budget_for, route
from neuroroute.schemas import ComputeBudget, Estimate, Plan, PlanStep, Trace
from neuroroute.tools.calculator import calculate

S = Settings(groq_api_key="fixture")
OUT = 40  # fixture-reported output tokens


class Recorder:
    """Fake provider recording each call's model and max_tokens."""

    def __init__(self, out=OUT, fail=False, replies=None):
        self.out, self.fail, self.calls, self.replies = out, fail, [], list(replies or [])

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "prompt": messages[-1].content})
        if self.fail:
            raise ConnectionError("fixture provider down")
        return ProviderReply(self.replies.pop(0) if self.replies else "[fixture reply]", 100, self.out)


def gw(prov):
    return Gateway(prov, S)


def lim(calls, per_call, total):
    return ComputeBudget(max_model_calls=calls, max_tokens_per_call=per_call, max_output_tokens=total)


# ---- 1. router allocation ---------------------------------------------------------------

@pytest.mark.parametrize(
    "estimate_, expected",
    [
        (Estimate(difficulty=0.15, level="easy"), (2, 128, 256)),
        (Estimate(difficulty=0.5, level="medium"), (2, 256, 512)),
        (Estimate(difficulty=0.9, level="hard"), (3, 512, 1024)),
        (Estimate(difficulty=0.15, level="easy", risk=0.8), (3, 512, 1024)),  # verification planned
        (Estimate(difficulty=0.6, level="medium", risk=0.5), (3, 512, 1024)),  # at risk threshold
        (Estimate(difficulty=0.15, level="easy", risk=0.49), (2, 128, 256)),
        (Estimate(difficulty=0.44), (2, 128, 256)),                           # level fallback
        (Estimate(difficulty=0.75), (3, 512, 1024)),
    ],
)
def test_router_allocates_documented_budget(estimate_, expected):
    plan = route(estimate_)
    b = plan.budget
    assert (b.max_model_calls, b.max_tokens_per_call, b.max_output_tokens) == expected
    assert b == budget_for(estimate_)
    assert plan.budget_ms is None and plan.budget_usd is None
    assert sum(s.kind == "model" for s in plan.steps) == 1  # one-primary-model contract kept


def test_policy_table_not_mutated_by_plans():
    route(Estimate(difficulty=0.15, level="easy")).budget.max_model_calls = 99
    assert BUDGETS["easy"].max_model_calls == 2


# ---- 2. enforcement primitive (same code the executor uses) ---------------------------------

def test_remaining_request_tokens_cap_the_call():
    ledger = new_ledger(lim(3, 512, 1024))
    ledger.output_tokens_charged = 1007  # 17 tokens left of the request allowance
    prov = Recorder(out=10)
    res, cap = generate_within_budget(gw(prov), ledger, "large", "q")
    assert cap == 17 and prov.calls[0]["max_tokens"] == 17
    assert ledger.output_tokens_charged == 1017 and ledger.output_tokens_reported == 10


def test_call_limit_blocks_next_invocation_and_keeps_usage():
    ledger, prov = new_ledger(lim(2, 128, 1000)), Recorder()
    g = gw(prov)
    generate_within_budget(g, ledger, "small", "first")
    generate_within_budget(g, ledger, "small", "second")
    before = (len(prov.calls), ledger.model_dump())
    with pytest.raises(BudgetExhausted, match="model-call limit reached \\(2/2"):
        generate_within_budget(g, ledger, "small", "third")
    assert (len(prov.calls), ledger.model_dump()) == before
    assert ledger.output_tokens_reported == 2 * OUT


def test_token_allowance_blocks_next_invocation():
    ledger, prov = new_ledger(lim(5, 100, 120)), Recorder(out=100)
    g = gw(prov)
    generate_within_budget(g, ledger, "small", "first")          # cap 100, uses 100
    _, cap = generate_within_budget(g, ledger, "small", "second")  # only 20 left
    assert cap == 20 and ledger.output_tokens_remaining == 0      # used the last token: fine
    with pytest.raises(BudgetExhausted, match="output-token allowance exhausted"):
        generate_within_budget(g, ledger, "small", "third")
    assert [c["max_tokens"] for c in prov.calls] == [100, 20]
    assert ledger.model_calls_used == 2


def test_failed_call_counts_once_and_charges_reserved_cap():
    ledger, prov = new_ledger(lim(2, 128, 256)), Recorder(fail=True)
    res, cap = generate_within_budget(gw(prov), ledger, "small", "q")
    assert not res.ok and len(prov.calls) == 1
    assert ledger.model_calls_used == 1
    assert ledger.output_tokens_charged == cap == 128  # conservative reservation
    assert ledger.output_tokens_reported == 0          # never shown as measured usage


def test_missing_usage_is_charged_conservatively():
    ledger = new_ledger(lim(2, 128, 256))
    generate_within_budget(gw(Recorder(out=0)), ledger, "small", "q")
    assert ledger.output_tokens_charged == 128 and ledger.output_tokens_reported == 0


# ---- 2b. gateway raising mid-call: reserve, then reconcile -----------------------------------

class NullUsage(Recorder):
    """Provider returns a valid answer but with null output-token usage (not supplied)."""

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "prompt": messages[-1].content})
        return ProviderReply("fixture answer", 10, None)


class RaisingGateway:
    """Any gateway that raises from generate, after recording the cap it got."""

    def __init__(self):
        self.caps = []

    def generate(self, tier, messages, *, max_tokens=512, temperature=0.2):
        self.caps.append(max_tokens)
        raise ValueError("gateway blew up after the provider returned")


def ledger_view(ledger):
    return (ledger.model_calls_used, ledger.output_tokens_charged,
            ledger.output_tokens_reported, ledger.output_tokens_remaining)


def test_shared_function_keeps_reservation_when_gateway_raises():
    ledger, g = new_ledger(lim(2, 128, 256)), RaisingGateway()
    with pytest.raises(ModelCallError) as info:
        generate_within_budget(g, ledger, "small", "q")
    assert info.value.max_tokens == 128 and g.caps == [128]
    assert isinstance(info.value.__cause__, ValueError)
    assert ledger_view(ledger) == (1, 128, 0, 128)  # 128 of 256 left, nothing "measured"


def test_null_usage_through_real_gateway_keeps_answer_and_reservation():
    """Missing output usage is not an error: the answer survives, the supplied input
    count is kept, and the whole reservation stays charged (nothing is 'reported')."""
    ledger, prov = new_ledger(lim(2, 128, 256)), NullUsage()
    res, cap = generate_within_budget(gw(prov), ledger, "small", "q")
    assert res.ok and res.text == "fixture answer" and cap == 128
    assert (res.input_tokens, res.output_tokens, res.usage_missing) == (10, 0, ["output_tokens"])
    assert [c["max_tokens"] for c in prov.calls] == [128]
    assert ledger_view(ledger) == (1, 128, 0, 128)


class BadReply(Recorder):
    """Provider returns something the gateway cannot turn into a result (text None): the gateway raises."""

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "prompt": messages[-1].content})
        return ProviderReply(None, 10, 10)


def test_gateway_raising_after_provider_returned_keeps_reservation():
    ledger, prov = new_ledger(lim(2, 128, 256)), BadReply()
    with pytest.raises(ModelCallError):
        generate_within_budget(gw(prov), ledger, "small", "q")
    assert [c["max_tokens"] for c in prov.calls] == [128]
    assert ledger_view(ledger) == (1, 128, 0, 128)


def test_next_attempt_cannot_respend_failed_reservation():
    ledger = new_ledger(lim(3, 128, 256))
    with pytest.raises(ModelCallError):
        generate_within_budget(RaisingGateway(), ledger, "small", "first")
    prov = Recorder(out=10)
    _, cap = generate_within_budget(gw(prov), ledger, "small", "second")
    assert cap == 128 and prov.calls[0]["max_tokens"] == 128  # only the unreserved 128 is grantable
    assert ledger_view(ledger) == (2, 138, 10, 118)           # 128 reserved + 10 measured
    with pytest.raises(ModelCallError):
        generate_within_budget(RaisingGateway(), ledger, "small", "third")
    assert ledger_view(ledger) == (3, 256, 10, 0)  # third reservation capped at the 118 left


def test_success_reconciles_reservation_to_reported_usage():
    ledger = new_ledger(lim(2, 128, 256))
    generate_within_budget(gw(Recorder(out=40)), ledger, "small", "q")
    assert ledger_view(ledger) == (1, 40, 40, 216)


def test_blocked_call_adds_nothing():
    ledger, g = new_ledger(lim(1, 128, 256)), RaisingGateway()
    ledger.model_calls_used = 1
    before = ledger_view(ledger)
    with pytest.raises(BudgetExhausted):
        generate_within_budget(g, ledger, "small", "q")
    assert ledger_view(ledger) == before and g.caps == []


# ---- 3. executor ---------------------------------------------------------------------------

def test_executor_blocked_call_returns_budget_exhausted():
    prov = Recorder()
    plan = Plan(steps=[PlanStep(kind="model", tier="small")], budget=lim(0, 128, 256))
    t = execute(gw(prov), "q", plan)
    assert prov.calls == []
    assert t.status == "budget_exhausted" and t.answer == ""
    assert t.steps[0].status == "budget_exhausted" and "model-call limit" in t.stop_reason


def test_executor_failed_model_counts_once_retrieval_failure_counts_zero():
    prov = Recorder(fail=True)
    t = execute(gw(prov), "q", Plan(steps=[PlanStep(kind="model", tier="small")], budget=lim(2, 128, 256)))
    assert t.status == "failed" and t.budget.model_calls_used == 1 and t.steps[0].max_tokens == 128
    assert t.steps[0].output_tokens == 0 and "model step failed" in t.stop_reason

    prov2 = Recorder()
    plan = Plan(steps=[PlanStep(kind="retrieval"), PlanStep(kind="model", tier="small")], budget=lim(2, 128, 256))
    t2 = execute(gw(prov2), "q", plan)  # no retriever configured -> retrieval fails
    assert t2.status == "failed" and prov2.calls == []
    assert t2.budget.model_calls_used == 0 and t2.budget.output_tokens_charged == 0


def test_calculator_failure_before_generation_counts_zero():
    prov = Recorder()
    plan = Plan(steps=[PlanStep(kind="tool", tool="calculator"), PlanStep(kind="model", tier="small")],
                budget=lim(2, 128, 256))
    t = execute(gw(prov), "Calculate 12 / 0.", plan, tools={"calculator": calculate})
    assert [s.status for s in t.steps] == ["failed", "skipped"]
    assert t.budget.model_calls_used == 0 and prov.calls == []


def test_legacy_plan_and_trace_still_load_and_run_unbudgeted():
    old_plan = Plan.model_validate({"steps": [{"kind": "model", "tier": "small"}], "budget_ms": None})
    assert old_plan.budget is None
    prov = Recorder()
    t = execute(gw(prov), "q", old_plan)
    assert t.budget is None and t.status == "complete"
    assert prov.calls[0]["max_tokens"] == 512  # Gateway default, as before budgets existed
    old_trace = Trace.model_validate({"query": "q", "answer": "a", "status": "complete",
                                      "steps": [{"step": {"kind": "model", "tier": "small"}, "latency_ms": 1}]})
    assert old_trace.budget is None and old_trace.stop_reason is None and old_trace.steps[0].max_tokens is None


# ---- 4. HTTP boundary ------------------------------------------------------------------------

@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(prov):
    g = gw(prov)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: g)
    return prov


def test_easy_ask_budget_matches_provider_max_tokens(client):
    prov = use(Recorder())
    t = client.post("/ask", json={"query": "Who painted the Mona Lisa?"}).json()
    assert len(prov.calls) == 1 and prov.calls[0]["max_tokens"] == 128
    assert t["plan"]["budget"] == {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256,
                                   "max_tokens_per_verify_call": None, "max_tokens_per_truncation_retry": None}  # None = verifier uses the same cap
    assert t["steps"][0]["max_tokens"] == 128 and t["steps"][0]["output_tokens"] == OUT
    b = t["budget"]
    assert b["model_calls_used"] == 1 and b["output_tokens_reported"] == OUT == b["output_tokens_charged"]
    assert b["model_calls_remaining"] == 1 and b["output_tokens_remaining"] == 256 - OUT
    assert t["status"] == "complete"


def test_high_risk_ask_primary_and_verifier_share_one_ledger(client):
    # Day 4: the verify step is now a second budgeted call on the same ledger.
    prov = use(Recorder(replies=["Avoid combining them.", '{"verdict": "supported", "reason": "fixture"}']))
    t = client.post("/ask", json={"query": "Is it safe to take ibuprofen with warfarin?"}).json()
    assert [c["max_tokens"] for c in prov.calls] == [512, 512]
    assert [c["model"] for c in prov.calls] == [S.tiers["large"].model, S.tiers["medium"].model]
    assert [s["status"] for s in t["steps"]] == ["ok", "ok"]
    assert t["steps"][1]["max_tokens"] == 512
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["model_calls_remaining"] == 1
    assert t["budget"]["output_tokens_charged"] == 2 * OUT
    assert t["status"] == "complete" and t["escalations"] == 0


def test_ask_null_usage_releases_answer_and_keeps_reservation(client):
    prov = use(NullUsage())
    t = client.post("/ask", json={"query": "Who painted the Mona Lisa?"}).json()
    assert [c["max_tokens"] for c in prov.calls] == [128]
    step = t["steps"][0]
    assert step["status"] == "ok" and step["max_tokens"] == 128 and step["error"] is None
    assert (step["input_tokens"], step["output_tokens"], step["usage_missing"]) == (10, 0, ["output_tokens"])
    assert step["assessment"]["decision"] == "accept"  # the normal confidence check still ran
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_reported"],
            b["output_tokens_remaining"]) == (1, 128, 0, 128)
    assert t["status"] == "complete" and t["answer"] == "fixture answer"


def test_ask_gateway_raising_records_cap_and_keeps_reservation(client):
    prov = use(BadReply())
    t = client.post("/ask", json={"query": "Who painted the Mona Lisa?"}).json()
    assert [c["max_tokens"] for c in prov.calls] == [128]
    step = t["steps"][0]
    assert step["status"] == "failed" and step["max_tokens"] == 128
    assert "ModelCallError" in step["error"] and step["output_tokens"] == 0
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_reported"],
            b["output_tokens_remaining"]) == (1, 128, 0, 128)
    assert t["status"] == "failed" and t["answer"] == "" and "model step failed" in t["stop_reason"]


def test_executor_gateway_raise_records_cap():
    t = execute(RaisingGateway(), "q", Plan(steps=[PlanStep(kind="model", tier="small")], budget=lim(2, 128, 256)))
    assert t.steps[0].max_tokens == 128 and t.steps[0].status == "failed"
    assert ledger_view(t.budget) == (1, 128, 0, 128)


def test_consecutive_requests_have_independent_budgets(client):
    prov = use(Recorder())
    a = client.post("/ask", json={"query": "Who painted the Mona Lisa?"}).json()
    b = client.post("/ask", json={"query": "Who wrote the novel Dracula?"}).json()
    assert [c["max_tokens"] for c in prov.calls] == [128, 128]
    assert a["budget"]["model_calls_used"] == b["budget"]["model_calls_used"] == 1
    assert b["budget"]["output_tokens_remaining"] == 256 - OUT
