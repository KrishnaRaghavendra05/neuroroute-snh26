"""EXPERIMENTAL adaptive first-call allocation (NR_TOKEN_POLICY=adaptive_first_call).

Every model reply, token count and finish reason here is SCRIPTED FIXTURE data, and every question
is a fresh synthetic one (no evaluation text). What is real: the estimator, router, planning path,
budget ledger, executor, confidence check, calculator, local retriever and reference collection,
and (in the HTTP tests) the GroqProvider request builder behind an offline httpx.MockTransport.
No request leaves the process. These tests prove the mechanics, never a performance gain."""
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from neuroroute import router
from neuroroute.api import app, get_gateway_provider
from neuroroute.budget import BudgetExhausted, generate_within_budget, new_ledger, next_call_cap
from neuroroute.config import Settings, TierSpec, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.models.groq_provider import GroqProvider
from neuroroute.planning import Policies, plan_request, read_policy
from neuroroute.router import BUDGETS, COMPLEX_FIRST_CAP, MULTI_STEP_FIRST_CAP, route
from neuroroute.schemas import ComputeBudget, Estimate, Plan, PlanStep, TokenPolicy, Trace

ROOT = Path(__file__).resolve().parent.parent
if "benchmark" in sys.modules:
    bm = sys.modules["benchmark"]
else:
    _spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    bm = importlib.util.module_from_spec(_spec)
    sys.modules["benchmark"] = bm
    _spec.loader.exec_module(bm)
sys.path.insert(0, str(ROOT / "dashboard"))
import demo  # noqa: E402

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
ADAPTIVE, RETRY, PRICE = "adaptive_first_call", "same_model_larger_cap", "price_dominant"
COMBINED = {"NR_TRUNCATION_RETRY": RETRY, "NR_MEDIUM_DRAFTER": PRICE}           # configuration A
CANDIDATE = {**COMBINED, "NR_TOKEN_POLICY": ADAPTIVE}                           # configuration B

# Fresh synthetic questions, one per workload shape.
FACT = "Which river flows through Cairo?"
ARITH = "What is 734 * 19?"
SHOPPING = ("Pens cost $1.25 each and notebooks cost $3.40 each. Lena buys 6 pens and 4 notebooks and pays "
            "with a $50 note. How much change does she receive?")
PERCENT = "A jacket is priced at $80. It is discounted by 15% and then 8% sales tax is added. What is the final price?"
PERCENT_DIRECT = "What is 15% of 240?"
GROWTH = "A town of 12,000 people grows by 5% each year for 3 years. What is the population afterwards?"
DECAY = "A 900 g sample loses half of its mass every 6 hours. How many grams remain after 18 hours?"
CONSTRAINTS = "Choose a whole number that is at least 20, at most 40 and a multiple of 9. Which numbers qualify?"
ORDERING = "Kim is taller than Lee, and Lee is taller than Max. Who is the shortest?"
COUNTING = "How many integers from 1 to 200 inclusive are multiples of 7?"   # calculator: count = 28
HANDBOOK = "According to the campus handbook, what is the total single-room dorm fee for two semesters?"  # $3,780
RISKY = "Is it safe to take ibuprofen with warfarin?"
BIOGRAPHY = "Who is Ali Hazelwood?"
EXPLAIN = "Why does ice float on water?"
PUZZLE = ("Five runners finish a race. Ava beats Ben, Cal finishes after Dee but before Ben, Eli is not last, exactly "
          "one runner finishes between Ava and Cal, and Dee is faster than Ava but slower than Eli. Who finishes "
          "last, and who is fastest?")


class Scripted:
    """FIXTURE provider. Each script item: (text, output_tokens | None (= the cap sent) | "missing",
    finish_reason) or an Exception to raise. Records model, cap, prompt of every call."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "prompt": messages[-1].content})
        if not self.script:
            raise AssertionError(f"unexpected extra call to {model}")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text, out, finish = item
        out = None if out == "missing" else (max_tokens if out is None else out)
        return ProviderReply(text, 100, out, finish_reason=finish)


def caps(prov):
    return [(c["model"], c["max_tokens"]) for c in prov.calls]


def model_steps(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model"]


@pytest.fixture
def ask(monkeypatch):
    client = TestClient(app)

    def _ask(query, *script, env=CANDIDATE, settings=S, **body):
        for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        prov = Scripted(*script)
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, settings))
        r = client.post("/ask", json={"query": query, **body})
        return r, prov

    yield _ask
    app.dependency_overrides.clear()


def plan_for(query, policies=Policies(RETRY, PRICE, ADAPTIVE), length="auto"):
    return plan_request(estimate(query), length, S.tiers.__getitem__, policies)


# ==== 1-13: allocation per question shape, through POST /ask =========================================

def test_01_direct_fact_keeps_the_route_cap(ask):
    r, prov = ask(FACT, ("The Nile flows through Cairo.", 9, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 128)]
    fc = t["plan"]["first_call"]
    assert (fc["workload"], fc["first_call_cap"], fc["triggers"]) == ("direct", 128, [])
    assert "max_tokens_first_call" not in t["plan"]["budget"]  # budget unchanged: no first-call override
    assert t["plan"]["budget"]["max_tokens_per_truncation_retry"] == 512  # the same-model retry is kept


def test_02_bare_arithmetic_keeps_the_route_cap(ask):
    r, prov = ask(ARITH, ("734 * 19 = 13946.", 8, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 128)]
    assert t["plan"]["first_call"]["workload"] == "direct" and t["estimate"]["signals"]["bare_arithmetic"] is True


def test_03_multi_step_shopping_gets_512_on_the_first_call(ask):
    r, prov = ask(SHOPPING, ("6 x $1.25 + 4 x $3.40 = $21.10, so the change is $28.90.", 240, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 512)]
    fc = t["plan"]["first_call"]
    assert (fc["workload"], fc["first_call_cap"], fc["route_cap"]) == ("multi_step", 512, 128)
    assert fc["triggers"] == ["word problem combining 5 quantities"]
    assert (fc["max_output_tokens"], fc["route_max_output_tokens"]) == (640, 640)  # total unchanged
    assert "request total 640 unchanged" in fc["explanation"]
    b = t["plan"]["budget"]
    assert (b["max_tokens_first_call"], b["max_tokens_per_call"], b["max_output_tokens"], b["max_model_calls"],
            b["max_tokens_per_truncation_retry"]) == (512, 128, 640, 2, None)
    assert model_steps(t)[0]["max_tokens"] == 512 and t["budget"]["output_tokens_charged"] == 240


def test_04_percentage_chain_is_multi_step_and_a_bare_percentage_is_direct():
    chain, bare = plan_for(PERCENT), plan_for(PERCENT_DIRECT)
    assert chain.first_call.workload == "multi_step" and chain.budget.max_tokens_first_call == 512
    assert "1 dependent step(s)" in chain.first_call.triggers
    assert bare.first_call.workload == "direct" and bare.budget.max_tokens_first_call is None


def test_05_compound_growth_and_decay_are_multi_step(ask):
    for q in (GROWTH, DECAY):
        assert plan_for(q).first_call.workload == "multi_step"
    assert estimate(GROWTH).level == "medium"  # a dependent step + quantities: medium, price-drafted on large
    r, prov = ask(GROWTH, ("12,000 x 1.05^3 = 13,891.5, so about 13,892 people.", 300, "stop"))
    assert r.json()["status"] == "complete" and caps(prov) == [(LARGE, 512)]


def test_06_multiple_constraints_get_512_on_a_medium_route(ask):
    p = plan_for(CONSTRAINTS)
    assert p.first_call.workload == "multi_step" and "0 comparison(s) and 2 constraint(s)" in p.first_call.triggers
    assert (p.budget.max_tokens_first_call, p.budget.max_tokens_per_call, p.budget.max_output_tokens) == (512, 256, 768)


def test_07_logical_ordering_gets_512_and_drafts_on_the_price_dominant_tier(ask):
    r, prov = ask(ORDERING, ("Max is the shortest.", 120, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(LARGE, 512)]  # nominal medium drafted on large
    model = next(s for s in t["plan"]["steps"] if s["kind"] == "model")
    assert model["args"]["nominal_tier"] == "medium" and "drafted on large" in model["args"]["drafter_reason"]
    assert t["plan"]["first_call"]["triggers"] == ["3 comparison(s) and 0 constraint(s)"]


def test_08_integer_counting_gets_512_and_keeps_the_calculator_check(ask):
    r, prov = ask(COUNTING, ("There are 28 such integers.", 200, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 512)]
    assert "counts integers in a range" in t["plan"]["first_call"]["triggers"]
    assert "count = 28" in prov.calls[0]["prompt"]  # calculator evidence still reaches the model


def test_09_retrieval_with_arithmetic_gets_512_and_keeps_its_evidence(ask):
    r, prov = ask(HANDBOOK, ("Two semesters cost $3,780 [housing.md#dorm-fees].", 150, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 512)]
    assert t["plan"]["first_call"]["triggers"] == ["retrieval combined with a computed amount"]
    assert "housing.md#dorm-fees" in prov.calls[0]["prompt"] and "$3,780" in prov.calls[0]["prompt"]


def test_10_high_risk_verification_route_is_unchanged(ask):
    assert plan_for(RISKY).budget == route(estimate(RISKY), "auto", RETRY).budget
    verdict = json.dumps({"verdict": "supported", "reason": "fixture"})
    r, prov = ask(RISKY, ("Combining them raises bleeding risk; ask a clinician.", 60, "stop"), (verdict, 20, "stop"))
    t = r.json()
    assert t["plan"]["first_call"]["workload"] == "not_applied"
    assert "verify step is planned" in t["plan"]["first_call"]["explanation"]
    assert caps(prov) == [(LARGE, 512), (MEDIUM, 512)]  # draft and a distinct verifier keep the routed caps
    assert t["status"] == "complete" and [s["step"]["kind"] for s in t["steps"]][-1] == "verify"


def test_11_biography_reference_verification_is_unchanged(ask):
    assert plan_for(BIOGRAPHY).budget == route(estimate(BIOGRAPHY), "auto", RETRY).budget
    verdict = json.dumps({"verdict": "supported", "reason": "fixture"})
    r, prov = ask(BIOGRAPHY, ("Ali Hazelwood is a novelist [people.json#ali-hazelwood].", 30, "stop"),
                  (verdict, 20, "stop"))
    t = r.json()
    assert t["plan"]["first_call"]["workload"] == "not_applied"
    assert [c["max_tokens"] for c in prov.calls] == [128, 128]  # draft + reference verifier, as routed
    assert prov.calls[0]["model"] != prov.calls[1]["model"]


@pytest.mark.parametrize("length,cap", [("brief", 128), ("detailed", 2048)])
def test_12_13_explicit_brief_and_detailed_keep_their_caps(ask, length, cap):
    assert plan_for(SHOPPING, length=length).budget == route(estimate(SHOPPING), length, RETRY).budget
    r, prov = ask(SHOPPING, ("The change is $28.90.", 40, "stop"), answer_length=length)
    t = r.json()
    assert caps(prov) == [(SMALL, cap)] and t["plan"]["first_call"]["workload"] == "not_applied"
    assert "explicit answer length" in t["plan"]["first_call"]["explanation"]


# ==== 14-21: truncation, failures and budgets ==========================================================

def test_14_cut_off_512_first_call_is_never_followed_by_a_smaller_cap(ask):
    r, prov = ask(SHOPPING, ("6 x 1.25 = 7.50; 4 x 3.40 = 13.60; total", None, "length"))
    t = r.json()
    assert caps(prov) == [(SMALL, 512)]  # no 128-token escalation after a 512 cut-off
    assert t["status"] == "budget_exhausted" and t["stop_code"] == "budget_exhausted" and t["answer"] == ""
    assert t["draft"].startswith("6 x 1.25")  # held back, never released
    blocked = model_steps(t)[-1]
    assert blocked["status"] == "budget_exhausted" and blocked["attempt"] == 1 and blocked["max_tokens"] is None
    assert "cut off at its 512-token cap and a regeneration could use at most 128 output tokens" in blocked["error"]
    assert t["stop_reason"].startswith("follow-up not attempted:") and t["escalations"] == 0
    assert t["budget"]["model_calls_used"] == 1


def test_14b_cut_off_direct_first_call_still_gets_the_larger_same_model_retry(ask):
    r, prov = ask(FACT, ("The river through Cairo is", None, "length"), ("The Nile.", 5, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 128), (SMALL, 512)]


def test_15_second_call_truncation_is_withheld_within_the_call_ceiling(ask):
    r, prov = ask(FACT, ("The river", None, "length"), ("The river through Cairo is", None, "length"))
    t = r.json()
    assert caps(prov) == [(SMALL, 128), (SMALL, 512)]
    assert t["status"] == "budget_exhausted" and t["answer"] == "" and t["budget"]["model_calls_used"] == 2


def test_15b_escalate_policy_with_adaptive_does_not_repeat_an_equal_cap(ask):
    r, prov = ask(FACT, ("The river", None, "length"), env={"NR_TOKEN_POLICY": ADAPTIVE})
    t = r.json()
    assert caps(prov) == [(SMALL, 128)]  # the original escalate policy would send medium 128
    assert t["status"] == "budget_exhausted" and "at most 128 output tokens" in t["stop_reason"]


def test_16_blank_replies(ask):
    r, prov = ask(SHOPPING, ("", 12, "stop"))
    assert r.json()["stop_code"] == "step_failed" and caps(prov) == [(SMALL, 512)]
    r, prov = ask(SHOPPING, ("", None, "length"))  # cut off before any visible text
    t = r.json()
    assert t["status"] == "budget_exhausted" and t["answer"] == "" and caps(prov) == [(SMALL, 512)]


def test_17_missing_usage_keeps_the_reservation_and_marks_cost_unknown(ask):
    r, prov = ask(SHOPPING, ("The change is $28.90.", "missing", "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(SMALL, 512)]
    assert t["budget"]["output_tokens_charged"] == 512 and t["budget"]["output_tokens_reported"] == 0
    assert t["total_cost_usd"] is None and t["usage_unavailable_models"] == [SMALL]


def test_17b_regeneration_after_a_fully_charged_first_call_still_gets_the_route_cap(ask):
    r, prov = ask(COUNTING, ("There are 29.", "missing", "stop"), ("There are 28.", 20, "stop"))
    t = r.json()
    assert caps(prov) == [(SMALL, 512), (MEDIUM, 128)]  # 640 - 512 reserved = exactly 128 left
    assert t["status"] == "complete" and t["budget"]["output_tokens_charged"] == 512 + 20


def test_18_provider_timeout_is_a_failed_step_with_its_cap_recorded(ask):
    r, prov = ask(SHOPPING, httpx.ReadTimeout("fixture timeout"))
    t = r.json()
    assert t["status"] == "failed" and t["stop_code"] == "step_failed" and caps(prov) == [(SMALL, 512)]
    first = model_steps(t)[0]
    assert first["max_tokens"] == 512 and "ReadTimeout" in first["error"] and first["cost_usd"] is None
    assert t["budget"]["output_tokens_charged"] == 512


def test_19_call_ceiling_still_ends_a_rejected_chain(ask):
    r, prov = ask(COUNTING, ("There are 29.", 30, "stop"), ("There are 29.", 20, "stop"))
    t = r.json()
    assert caps(prov) == [(SMALL, 512), (MEDIUM, 128)]
    assert t["status"] == "budget_exhausted" and "model-call limit reached (2/2" in t["stop_reason"]


def test_20_output_token_allowance_blocks_before_the_gateway():
    limits = ComputeBudget(max_model_calls=3, max_tokens_per_call=128, max_output_tokens=512, max_tokens_first_call=512)
    ledger, prov = new_ledger(limits), Scripted(("partial", "missing", "stop"))
    gw = Gateway(prov, S)
    _, cap = generate_within_budget(gw, ledger, "small", "q", kind="first_call")
    assert cap == 512 and ledger.output_tokens_charged == 512 and next_call_cap(ledger) == 0
    with pytest.raises(BudgetExhausted, match="output-token allowance exhausted"):
        generate_within_budget(gw, ledger, "medium", "q")
    assert len(prov.calls) == 1


def test_20b_first_call_cap_is_clipped_to_the_remaining_request_allowance():
    ledger = new_ledger(ComputeBudget(max_model_calls=2, max_tokens_per_call=128, max_output_tokens=300,
                                      max_tokens_first_call=512))
    prov = Scripted(("ok", 50, "stop"))
    _, cap = generate_within_budget(Gateway(prov, S), ledger, "small", "q", kind="first_call")
    assert cap == 300 and prov.calls[0]["max_tokens"] == 300


def test_21_confidence_rejection_after_a_completed_answer_still_escalates(ask):
    r, prov = ask(COUNTING, ("There are 29 such integers.", 60, "stop"), ("There are 28 such integers.", 20, "stop"))
    t = r.json()
    assert caps(prov) == [(SMALL, 512), (MEDIUM, 128)]  # a completed rejection keeps the route cap
    assert t["status"] == "complete" and t["answer"] == "There are 28 such integers." and t["escalations"] == 1
    assert model_steps(t)[0]["assessment"]["decision"] == "escalate"


# ==== 22-25: configuration, compatibility and policy interactions =====================================

def test_22_unknown_token_policy_is_refused_before_any_call(ask, monkeypatch):
    r, prov = ask(FACT, env={"NR_TOKEN_POLICY": "always_huge"})
    assert r.status_code == 500 and "NR_TOKEN_POLICY must be one of route_cap, adaptive_first_call" in r.json()["detail"]
    assert prov.calls == []
    monkeypatch.setenv("NR_TOKEN_POLICY", "always_huge")
    with pytest.raises(ValueError):
        read_policy("NR_TOKEN_POLICY", TokenPolicy, "route_cap")
    with pytest.raises(ValueError):
        bm.token_policy_setting()
    assert bm.main(["--ids", "dev-capitals-1"]) == 2


def test_22b_unpriced_custom_model_gets_the_same_allocation_and_unknown_cost(ask):
    custom = Settings(groq_api_key="offline-fixture",
                      tiers={"small": TierSpec("custom/unpriced-model"), "medium": spec_for(MEDIUM),
                             "large": spec_for(LARGE)})
    r, prov = ask(SHOPPING, ("The change is $28.90.", 100, "stop"), settings=custom)
    t = r.json()
    assert caps(prov) == [("custom/unpriced-model", 512)]
    assert t["total_cost_usd"] is None and t["unpriced_models"] == ["custom/unpriced-model"]


def test_22c_one_model_on_every_tier_ends_no_stronger_model_first(ask):
    same = Settings(groq_api_key="offline-fixture", tiers={t: spec_for(SMALL) for t in ("small", "medium", "large")})
    r, prov = ask(SHOPPING, ("6 x 1.25 =", None, "length"), settings=same)
    t = r.json()
    assert caps(prov) == [(SMALL, 512)] and t["stop_code"] == "no_stronger_model"


def test_23_legacy_traces_and_estimates_still_load_and_route():
    legacy = {"query": "q", "plan": {"steps": [{"kind": "model", "tier": "small"}],
                                     "budget": {"max_model_calls": 2, "max_tokens_per_call": 128,
                                                "max_output_tokens": 256}},
              "estimate": {"difficulty": 0.15, "level": "easy"},
              "steps": [{"step": {"kind": "model", "tier": "small"}, "output": "a", "max_tokens": 128}]}
    t = Trace.model_validate(legacy)
    assert t.plan.token_policy is None and t.plan.first_call is None and t.estimate.signals is None
    assert t.plan.budget.max_tokens_first_call is None
    p = route(Estimate(difficulty=0.15, level="easy"), "auto", RETRY, ADAPTIVE)  # hand-made: no signals
    assert p.first_call.workload == "not_applied" and "no typed signals" in p.first_call.explanation
    assert p.budget == route(Estimate(difficulty=0.15, level="easy"), "auto", RETRY).budget
    # the default policy serializes exactly as before: no new keys
    dumped = route(estimate(SHOPPING), "auto", RETRY).model_dump()
    assert "token_policy" not in dumped and "first_call" not in dumped
    assert "max_tokens_first_call" not in dumped["budget"]


def test_24_price_based_drafter_keeps_the_first_call_allocation(ask):
    p = plan_for(PERCENT)
    model = next(s for s in p.steps if s.kind == "model")
    assert model.tier == "large" and model.args["nominal_tier"] == "medium"
    assert (p.budget.max_tokens_first_call, p.budget.max_output_tokens) == (512, 768)
    r, prov = ask(PERCENT, ("80 x 0.85 = 68; 68 x 1.08 =", None, "length"))
    t = r.json()
    assert caps(prov) == [(LARGE, 512)] and t["stop_code"] == "no_stronger_model"  # large has no stronger tier


def test_25_same_model_retry_kept_only_where_it_is_larger():
    direct, multi, complex_ = plan_for(FACT), plan_for(SHOPPING), plan_for(PUZZLE)
    assert direct.budget.max_tokens_per_truncation_retry == 512
    assert multi.budget.max_tokens_per_truncation_retry is None and "is dropped: not larger" in multi.first_call.explanation
    assert complex_.budget.max_tokens_per_truncation_retry is None
    assert (complex_.first_call.workload, complex_.budget.max_tokens_first_call) == ("complex", 1024)


def test_25b_complex_hard_route_moves_its_unusable_allowance_to_the_first_call(ask):
    r, prov = ask(PUZZLE, ("Ben finishes last; Eli is fastest.", 700, "stop"))
    t = r.json()
    assert t["status"] == "complete" and caps(prov) == [(LARGE, 1024)]
    fc = t["plan"]["first_call"]
    assert (fc["max_output_tokens"], fc["route_max_output_tokens"]) == (1024, 1024)
    assert "no stronger model or second answer call can follow" in fc["explanation"]


# ==== the cap actually sent over HTTP ==================================================================

def groq_mock(*replies):
    """The real GroqProvider; its HTTP client answers in-process. Records every request body."""
    bodies, queue = [], list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        text, completion, finish = queue.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}],
                                         "usage": {"prompt_tokens": 120, "completion_tokens": completion}})

    p = GroqProvider(S)
    p.client = httpx.Client(base_url="https://groq.invalid/openai/v1", transport=httpx.MockTransport(handler))
    return p, bodies


@pytest.mark.parametrize("policy,first", [(ADAPTIVE, 512), ("route_cap", 128)])
def test_http_body_carries_the_allocated_first_call_cap(monkeypatch, policy, first):
    for k, v in {**COMBINED, "NR_TOKEN_POLICY": policy}.items():
        monkeypatch.setenv(k, v)
    prov, bodies = groq_mock(("The change is $28.90.", 210, "stop"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: Gateway(prov, S))
    try:
        t = TestClient(app).post("/ask", json={"query": SHOPPING}).json()
    finally:
        app.dependency_overrides.clear()
    assert [(b["model"], b["max_tokens"]) for b in bodies] == [(SMALL, first)]
    assert model_steps(t)[0]["max_tokens"] == first


def test_http_body_after_a_cut_off_direct_answer_carries_the_retry_cap(monkeypatch):
    for k, v in CANDIDATE.items():
        monkeypatch.setenv(k, v)
    prov, bodies = groq_mock(("The river through", 128, "length"), ("The Nile.", 6, "stop"))
    t = execute(Gateway(prov, S), FACT, plan_for(FACT), estimate=estimate(FACT))
    assert [b["max_tokens"] for b in bodies] == [128, 512] and t.status == "complete"


# ==== budget boundaries over many routes ===============================================================

QUERIES = (FACT, ARITH, SHOPPING, PERCENT, PERCENT_DIRECT, GROWTH, DECAY, CONSTRAINTS, ORDERING, COUNTING, HANDBOOK,
           RISKY, BIOGRAPHY, EXPLAIN, PUZZLE)


@pytest.mark.parametrize("retry", ["escalate", RETRY])
@pytest.mark.parametrize("length", ["brief", "auto", "detailed"])
@pytest.mark.parametrize("query", QUERIES)
def test_boundaries_hold_for_every_route(query, length, retry):
    est = estimate(query)
    base = route(est, length, retry).budget
    p = route(est, length, retry, ADAPTIVE)
    b, fc = p.budget, p.first_call
    first = b.max_tokens_first_call or b.max_tokens_per_call
    assert b.max_model_calls == base.max_model_calls                  # the call ceiling never moves
    assert b.max_tokens_per_call == base.max_tokens_per_call          # regenerations keep the route cap
    assert b.max_tokens_per_verify_call == base.max_tokens_per_verify_call
    assert first <= b.max_output_tokens and first <= max(COMPLEX_FIRST_CAP, base.max_tokens_per_call)
    assert fc.first_call_cap == first and fc.max_output_tokens == b.max_output_tokens
    if b.max_tokens_per_truncation_retry is not None:
        assert b.max_tokens_per_truncation_retry > first             # a retry always has more room
    if any(s.kind == "verify" for s in p.steps) or length != "auto":
        assert b == base and fc.workload == "not_applied"            # verification and explicit lengths untouched
    elif fc.workload == "complex":
        assert b.max_output_tokens == base.max_output_tokens == first  # reallocated, not increased
    elif first > base.max_tokens_per_call:
        assert b.max_output_tokens == max(base.max_output_tokens, first + base.max_tokens_per_call)
        assert first == MULTI_STEP_FIRST_CAP
    else:
        assert b == base
    if retry == RETRY and length == "auto":
        assert b.max_output_tokens == base.max_output_tokens          # combined config: no total increase


def test_policy_constants_are_the_documented_values():
    assert (MULTI_STEP_FIRST_CAP, COMPLEX_FIRST_CAP, router.DEFAULT_TOKEN_POLICY) == (512, 1024, "route_cap")
    assert BUDGETS["easy"].max_tokens_per_call == 128 and BUDGETS["medium"].max_tokens_per_call == 256


def test_default_policy_records_nothing_and_is_unchanged(ask):
    r, prov = ask(SHOPPING, ("The change is $28.90.", 100, "stop"), env=COMBINED)
    t = r.json()
    assert caps(prov) == [(SMALL, 128)] and "first_call" not in t["plan"] and "token_policy" not in t["plan"]


def test_hand_made_plan_with_a_verify_step_cannot_inherit_a_first_call_override_through_the_router():
    p = route(estimate(RISKY), "auto", RETRY, ADAPTIVE)
    assert p.budget.max_tokens_first_call is None and any(s.kind == "verify" for s in p.steps)


# ==== the benchmark runner and the offline explorer use the same policy ==============================

def test_benchmark_adaptive_arm_uses_the_allocation_and_the_baseline_is_fixed():
    gw = Gateway(Scripted(("The change is $28.90.", 200, "stop"), ("The change is $28.90.", 150, "stop")), S)
    a = bm.run_arm("adaptive", gw, SHOPPING, retriever=demo.get_retriever(), tools=demo.TOOLS,
                   truncation_retry=RETRY, medium_drafter=PRICE, token_policy=ADAPTIVE)
    b = bm.run_arm("always_large", gw, SHOPPING, retriever=demo.get_retriever(), tools=demo.TOOLS,
                   truncation_retry=RETRY, medium_drafter=PRICE, token_policy=ADAPTIVE)
    assert a.caps == [512] and a.first_call_workload == "multi_step" and "512" in a.first_call_explanation
    assert b.caps == [512] and b.tiers == ["large"] and b.first_call_workload is None and b.model_calls == 1


def test_benchmark_metadata_records_the_token_policy():
    gen = bm.build_meta("offline", "dev", [], {"adaptive": Gateway(Scripted(), S)}, RETRY, PRICE, ADAPTIVE)["generation"]
    assert gen["adaptive_token_policy"] == {"policy": ADAPTIVE, "setting": "NR_TOKEN_POLICY",
                                            "multi_step_first_cap": 512, "complex_first_cap": 1024}


def test_offline_explorer_runs_the_same_plan_path(monkeypatch):
    for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY"):
        monkeypatch.delenv(k, raising=False)
    assert demo.run_demo(SHOPPING).plan.first_call is None          # defaults: unchanged explorer
    t = demo.run_demo(SHOPPING, Policies(RETRY, PRICE, ADAPTIVE))
    assert t.plan.first_call.workload == "multi_step" and t.plan.budget.max_tokens_first_call == 512
    monkeypatch.setenv("NR_TOKEN_POLICY", ADAPTIVE)
    assert demo.run_demo(SHOPPING).plan.first_call.first_call_cap == 512  # same env setting as POST /ask
    assert isinstance(t.plan, Plan) and t.plan.steps[-1] == PlanStep(kind="model", tier="small")
