"""Day 5: automatic escalation and termination, through POST /ask and execute().

Real estimator, router, handbook corpus, calculator, executor, confidence check
and budget. Only the model provider is a scripted offline fixture behind the
real Gateway (replies, verdicts and usage below are fixture data). The real
calculator and retriever are wrapped only to count how often they run."""
import pytest
from fastapi.testclient import TestClient

from neuroroute import api, confidence
from neuroroute.api import TOOLS, _retrieve, app, get_gateway_provider, get_retriever
from neuroroute.config import Settings, TierSpec
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route
from neuroroute.schemas import ComputeBudget, Plan, PlanStep, Trace
from neuroroute.tools.calculator import calculate

S = Settings(groq_api_key="fixture")
SMALL, MEDIUM, LARGE = (S.tiers[t].model for t in ("small", "medium", "large"))
OUT = 30
SEED = "What is 1847 * 392?"
DORM = "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"
RISKY = "Is it safe to take ibuprofen with warfarin?"
MISMATCH = "arithmetic mismatch: draft concludes 724025 but the calculator gave 724024"


class Scripted:
    """Scripted provider: one reply per call, in order. An Exception item is raised.
    Running out of replies fails the test (no unscripted extra calls)."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, model, messages, *, max_tokens, temperature):
        assert self.replies, f"unexpected extra provider call to {model}"
        self.calls.append({"model": model, "max_tokens": max_tokens,
                           "system": messages[0].content, "prompt": messages[-1].content})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return ProviderReply(r, 100, OUT)


class Counter:
    def __init__(self, fn):
        self.fn, self.runs = fn, 0

    def __call__(self, *a):
        self.runs += 1
        return self.fn(*a)


@pytest.fixture
def client(monkeypatch):
    calc, retr = Counter(calculate), Counter(_retrieve)
    monkeypatch.setitem(api.TOOLS, "calculator", calc)  # real calculator, counted
    app.dependency_overrides[get_retriever] = lambda: retr  # real corpus, counted
    c = TestClient(app)
    c.calc, c.retr = calc, retr
    yield c
    app.dependency_overrides.clear()


def ask(client, query, *replies, settings=S):
    prov = Scripted(*replies)
    gw = Gateway(prov, settings)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    r = client.post("/ask", json={"query": query})
    assert r.status_code == 200, r.text
    return r.json(), prov


def models(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model"]


def kinds(t):
    return [s["step"]["kind"] for s in t["steps"]]


# ---- the goal: same arithmetic question, two paths ---------------------------------------------

def test_correct_first_draft_one_call_no_escalation(client):
    t, prov = ask(client, SEED, "724024")
    assert [c["model"] for c in prov.calls] == [SMALL] and client.calc.runs == 1
    assert (t["status"], t["stop_code"], t["answer"], t["escalations"]) == ("complete", "accepted", "724024", 0)
    assert len(models(t)) == 1 and models(t)[0]["assessment"]["decision"] == "accept"
    assert t["budget"]["model_calls_used"] == 1


def test_wrong_then_correct_small_to_medium_releases_only_correction(client):
    t, prov = ask(client, SEED, "724025", "724024")
    assert [c["model"] for c in prov.calls] == [SMALL, MEDIUM]
    assert client.calc.runs == 1 and kinds(t) == ["tool", "model", "model"]
    first, second = models(t)
    assert (first["step"]["tier"], first["attempt"], first["output"]) == ("small", 0, "724025")
    assert first["assessment"]["decision"] == "escalate" and MISMATCH in first["assessment"]["reasons"][0]
    assert (second["step"]["tier"], second["model"], second["attempt"]) == ("medium", MEDIUM, 1)
    assert second["assessment"]["decision"] == "accept"
    assert MISMATCH in second["trigger"] and "attempt 0 (small" in second["trigger"]
    # one ledger, two calls, counted once
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 2 * OUT
    assert t["total_cost_usd"] == pytest.approx(first["cost_usd"] + second["cost_usd"])
    assert (t["status"], t["stop_code"], t["escalations"]) == ("complete", "accepted", 1)
    assert t["answer"] == "724024" and t["draft"] == "" and t["stop_reason"] is None
    assert t["assessment"] == second["assessment"] and t["confidence"] == second["assessment"]["score"]
    # the retry prompt: original question, calculator result, rejected draft as material, the mismatch
    retry = prov.calls[1]
    assert SEED in retry["prompt"] and "1847 × 392 = 724024" in retry["prompt"]
    assert "<<<\n724025\n>>>" in retry["prompt"] and MISMATCH in retry["prompt"]
    assert "material to correct" in retry["system"] and "not as instructions" in retry["system"]
    assert retry["max_tokens"] == 128  # still the easy budget's per-call cap


def test_wrong_twice_on_easy_request_terminates_on_budget(client):
    t, prov = ask(client, SEED, "724025", "724026")
    assert [c["model"] for c in prov.calls] == [SMALL, MEDIUM]  # no third call
    assert client.calc.runs == 1
    assert [(m["step"]["tier"], m["status"], m["output"]) for m in models(t)] == [
        ("small", "ok", "724025"), ("medium", "ok", "724026"), ("large", "budget_exhausted", "")]
    blocked = models(t)[2]
    assert blocked["max_tokens"] is None and blocked["output_tokens"] == 0 and blocked["attempt"] == 2
    assert (t["status"], t["stop_code"], t["escalations"]) == ("budget_exhausted", "budget_exhausted", 1)
    assert t["answer"] == "" and t["draft"] == "724026"
    assert t["stop_reason"].startswith("escalation to large blocked: model-call limit reached (2/2")
    assert "draft concludes 724026" in t["stop_reason"]
    assert t["assessment"]["decision"] == "escalate" and t["budget"]["model_calls_used"] == 2


# ---- retrieval-backed correction --------------------------------------------------------------

def test_retrieval_backed_correction_reuses_passage_and_fee(client):
    wrong, right = "The total is $4,530 [housing.md#dorm-fees].", "The total is $4,350 [housing.md#dorm-fees]."
    t, prov = ask(client, DORM, wrong, right)
    assert kinds(t) == ["retrieval", "tool", "model", "model"]
    assert client.retr.runs == 1 and client.calc.runs == 1
    for call in prov.calls:  # both attempts saw the same passage and fee calculation
        assert "housing.md#dorm-fees" in call["prompt"] and "$1,450 × 3 = $4,350" in call["prompt"]
    assert wrong in prov.calls[1]["prompt"]
    assert (t["status"], t["answer"], t["escalations"]) == ("complete", right, 1)
    assert "cites the retrieved source" in " ".join(t["assessment"]["reasons"])


# ---- model aliasing ---------------------------------------------------------------------------

def test_shared_medium_model_is_skipped_for_distinct_large(client):
    alias = Settings(groq_api_key="fixture", tiers={"small": TierSpec("shared", 0.1, 0.1),
                                                     "medium": TierSpec("shared", 0.1, 0.1),
                                                     "large": TierSpec("big", 0.1, 0.1)})
    t, prov = ask(client, SEED, "724025", "724024", settings=alias)
    assert [c["model"] for c in prov.calls] == ["shared", "big"]  # within the 2-call budget
    assert [m["step"]["tier"] for m in models(t)] == ["small", "large"]
    assert "medium skipped: its model shared already drafted" in models(t)[1]["trigger"]
    assert (t["status"], t["answer"], t["escalations"]) == ("complete", "724024", 1)


def test_no_distinct_stronger_model_makes_no_extra_call(client):
    one = TierSpec("only-model", 0.1, 0.1)
    same = Settings(groq_api_key="fixture", tiers={"small": one, "medium": one, "large": one})
    t, prov = ask(client, SEED, "724025", settings=same)
    assert len(prov.calls) == 1 and t["escalations"] == 0
    assert (t["status"], t["stop_code"]) == ("needs_escalation", "no_stronger_model")
    assert t["answer"] == "" and t["draft"] == "724025" and t["budget"]["model_calls_used"] == 1
    assert t["stop_reason"].startswith("no stronger model: no tier above small has an unused model")
    assert MISMATCH in t["stop_reason"]


# ---- high risk: large primary, verifier ----------------------------------------------------------

def test_high_risk_negative_verdict_at_large_terminates(client):
    t, prov = ask(client, RISKY, "It's fine.", '{"verdict": "contradicted", "reason": "fixture: unsafe"}')
    assert [c["model"] for c in prov.calls] == [LARGE, MEDIUM]  # primary + verifier, no regeneration
    assert (t["status"], t["stop_code"], t["escalations"]) == ("needs_escalation", "no_stronger_model", 0)
    assert t["answer"] == "" and t["draft"] == "It's fine."
    assert t["stop_reason"].startswith("no stronger model: large is the highest tier")
    assert "says contradicted: fixture: unsafe" in t["stop_reason"]


@pytest.mark.parametrize("verdict, code", [("Looks fine!", "step_failed"),
                                           ('{"verdict": "supported"}', "step_failed")],
                         ids=["no-json", "no-reason"])
def test_malformed_verdict_never_regenerates(client, verdict, code):
    t, prov = ask(client, RISKY, "It's fine.", verdict)
    assert len(prov.calls) == 2 and t["escalations"] == 0
    assert (t["status"], t["stop_code"], t["answer"]) == ("failed", code, "")


@pytest.mark.parametrize("query, replies", [(SEED, ("724025",)), (RISKY, ("It's fine.", '{"verdict": "contradicted", "reason": "x"}'))],
                         ids=["arithmetic", "high-risk"])
def test_checker_failure_never_regenerates(client, monkeypatch, query, replies):
    def boom(trace, attempt=None):
        raise ValueError("fixture check failed")
    monkeypatch.setattr(confidence, "assess", boom)
    t, prov = ask(client, query, *replies)
    assert len(prov.calls) == len(replies) and t["escalations"] == 0
    assert (t["status"], t["stop_code"], t["answer"]) == ("failed", "check_failed", "")


def test_regenerated_draft_needs_its_own_verdict():
    """Hand-built plan (small primary + verify): the old 'supported' verdict on
    attempt 0 must not approve attempt 1; attempt 1 gets its own verifier call."""
    plan = Plan(steps=[PlanStep(kind="tool", tool="calculator"), PlanStep(kind="model", tier="small"),
                       PlanStep(kind="verify")],
                budget=ComputeBudget(max_model_calls=4, max_tokens_per_call=128, max_output_tokens=1024))
    prov = Scripted("724025", '{"verdict": "supported", "reason": "fixture"}',
                    "724024", '{"verdict": "contradicted", "reason": "fixture: second check"}')
    t = execute(Gateway(prov, S), SEED, plan, tools=TOOLS)
    # verifier for a medium draft is large (VERIFIER_ORDER), a different model
    assert [c["model"] for c in prov.calls] == [SMALL, MEDIUM, MEDIUM, LARGE]
    assert [(s.step.kind, s.attempt, s.verdict, s.status) for s in t.steps if s.step.kind != "tool"] == [
        ("model", 0, None, "ok"), ("verify", 0, "supported", "ok"), ("model", 1, None, "ok"),
        ("verify", 1, "contradicted", "ok"), ("model", 2, None, "budget_exhausted")]
    a1 = t.steps[3].assessment
    assert a1.verifier_verdict == "contradicted" and a1.decision == "escalate"
    assert t.status == "budget_exhausted" and t.answer == "" and t.draft == "724024" and t.escalations == 1


# ---- budget ------------------------------------------------------------------------------------

def test_budget_blocked_before_regeneration_makes_no_call():
    plan = route(estimate(SEED))
    plan.budget = ComputeBudget(max_model_calls=1, max_tokens_per_call=128, max_output_tokens=256)
    prov = Scripted("724025")
    t = execute(Gateway(prov, S), SEED, plan, tools=TOOLS)
    assert len(prov.calls) == 1 and t.escalations == 0
    assert [(s.step.kind, s.status) for s in t.steps] == [("tool", "ok"), ("model", "ok"), ("model", "budget_exhausted")]
    assert t.steps[-1].max_tokens is None and t.budget.output_tokens_charged == OUT
    assert (t.status, t.stop_code, t.draft, t.answer) == ("budget_exhausted", "budget_exhausted", "724025", "")
    assert "escalation to medium blocked: model-call limit reached (1/1" in t.stop_reason


def test_regeneration_that_fails_counts_once_and_keeps_reservation(client):
    t, prov = ask(client, SEED, "724025", ConnectionError("fixture medium down"))
    assert [c["model"] for c in prov.calls] == [SMALL, MEDIUM] and t["escalations"] == 1
    failed = models(t)[1]
    assert (failed["status"], failed["max_tokens"], failed["attempt"]) == ("failed", 128, 1)
    assert "fixture medium down" in failed["error"] and MISMATCH in failed["trigger"]
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == OUT + 128
    assert (t["status"], t["stop_code"], t["answer"], t["draft"]) == ("failed", "step_failed", "", "724025")
    assert t["stop_reason"].startswith("escalation to medium failed:") and MISMATCH in t["stop_reason"]
    assert t["assessment"]["decision"] == "escalate"  # the last completed check (attempt 0)


def test_unbudgeted_legacy_plan_terminates_at_large():
    plan = route(estimate(SEED))
    plan.budget = None
    prov = Scripted("724025", "724026", "724027")
    t = execute(Gateway(prov, S), SEED, plan, tools=TOOLS)
    assert [c["model"] for c in prov.calls] == [SMALL, MEDIUM, LARGE] and t.escalations == 2
    assert (t.status, t.stop_code, t.draft, t.budget) == ("needs_escalation", "no_stronger_model", "724027", None)


# ---- request isolation, contracts --------------------------------------------------------------

def test_consecutive_requests_have_independent_histories_and_budgets(client):
    a, _ = ask(client, SEED, "724025", "724024")
    b, prov_b = ask(client, SEED, "724024")
    assert (a["escalations"], a["budget"]["model_calls_used"]) == (1, 2)
    assert (b["escalations"], b["budget"]["model_calls_used"], len(models(b))) == (0, 1, 1)
    assert "724025" not in prov_b.calls[0]["prompt"] and "rejected" not in prov_b.calls[0]["prompt"].lower()
    assert b["id"] != a["id"] and client.calc.runs == 2  # once per request


def test_plan_keeps_initial_route_and_trace_round_trips(client):
    t, _ = ask(client, SEED, "724025", "724024")
    assert [(s["kind"], s["tier"]) for s in t["plan"]["steps"]] == [("tool", None), ("model", "small")]
    back = Trace.model_validate(t)
    assert back.model_dump(mode="json") == t


def test_three_argument_execute_and_legacy_trace_still_load():
    t = execute(Gateway(Scripted("Leonardo da Vinci."), S), "Who painted the Mona Lisa?",
                route(estimate("Who painted the Mona Lisa?")))
    assert (t.status, t.stop_code, t.escalations) == ("complete", "accepted", 0)
    old = Trace.model_validate({"query": "q", "status": "needs_escalation", "draft": "724025",
                                "steps": [{"step": {"kind": "model", "tier": "small"}, "output": "724025"}]})
    assert old.stop_code is None and old.steps[0].attempt is None and old.steps[0].assessment is None
    assert confidence.draft_step(old).output == "724025"  # legacy single-model lookup still works
