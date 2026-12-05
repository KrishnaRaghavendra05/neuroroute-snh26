"""EXPERIMENTAL truncation-retry policy, through POST /ask.

Replies, token counts and finish reasons are SCRIPTED FIXTURE data; the estimator, router,
budget ledger, executor, confidence check and calculator are real. No request leaves the
process. NR_TRUNCATION_RETRY selects the policy (unset = the original "escalate")."""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import BUDGETS, route

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
SUM = "What is 500 + 456?"                     # easy: calculator + small, 128 per call
CAPITAL = "What is the capital of Japan?"      # easy: small only
CANDIDATE = "same_model_larger_cap"


class Scripted:
    """FIXTURE: (text, output_tokens | None = the cap sent, finish_reason) per call, in order."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "system": messages[0].content,
                           "prompt": messages[-1].content})
        if not self.script:
            raise AssertionError(f"unexpected extra call to {model}")
        text, out, finish = self.script.pop(0)
        return ProviderReply(text, 100, max_tokens if out is None else out, finish_reason=finish)


@pytest.fixture
def ask(monkeypatch):
    client = TestClient(app)

    def _ask(query, *script, policy=None):
        if policy is None:
            monkeypatch.delenv("NR_TRUNCATION_RETRY", raising=False)
        else:
            monkeypatch.setenv("NR_TRUNCATION_RETRY", policy)
        prov = Scripted(*script)
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
        r = client.post("/ask", json={"query": query})
        return r, prov

    yield _ask
    app.dependency_overrides.clear()


def models_caps(prov):
    return [(c["model"], c["max_tokens"]) for c in prov.calls]


def model_steps(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model"]


# ---- budget is allocated up front --------------------------------------------------------

def test_candidate_reserves_the_retry_up_front_and_keeps_the_call_ceiling():
    easy, medium, hard = (estimate(q) for q in (CAPITAL, "A train covers 120 km in 1.5 hours and then 80 km in "
                                                "1 hour. What is its average speed for the whole trip?",
                                                "Explain step by step and compare the trade-offs of three "
                                                "approaches, then justify which is best under two constraints."))
    assert (easy.level, medium.level, hard.level) == ("easy", "medium", "hard")
    cur, cand = route(easy).budget, route(easy, "auto", CANDIDATE).budget
    assert cur == BUDGETS["easy"] and cur.max_tokens_per_truncation_retry is None
    assert (cand.max_model_calls, cand.max_tokens_per_call, cand.max_tokens_per_truncation_retry,
            cand.max_output_tokens) == (2, 128, 512, 640)
    cand = route(medium, "auto", CANDIDATE).budget
    assert (cand.max_model_calls, cand.max_tokens_per_call, cand.max_tokens_per_truncation_retry,
            cand.max_output_tokens) == (2, 256, 512, 768)
    # routes already at 512 (hard, high risk, long-form Auto), and Brief / Detailed, are untouched
    assert route(hard, "auto", CANDIDATE).budget == route(hard).budget
    risky = estimate("Is it safe to take ibuprofen with warfarin?")
    assert route(risky, "auto", CANDIDATE).budget == route(risky).budget
    for length in ("brief", "detailed"):
        assert route(easy, length, CANDIDATE).budget == route(easy, length).budget
    assert route(easy, "auto", CANDIDATE).truncation_retry == CANDIDATE and route(easy).truncation_retry == "escalate"


# ---- 1. a truncated first attempt recovers on the same model --------------------------------

def test_truncated_first_attempt_recovers_on_the_same_model_with_a_larger_cap(ask):
    r, prov = ask(CAPITAL, ("The capital of Japan is", None, "length"),
                  ("The capital of Japan is Tokyo.", 9, "stop"), policy=CANDIDATE)
    t = r.json()
    assert r.status_code == 200 and t["status"] == "complete" and t["answer"] == "The capital of Japan is Tokyo."
    assert models_caps(prov) == [(SMALL, 128), (SMALL, 512)]  # same model, larger cap
    first, retry = model_steps(t)
    assert (first["finish_reason"], first["max_tokens"], first["output_tokens"]) == ("length", 128, 128)
    assert first["assessment"]["decision"] == "escalate"
    assert retry["step"]["tier"] == "small" and retry["max_tokens"] == 512 and retry["attempt"] == 1
    assert retry["trigger"] == ("attempt 0 (small, openai/gpt-oss-20b) was cut off at its output cap (provider "
                                "finish_reason=length, 128 of 128 output tokens); experimental "
                                "truncation_retry=same_model_larger_cap: one retry on the same model with up to "
                                "512 output tokens")
    assert "The capital of Japan is" in prov.calls[1]["prompt"]  # cut-off draft shown as material to correct
    b = t["budget"]
    assert b["limits"]["max_output_tokens"] == 640 and b["model_calls_used"] == 2 and b["output_tokens_charged"] == 137
    assert t["plan"]["truncation_retry"] == CANDIDATE and t["escalations"] == 1


def test_blank_truncated_first_attempt_also_gets_the_larger_retry(ask):
    r, prov = ask(CAPITAL, ("", None, "length"), ("Tokyo is the capital of Japan.", 8, "stop"), policy=CANDIDATE)
    t = r.json()
    assert t["status"] == "complete" and models_caps(prov) == [(SMALL, 128), (SMALL, 512)]
    assert "produced no visible text before reaching its output limit" in prov.calls[1]["prompt"]


def test_current_policy_is_unchanged_and_selected_when_unset(ask):
    r, prov = ask(CAPITAL, ("The capital of Japan is", None, "length"), ("Tokyo.", 3, "stop"))
    t = r.json()
    assert models_caps(prov) == [(SMALL, 128), (MEDIUM, 128)]  # original: stronger model, same cap
    assert t["plan"]["truncation_retry"] == "escalate" and t["plan"]["budget"] == BUDGETS["easy"].model_dump()
    assert t["status"] == "complete"


# ---- 2. two truncated attempts terminate within budget ----------------------------------------

def test_two_truncated_attempts_terminate_within_budget(ask):
    r, prov = ask(CAPITAL, ("The capital", None, "length"), ("The capital of", None, "length"), policy=CANDIDATE)
    t = r.json()
    assert models_caps(prov) == [(SMALL, 128), (SMALL, 512)]  # no third call
    assert t["status"] == "budget_exhausted" and t["answer"] == "" and t["stop_code"] == "budget_exhausted"
    b = t["budget"]
    assert b["model_calls_used"] == 2 == b["limits"]["max_model_calls"]
    assert b["output_tokens_charged"] == 640 == b["limits"]["max_output_tokens"]
    assert "escalation to medium blocked: model-call limit reached (2/2 calls used)" in t["stop_reason"]
    assert "cut off at its output-token cap" in t["stop_reason"]


# ---- 3. an incorrect arithmetic conclusion keeps its original escalation ----------------------

@pytest.mark.parametrize("policy", [None, CANDIDATE])
def test_wrong_arithmetic_still_escalates_to_a_stronger_model_with_the_route_cap(ask, policy):
    r, prov = ask(SUM, ("500 + 456 = 957.", 9, "stop"), ("500 + 456 = 956.", 9, "stop"), policy=policy)
    t = r.json()
    assert models_caps(prov) == [(SMALL, 128), (MEDIUM, 128)]
    first, second = model_steps(t)
    assert "arithmetic mismatch" in first["assessment"]["reasons"][0]
    assert second["trigger"].startswith("attempt 0 (small, openai/gpt-oss-20b) rejected: arithmetic mismatch")
    assert "experimental" not in second["trigger"]
    assert t["status"] == "complete" and t["answer"] == "500 + 456 = 956."


def test_only_the_first_cutoff_gets_the_same_model_retry(ask):
    # first answer wrong (escalates to medium), medium cut off: no same-model retry, budget ends it
    r, prov = ask(SUM, ("500 + 456 = 957.", 9, "stop"), ("500 + 456", None, "length"), policy=CANDIDATE)
    t = r.json()
    assert models_caps(prov) == [(SMALL, 128), (MEDIUM, 128)]
    assert t["status"] == "budget_exhausted" and t["answer"] == ""


def test_verification_still_applies_to_the_retry():
    from neuroroute.executor import execute
    est = estimate(CAPITAL)
    plan = route(est, "auto", CANDIDATE)
    plan.steps.append(plan.steps[-1].model_copy(update={"kind": "verify", "tier": None}))  # force a verify step
    plan.budget = plan.budget.model_copy(update={"max_model_calls": 4, "max_output_tokens": 1000})
    prov = Scripted(("The capital of", None, "length"), ("Tokyo.", 3, "stop"),
                    (json.dumps({"verdict": "supported", "reason": "fixture"}), 10, "stop"))
    t = execute(Gateway(prov, S), CAPITAL, plan, estimate=est)
    kinds = [(s["step"]["kind"], s["status"], s.get("attempt")) for s in t.model_dump()["steps"]]
    assert kinds == [("model", "ok", 0), ("verify", "skipped", 0), ("model", "ok", 1), ("verify", "ok", 1)]
    assert t.status == "complete" and t.assessment.verifier_verdict == "supported"


# ---- benchmark runner: the setting reaches the adaptive arm only ----------------------------

def _benchmark():
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    if "benchmark" in sys.modules:
        return sys.modules["benchmark"]
    spec = importlib.util.spec_from_file_location("benchmark", root / "scripts" / "benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("policy, adaptive_calls", [
    (CANDIDATE, [(SMALL, 128), (SMALL, 512)]),
    ("escalate", [(SMALL, 128), (MEDIUM, 128)]),
])
def test_benchmark_passes_the_policy_to_the_adaptive_arm_only(policy, adaptive_calls):
    bm = _benchmark()
    row = {"id": "dev-x", "split": "dev", "difficulty": "easy", "task": "direct", "question": CAPITAL,
           "answer": "Tokyo", "answer_type": "text", "check": "manual"}
    adaptive = Scripted(("The capital of Japan is", None, "length"), ("Tokyo is the capital.", 6, "stop"))
    baseline = Scripted(("Tokyo is the capital of Japan.", 7, "stop"))
    gws = {"adaptive": Gateway(adaptive, S), "always_large": Gateway(baseline, S)}
    recs = bm.run_benchmark([row], gws, retriever=None, truncation_retry=policy)
    assert models_caps(adaptive) == adaptive_calls
    assert models_caps(baseline) == [(LARGE, 512)]  # one call, 512 tokens, whatever the policy
    a, b = recs
    assert a["caps"] == [c for _, c in adaptive_calls] and b["caps"] == [512] and b["model_calls"] == 1


def test_benchmark_reads_the_setting_and_records_it(monkeypatch, tmp_path):
    import json as _json
    bm = _benchmark()
    monkeypatch.setenv("NR_TRUNCATION_RETRY", CANDIDATE)
    assert bm.main(["--ids", "dev-capitals-1", "--runs-dir", str(tmp_path)]) == 0  # offline fixture
    (run,) = tmp_path.iterdir()
    meta = _json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert meta["generation"]["adaptive_truncation_retry"] == {"policy": CANDIDATE, "retry_cap": 512,
                                                              "setting": "NR_TRUNCATION_RETRY"}
    assert meta["generation"]["baseline"] == {"tier": "large", "max_model_calls": 1, "max_tokens": 512}
    monkeypatch.delenv("NR_TRUNCATION_RETRY")
    assert bm.truncation_retry_setting() == "escalate"
    monkeypatch.setenv("NR_TRUNCATION_RETRY", "bigger")
    assert bm.main(["--ids", "dev-capitals-1", "--runs-dir", str(tmp_path)]) == 2 and len(list(tmp_path.iterdir())) == 1


def test_invalid_setting_is_rejected_without_a_model_call(ask):
    r, prov = ask(CAPITAL, policy="bigger")
    assert r.status_code == 500 and "NR_TRUNCATION_RETRY must be one of" in r.json()["detail"]
    assert prov.calls == []
