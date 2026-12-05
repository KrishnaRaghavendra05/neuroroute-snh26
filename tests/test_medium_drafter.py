"""EXPERIMENTAL price-based medium drafter (NR_MEDIUM_DRAFTER=price_dominant), through POST /ask
and the benchmark runner (scripts/benchmark.py run_benchmark / main).

Replies, token counts and finish reasons are SCRIPTED FIXTURE data; the estimator, router, drafter,
budget ledger, executor, confidence check and calculator are real. No request leaves the process.
Synthetic questions only."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, TierSpec, spec_for
from neuroroute.drafter import apply_medium_drafter, eligible
from neuroroute.estimator import estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
bm = importlib.util.module_from_spec(_spec)
sys.modules["benchmark"] = bm
_spec.loader.exec_module(bm)

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
DEFAULT = {"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)}
S = Settings(groq_api_key="offline-fixture", tiers=DEFAULT)
PRICE, RETRY = "price_dominant", "same_model_larger_cap"

TRAIN = "A train covers 120 km in 1.5 hours and then 80 km in 1 hour. What is its average speed for the whole trip?"
COUNT = "How many integers from 1 to 120 inclusive are divisible by 4 or by 6 but not by 9?"  # calculator: 34
CAPITAL = "What is the capital city of Peru?"                                                  # easy
RISKY = "Should I stop taking my blood pressure medication if I feel fine?"                    # large + verify
GOOD = ("Total distance 200 km over 2.5 hours, so the average speed is 80 km/h.", 30, "stop")
CUT = ("Total distance is 120 + 80 = 200 km and total time is 1.5 + 1 =", None, "length")
WRONG_COUNT = ("There are 35 such integers.", 10, "stop")


class Scripted:
    """FIXTURE: (text, output_tokens | None = the cap sent, finish_reason) per call, in order."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, max_tokens))
        if not self.script:
            raise AssertionError(f"unexpected extra call to {model}")
        text, out, finish = self.script.pop(0)
        return ProviderReply(text, 150, max_tokens if out is None else out, finish_reason=finish)


def env(monkeypatch, drafter=None, retry=RETRY):
    for name, value in (("NR_MEDIUM_DRAFTER", drafter), ("NR_TRUNCATION_RETRY", retry)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.fixture
def ask(monkeypatch):
    client = TestClient(app)

    def _ask(query, *script, drafter=None, retry=RETRY, tiers=DEFAULT):
        env(monkeypatch, drafter, retry)
        prov = Scripted(*script)
        gw = Gateway(prov, Settings(groq_api_key="offline-fixture", tiers=tiers))
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
        r = client.post("/ask", json={"query": query})
        assert r.status_code == 200, r.text
        return r.json(), prov

    yield _ask
    app.dependency_overrides.clear()


def model_step(t):
    return next(s for s in t["plan"]["steps"] if s["kind"] == "model")


def cost_complete(t):
    return t["total_cost_usd"] is not None and not t["unpriced_models"] and not t["usage_unavailable_models"]


# ---- the shared rule -----------------------------------------------------------------------------

def test_rule_is_eligible_only_for_auto_single_medium_model_without_verify():
    assert estimate(TRAIN).level == "medium" and estimate(COUNT).level == "medium"
    assert eligible(route(estimate(TRAIN))) and eligible(route(estimate(COUNT), "auto", RETRY))
    assert not eligible(route(estimate(CAPITAL)))                     # easy: small
    assert not eligible(route(estimate(RISKY)))                       # large + verify
    assert not eligible(route(estimate(TRAIN), "brief"))              # only Auto
    assert not eligible(route(estimate(TRAIN), "detailed"))
    spec = S.tiers.__getitem__
    plan = route(estimate(TRAIN), "auto", RETRY)
    out = apply_medium_drafter(plan, PRICE, spec)
    assert [s.tier for s in plan.steps if s.kind == "model"] == ["medium"]  # caller's plan untouched
    assert out.budget == plan.budget and out.truncation_retry == RETRY and out.answer_length == "auto"
    assert [(s.kind, s.tool) for s in out.steps] == [(s.kind, s.tool) for s in plan.steps]  # tools kept


def test_default_policy_only_records_itself():
    spec = S.tiers.__getitem__
    for q in (TRAIN, COUNT, CAPITAL, RISKY):
        plan = route(estimate(q), "auto", RETRY)
        out = apply_medium_drafter(plan, "medium", spec)
        assert out.steps == plan.steps and out.budget == plan.budget and out.medium_drafter == "medium"


# ---- POST /ask -----------------------------------------------------------------------------------

def test_ask_eligible_route_drafts_on_the_cheaper_stronger_model_first_call_success(ask):
    t, prov = ask(TRAIN, GOOD, drafter=PRICE)
    assert prov.calls == [(LARGE, 256)]
    assert t["status"] == "complete" and t["answer"] == GOOD[0]
    assert t["plan"]["medium_drafter"] == PRICE and t["plan"]["truncation_retry"] == RETRY
    step = model_step(t)
    assert step["tier"] == "large" and step["args"]["nominal_tier"] == "medium"
    assert step["args"]["drafter_reason"] == (
        "drafted on large (openai/gpt-oss-120b): no higher rate than the medium model and worst-case output "
        "$0.000545 for 768 tokens vs medium (qwen/qwen3.8-27b) $0.003072")
    b = t["budget"]["limits"]
    assert (b["max_model_calls"], b["max_tokens_per_call"], b["max_tokens_per_truncation_retry"],
            b["max_output_tokens"]) == (2, 256, 512, 768)  # medium budget unchanged
    drafted = next(s for s in t["steps"] if s["step"]["kind"] == "model")
    assert drafted["model"] == LARGE and drafted["step"]["args"]["nominal_tier"] == "medium"
    assert cost_complete(t) and t["total_cost_usd"] == pytest.approx((150 * 0.33 + 30 * 0.71) / 1e6)


def test_ask_cutoff_then_same_model_retry_on_the_drafting_model(ask):
    t, prov = ask(TRAIN, CUT, GOOD, drafter=PRICE)
    assert prov.calls == [(LARGE, 256), (LARGE, 512)]
    assert t["status"] == "complete" and t["answer"] == GOOD[0] and t["escalations"] == 1
    retry = [s for s in t["steps"] if s["step"]["kind"] == "model"][1]
    assert retry["model"] == LARGE and retry["max_tokens"] == 512 and retry["attempt"] == 1
    assert retry["step"]["args"] == {}  # retry steps are built fresh; the annotation stays on the plan
    assert t["budget"]["model_calls_used"] == 2 and t["budget"]["output_tokens_charged"] == 256 + 30
    assert cost_complete(t)


def test_ask_completed_calculator_mismatch_has_no_stronger_tier_left(ask):
    t, prov = ask(COUNT, WRONG_COUNT, drafter=PRICE)
    assert prov.calls == [(LARGE, 256)]  # no second model: large is the strongest tier
    assert t["status"] != "complete" and t["answer"] == ""
    assert "34" in t["stop_reason"] and "no stronger" in t["stop_reason"]
    assert t["budget"]["model_calls_used"] == 1 and cost_complete(t)


def test_ask_default_policy_keeps_medium_and_its_tier_move(ask):
    t, prov = ask(TRAIN, GOOD)
    assert prov.calls == [(MEDIUM, 256)] and t["plan"]["medium_drafter"] == "medium"
    assert model_step(t) == {"kind": "model", "tier": "medium", "tool": None, "args": {}}
    t, prov = ask(COUNT, WRONG_COUNT, ("There are 34 such integers.", 10, "stop"))
    assert prov.calls == [(MEDIUM, 256), (LARGE, 256)] and t["status"] == "complete"


@pytest.mark.parametrize("query,script,calls", [
    (CAPITAL, [("The capital city of Peru is Lima.", 10, "stop")], [(SMALL, 128)]),
    (RISKY, [("No. Do not stop blood pressure medication without talking to your doctor.", 25, "stop"),
             ('{"verdict": "supported", "reason": "Consistent with standard advice."}', 20, "stop")],
     [(LARGE, 512), (MEDIUM, 512)]),
])
def test_ask_easy_and_verification_routes_are_not_eligible(ask, query, script, calls):
    t, prov = ask(query, *script, drafter=PRICE)
    assert prov.calls == calls and t["plan"]["medium_drafter"] == PRICE
    assert "nominal_tier" not in model_step(t)["args"]


@pytest.mark.parametrize("tiers,why", [
    ({**DEFAULT, "large": TierSpec("custom/unpriced-large")}, "medium kept: no stronger"),
    ({**DEFAULT, "medium": TierSpec("custom/unpriced-medium")}, "has no configured rates"),
    ({**DEFAULT, "large": TierSpec("tied/large", 0.80, 4.00)}, "medium kept: no stronger"),       # tied rates
    ({**DEFAULT, "large": TierSpec("dearer-in/large", 0.81, 0.71)}, "medium kept: no stronger"),  # input dearer
])
def test_ask_unpriced_or_tied_or_dearer_keeps_medium(ask, tiers, why):
    t, prov = ask(TRAIN, GOOD, drafter=PRICE, tiers=tiers)
    assert prov.calls == [(tiers["medium"].model, 256)]
    step = model_step(t)
    assert step["tier"] == "medium" and step["args"]["nominal_tier"] == "medium"
    assert why in step["args"]["drafter_reason"]


def test_ask_rejects_an_unknown_drafter_setting(monkeypatch):
    env(monkeypatch, "cheapest")
    prov = Scripted()
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: Gateway(prov, S))
    try:
        r = TestClient(app).post("/ask", json={"query": TRAIN})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 500 and "NR_MEDIUM_DRAFTER must be one of medium, price_dominant" in r.json()["detail"]
    assert prov.calls == []


# ---- benchmark runner ----------------------------------------------------------------------------

def row(rid, question, answer, unit=None):
    return {"id": rid, "split": "dev", "difficulty": "medium", "task": "fixture", "question": question,
            "answer_type": "number", "answer": answer, "unit": unit, "confusers": [], "sources": []}


ROWS = [row("fx-train", TRAIN, "80", "km/h"), row("fx-count", COUNT, "34")]


def bench(adaptive_script, baseline_script, drafter, rows=ROWS):
    provs = {"adaptive": Scripted(*adaptive_script), "always_large": Scripted(*baseline_script)}
    gws = {arm: Gateway(p, S) for arm, p in provs.items()}
    results = bm.run_benchmark(rows, gws, retriever=bm.LocalRetriever().retrieve,
                               truncation_retry=RETRY, medium_drafter=drafter)
    assert all(not p.script for p in provs.values()), "unused fixture replies"
    return {(r["row_id"], r["arm"]): r for r in results}, provs


BASE = [(GOOD[0], 30, "stop"), ("There are 34 such integers.", 10, "stop")]


def test_benchmark_candidate_success_retry_and_mismatch_with_fixed_baseline():
    rows = ROWS + [row("fx-train-cut", TRAIN, "80", "km/h")]
    r, provs = bench([GOOD, WRONG_COUNT, CUT, GOOD], BASE + [(GOOD[0], 30, "stop")], PRICE, rows)
    assert provs["adaptive"].calls == [(LARGE, 256), (LARGE, 256), (LARGE, 256), (LARGE, 512)]
    assert provs["always_large"].calls == [(LARGE, 512)] * 3  # fixed baseline: one 512-token call
    ok, miss, cut = r["fx-train", "adaptive"], r["fx-count", "adaptive"], r["fx-train-cut", "adaptive"]
    assert (ok["released"], ok["score"]["correct"], ok["tiers"], ok["models"], ok["caps"]) == \
        (True, True, ["large"], [LARGE], [256])
    assert ok["drafter_reason"].startswith("drafted on large (openai/gpt-oss-120b)")
    assert (miss["released"], miss["model_calls"], miss["models"]) == (False, 1, [LARGE])
    assert (cut["released"], cut["score"]["correct"], cut["models"], cut["caps"], cut["model_calls"]) == \
        (True, True, [LARGE, LARGE], [256, 512], 2)
    for o in (ok, miss, cut):
        assert o["cost_usd"] is not None and o["unpriced_models"] == []
    for rid in ("fx-train", "fx-count", "fx-train-cut"):
        b = r[rid, "always_large"]
        assert b["drafter_reason"] is None and b["caps"] == [512] and b["model_calls"] == 1 and b["released"]


def test_benchmark_default_policy_keeps_medium():
    r, provs = bench([GOOD, WRONG_COUNT, ("There are 34 such integers.", 10, "stop")], BASE, "medium")
    assert provs["adaptive"].calls == [(MEDIUM, 256), (MEDIUM, 256), (LARGE, 256)]
    assert provs["always_large"].calls == [(LARGE, 512)] * 2
    assert r["fx-train", "adaptive"]["drafter_reason"] is None
    assert r["fx-count", "adaptive"]["released"] and r["fx-count", "adaptive"]["score"]["correct"]


def test_benchmark_metadata_records_both_policies_and_rejects_unknown(monkeypatch, tmp_path):
    env(monkeypatch, PRICE, RETRY)
    assert bm.main(["--ids", "dev-shopping-3,dev-capitals-1", "--runs-dir", str(tmp_path)]) == 0
    (run,) = tmp_path.iterdir()
    gen = json.loads((run / "summary.json").read_text(encoding="utf-8"))["generation"]
    assert gen["adaptive_medium_drafter"] == {"policy": PRICE, "setting": "NR_MEDIUM_DRAFTER"}
    assert gen["adaptive_truncation_retry"]["policy"] == RETRY
    assert gen["baseline"] == {"tier": "large", "max_model_calls": 1, "max_tokens": 512}
    rows = {(x["row_id"], x["arm"]): x for x in map(json.loads, (run / "results.jsonl").read_text(
        encoding="utf-8").splitlines())}
    assert rows["dev-shopping-3", "adaptive"]["tiers"][0] == "large"
    assert rows["dev-shopping-3", "adaptive"]["drafter_reason"].startswith("drafted on large")
    assert rows["dev-capitals-1", "adaptive"]["drafter_reason"] is None
    env(monkeypatch, None, None)
    assert bm.build_meta("offline", "dev", [], {"adaptive": Gateway(Scripted(), S)})["generation"][
        "adaptive_medium_drafter"]["policy"] == "medium"
    env(monkeypatch, "cheapest")
    assert bm.main(["--ids", "dev-shopping-3", "--runs-dir", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()
