"""Missing vs explicit token usage on SUCCESSFUL Groq responses, through POST /ask.

The real GroqProvider response parser runs against an offline httpx.MockTransport:
no request leaves the process. Replies and usage are FIXTURE data; rates are the
configured list prices (estimates)."""
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, TierSpec, spec_for
from neuroroute.models.gateway import Gateway, estimate_cost
from neuroroute.models.groq_provider import GroqProvider

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import benchmark_data as bd  # noqa: E402

if "benchmark" in sys.modules:
    bm = sys.modules["benchmark"]
else:
    _spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    bm = importlib.util.module_from_spec(_spec)
    sys.modules["benchmark"] = bm
    _spec.loader.exec_module(bm)

BASE = "https://groq.invalid/openai/v1"  # never resolved: the mock transport answers in-process
SMALL = "openai/gpt-oss-20b"
PRICED = Settings(groq_api_key="offline-fixture", groq_base_url=BASE,
                  tiers={"small": spec_for(SMALL), "medium": spec_for("qwen/qwen3.8-27b"),
                         "large": spec_for("openai/gpt-oss-120b")})
QUERY = "What is the capital of Japan? Reply in one sentence."
ANSWER = "Tokyo is the capital of Japan."
ABSENT = object()  # leave the usage block out entirely


def groq(settings, usage=ABSENT, answer=ANSWER):
    """The real GroqProvider with its HTTP client swapped for an offline mock."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        body = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        if usage is not ABSENT:
            body["usage"] = usage
        return httpx.Response(200, json=body)

    p = GroqProvider(settings)
    p.client = httpx.Client(base_url=settings.groq_base_url, transport=httpx.MockTransport(handler))
    p.seen = seen
    return p


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, settings, provider):
    gw = Gateway(provider, settings)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    return client.post("/ask", json={"query": QUERY}).json()


TOKYO = (118 * 0.17 + 59 * 0.36) / 1e6  # 0.0000413


# (usage block, input, output, usage_missing, cost, reason, budget charged, reported)
CASES = {
    "no usage block": (ABSENT, 0, 0, ["input_tokens", "output_tokens"], None, "missing_usage", 128, 0),
    "empty usage block": ({}, 0, 0, ["input_tokens", "output_tokens"], None, "missing_usage", 128, 0),
    "usage is null": (None, 0, 0, ["input_tokens", "output_tokens"], None, "missing_usage", 128, 0),
    "explicit null counts": ({"prompt_tokens": None, "completion_tokens": None}, 0, 0,
                             ["input_tokens", "output_tokens"], None, "missing_usage", 128, 0),
    "input count only": ({"prompt_tokens": 118}, 118, 0, ["output_tokens"], None, "missing_usage", 128, 0),
    "input count, null output": ({"prompt_tokens": 118, "completion_tokens": None}, 118, 0, ["output_tokens"],
                                 None, "missing_usage", 128, 0),
    "output count only": ({"completion_tokens": 59}, 0, 59, ["input_tokens"], None, "missing_usage", 59, 59),
    "both explicit zero": ({"prompt_tokens": 0, "completion_tokens": 0}, 0, 0, [], 0.0, None, 128, 0),
    "both present (Tokyo)": ({"prompt_tokens": 118, "completion_tokens": 59}, 118, 59, [], TOKYO, None, 59, 59),
}


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_successful_answer_with_each_usage_variant(client, case):
    usage, tin, tout, missing, cost, why, charged, reported = CASES[case]
    prov = groq(PRICED, usage)
    t = ask(client, PRICED, prov)
    assert [(path, body["model"], body["max_tokens"]) for path, body in prov.seen] == [
        ("/openai/v1/chat/completions", SMALL, 128)]
    (m,) = t["steps"]
    # the valid answer survives incomplete metadata and goes through the normal check
    assert (m["status"], m["error"], t["status"], t["answer"]) == ("ok", None, "complete", ANSWER)
    assert m["assessment"]["decision"] == "accept" and t["stop_code"] == "accepted"
    # reported counts are kept; missing ones are flagged, not mistaken for explicit zeros
    assert (m["input_tokens"], m["output_tokens"], m["usage_missing"]) == (tin, tout, missing)
    assert m["cost_unknown_reason"] == why
    if cost is None:  # a partial charge is never shown as a total
        assert m["cost_usd"] is None and t["total_cost_usd"] is None and t["priced_cost_usd"] == 0.0
        assert (t["usage_unavailable_models"], t["unpriced_models"]) == ([SMALL], [])
    else:
        assert m["cost_usd"] == pytest.approx(cost, abs=5e-11) and t["total_cost_usd"] == pytest.approx(cost)
        assert (t["usage_unavailable_models"], t["unpriced_models"]) == ([], [])
    # budget: reconcile only to a supplied positive output count; otherwise keep the reservation
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_reported"]) == (1, charged, reported)


def test_tokyo_control_is_exactly_the_live_estimate(client):
    t = ask(client, PRICED, groq(PRICED, {"prompt_tokens": 118, "completion_tokens": 59}))
    assert f"{t['total_cost_usd']:.8f}" == "0.00004130"


def test_zero_rated_model_without_usage_is_a_known_zero(client):
    free = Settings(groq_api_key="offline-fixture", groq_base_url=BASE,
                    tiers={"small": TierSpec("example/free-model", 0.0, 0.0), "medium": spec_for("qwen/qwen3.8-27b"),
                           "large": spec_for("openai/gpt-oss-120b")})
    t = ask(client, free, groq(free))
    (m,) = t["steps"]
    assert m["usage_missing"] == ["input_tokens", "output_tokens"]
    assert (m["cost_usd"], m["cost_unknown_reason"], t["total_cost_usd"]) == (0.0, None, 0.0)
    assert t["answer"] == ANSWER and t["usage_unavailable_models"] == []


def test_unpriced_model_without_usage_reports_missing_rates(client):
    custom = Settings(groq_api_key="offline-fixture", groq_base_url=BASE,
                      tiers={"small": spec_for("example/custom-model"), "medium": spec_for("qwen/qwen3.8-27b"),
                             "large": spec_for("openai/gpt-oss-120b")})
    t = ask(client, custom, groq(custom, {"prompt_tokens": 118}))
    (m,) = t["steps"]
    assert (m["input_tokens"], m["usage_missing"], m["cost_usd"], m["cost_unknown_reason"]) == (
        118, ["output_tokens"], None, "missing_rates")
    assert (t["unpriced_models"], t["usage_unavailable_models"]) == (["example/custom-model"], [])


def test_missing_count_with_a_zero_rate_side_stays_known():
    one_free_side = TierSpec("example/input-free", 0.0, 0.36)
    assert estimate_cost(one_free_side, 0, 59, ["input_tokens"]) == (pytest.approx(59 * 0.36 / 1e6), None)
    assert estimate_cost(one_free_side, 118, 0, ["output_tokens"]) == (None, "missing_usage")


# ---- benchmark and dashboard ------------------------------------------------------------------------

def test_benchmark_record_and_summary_label_missing_usage():
    gws = {"adaptive": Gateway(groq(PRICED), PRICED),
           "always_large": Gateway(groq(PRICED, {"prompt_tokens": 118, "completion_tokens": 59}), PRICED)}
    recs = [{"row_id": "r1", "split": "dev", "difficulty": "easy", "task": "t",
             **bm.asdict(bm.run_arm(arm, gws[arm], QUERY, retriever=lambda _: None, tools={})),
             "score": {"correct": True, "answered": True, "status": "correct", "reason": "", "extracted": ""}}
            for arm in bm.ARMS]
    a, b = recs
    assert (a["released"], a["answer"], a["model_calls"], a["output_tokens_charged"]) == (True, ANSWER, 1, 128)
    assert (a["cost_usd"], a["priced_cost_usd"], a["usage_unavailable_models"]) == (None, 0.0, [SMALL])
    assert b["cost_usd"] == pytest.approx((118 * 0.33 + 59 * 0.71) / 1e6) and b["usage_unavailable_models"] == []
    s = bm.summarize(recs)["arms"]
    assert s["adaptive"]["cost_usd"] is None and s["adaptive"]["usage_unavailable_models"] == [SMALL]
    assert bd.fmt_arm_cost(s["adaptive"]) == f"incomplete (known-cost subtotal $0; usage unavailable: {SMALL})"


@pytest.fixture
def no_usage_run(tmp_path):
    rows = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
    picked = [rows["dev-capitals-1"]]
    gws = {"adaptive": Gateway(groq(PRICED), PRICED),
           "always_large": Gateway(groq(PRICED, {"prompt_tokens": 50, "completion_tokens": 9}), PRICED)}
    results = bm.run_benchmark(picked, gws, retriever=lambda _: None)
    return bm.write_run(results, bm.build_meta("offline", "dev", picked, gws), tmp_path)


def test_dashboard_labels_a_successful_reply_without_usage(no_usage_run, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(no_usage_run.parent))
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "Benchmark_runs.py"), default_timeout=30).run()
    assert not at.exception
    cell = at.table[0].value.loc["Estimated total cost (USD)", "Adaptive NeuroRoute"]
    assert cell == f"incomplete (known-cost subtotal $0; usage unavailable: {SMALL})"
    assert any("Usage unavailable" in w.value and "not a saving" in w.value for w in at.warning)
    md = " ".join(m.value for m in at.markdown)
    assert f"**Estimated cost:** incomplete (known-cost subtotal $0; usage unavailable: {SMALL})" in md
