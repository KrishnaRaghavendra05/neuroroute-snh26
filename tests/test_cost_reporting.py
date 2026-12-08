"""Unknown cost stays visible: an unpriced model's calls are never reported as $0.

Offline only. Providers are FIXTURE data reporting positive token usage; rows come
from the development split. Rates are the configured list prices (estimates)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, TierSpec, spec_for
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.schemas import Trace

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

CUSTOM = "example/custom-model"
MIXED = Settings(groq_api_key="fixture", tiers={"small": spec_for(CUSTOM),             # unpriced
                                                "medium": spec_for("qwen/qwen3.8-27b"),
                                                "large": spec_for("openai/gpt-oss-120b")})
IN, OUT = 100, 10
MEDIUM_COST = (IN * 0.80 + OUT * 4.00) / 1e6      # 0.00012
LARGE_COST = (IN * 0.33 + OUT * 0.71) / 1e6       # 0.0000401


class Calc:
    """FIXTURE: the unpriced small model gets the arithmetic wrong; others restate the calculator."""

    def __init__(self):
        self.calls = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        prompt = messages[-1].content
        if "[Tool result: calculator]" in prompt:
            value = prompt.split("[Tool result: calculator]\n", 1)[1].split("= ", 1)[1].split()[0]
            return ProviderReply("The answer is 1." if model == CUSTOM else f"The answer is {value}.", IN, OUT)
        return ProviderReply("Leonardo da Vinci painted the Mona Lisa.", IN, OUT)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, query, settings, provider):
    gw = Gateway(provider, settings)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    return client.post("/ask", json={"query": query}).json()


# ---- controls ---------------------------------------------------------------------------------------

def test_tokyo_live_trace_cost_is_unchanged():
    """The live Tokyo request: 118 in + 59 out on openai/gpt-oss-20b is a known estimate."""
    gw = Gateway(Calc(), Settings(groq_api_key="x", tiers={"small": spec_for("openai/gpt-oss-20b"),
                                                          "medium": spec_for("qwen/qwen3.8-27b"),
                                                          "large": spec_for("openai/gpt-oss-120b")}))
    gw.provider.complete = lambda *a, **k: ProviderReply("Tokyo is the capital of Japan.", 118, 59)
    r = gw.generate("small", "What is the capital of Japan? Reply in one sentence.")
    assert r.cost_usd == pytest.approx(0.00004130, abs=5e-11)


def test_explicit_zero_rates_are_a_known_zero(client):
    free = Settings(groq_api_key="fixture", tiers={"small": TierSpec("example/free-model", 0.0, 0.0),
                                                   "medium": spec_for("qwen/qwen3.8-27b"),
                                                   "large": spec_for("openai/gpt-oss-120b")})
    t = ask(client, "Who painted the Mona Lisa?", free, Calc())
    (m,) = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert (m["model"], m["input_tokens"], m["output_tokens"], m["cost_usd"]) == ("example/free-model", IN, OUT, 0.0)
    assert (t["total_cost_usd"], t["priced_cost_usd"], t["unpriced_models"]) == (0.0, 0.0, [])
    assert bd.fmt_arm_cost({"cost_usd": 0.0, "priced_cost_usd": 0.0, "unpriced_models": []}) == "$0"


def test_unpriced_only_request_keeps_answer_and_usage_but_cost_is_unknown(client):
    t = ask(client, "Who painted the Mona Lisa?", MIXED, Calc())
    (m,) = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert t["status"] == "complete" and t["answer"] == "Leonardo da Vinci painted the Mona Lisa."
    assert (m["model"], m["input_tokens"], m["output_tokens"], m["cost_usd"]) == (CUSTOM, IN, OUT, None)
    assert (t["total_cost_usd"], t["priced_cost_usd"], t["unpriced_models"]) == (None, 0.0, [CUSTOM])


def test_mixed_request_reports_incomplete_cost_and_keeps_every_call(client):
    prov = Calc()
    t = ask(client, "What is 1847 * 392?", MIXED, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert prov.calls == [CUSTOM, "qwen/qwen3.8-27b"] and t["escalations"] == 1
    assert [(s["model"], s["input_tokens"], s["output_tokens"]) for s in models] == [
        (CUSTOM, IN, OUT), ("qwen/qwen3.8-27b", IN, OUT)]
    assert [s["cost_usd"] for s in models] == [None, pytest.approx(MEDIUM_COST)]
    assert (t["status"], t["answer"]) == ("complete", "The answer is 724024.")
    assert t["total_cost_usd"] is None  # incomplete, not the medium call alone
    assert t["priced_cost_usd"] == pytest.approx(MEDIUM_COST) and t["unpriced_models"] == [CUSTOM]
    back = Trace.model_validate(t)  # a serialized trace round-trips with the unknown cost intact
    assert back.total_cost_usd is None and back.unpriced_models == [CUSTOM]


# ---- failed and blocked calls -------------------------------------------------------------------------

class Timeout:
    """FIXTURE provider that raises before returning any usage."""

    def __init__(self):
        self.calls = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, max_tokens))
        raise TimeoutError("read timed out")


class BadReply(Timeout):
    """FIXTURE: the provider returns a reply the gateway cannot accept (text None), so the
    gateway itself raises. (Null usage alone is no longer an error: see test_groq_usage.py.)"""

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, max_tokens))
        return ProviderReply(None, 10, 10)


def test_unpriced_timeout_through_ask_keeps_model_and_unknown_cost(client):
    prov = Timeout()
    t = ask(client, "Who painted the Mona Lisa?", MIXED, prov)
    (m,) = t["steps"]
    assert prov.calls == [(CUSTOM, 128)]
    assert (m["status"], m["model"], m["max_tokens"], m["input_tokens"], m["output_tokens"]) == (
        "failed", CUSTOM, 128, 0, 0)
    assert "TimeoutError: read timed out" in m["error"]  # original error kept
    assert m["cost_usd"] is None
    assert (t["total_cost_usd"], t["priced_cost_usd"], t["unpriced_models"]) == (None, 0.0, [CUSTOM])
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_reported"]) == (1, 128, 0)
    assert (t["status"], t["stop_code"], t["answer"]) == ("failed", "step_failed", "")


def test_unpriced_call_where_gateway_raises_keeps_model_and_unknown_cost(client):
    t = ask(client, "Who painted the Mona Lisa?", MIXED, BadReply())
    (m,) = t["steps"]
    assert (m["status"], m["model"], m["max_tokens"], m["cost_usd"]) == ("failed", CUSTOM, 128, None)
    assert "ModelCallError" in m["error"]
    assert (t["total_cost_usd"], t["priced_cost_usd"], t["unpriced_models"]) == (None, 0.0, [CUSTOM])
    assert t["budget"]["model_calls_used"] == 1 and t["budget"]["output_tokens_charged"] == 128


PRICED = Settings(groq_api_key="fixture", tiers={"small": spec_for("openai/gpt-oss-20b"),
                                                 "medium": spec_for("qwen/qwen3.8-27b"),
                                                 "large": spec_for("openai/gpt-oss-120b")})


def test_priced_timeout_cost_is_unknown_usage_unavailable(client):
    """Decision: an attempted call to a model with nonzero rates that reports no
    usage has unknown cost (it may have been billed), not a known $0."""
    prov = Timeout()
    t = ask(client, "Who painted the Mona Lisa?", PRICED, prov)
    (m,) = t["steps"]
    assert prov.calls == [("openai/gpt-oss-20b", 128)]  # one attempted call
    assert (m["status"], m["model"], m["input_tokens"], m["output_tokens"]) == ("failed", "openai/gpt-oss-20b", 0, 0)
    assert (m["cost_usd"], m["cost_unknown_reason"]) == (None, "missing_usage")
    assert "TimeoutError: read timed out" in m["error"]
    assert (t["total_cost_usd"], t["priced_cost_usd"]) == (None, 0.0)
    assert (t["unpriced_models"], t["usage_unavailable_models"]) == ([], ["openai/gpt-oss-20b"])  # rates still known
    assert PRICED.tiers["small"].priced
    b = t["budget"]
    assert (b["model_calls_used"], b["output_tokens_charged"], b["output_tokens_reported"]) == (1, 128, 0)


def test_priced_call_where_gateway_raises_is_usage_unavailable(client):
    t = ask(client, "Who painted the Mona Lisa?", PRICED, BadReply())
    (m,) = t["steps"]
    assert (m["model"], m["max_tokens"], m["cost_usd"], m["cost_unknown_reason"]) == (
        "openai/gpt-oss-20b", 128, None, "missing_usage")
    assert "ModelCallError" in m["error"] and t["budget"]["model_calls_used"] == 1
    assert (t["unpriced_models"], t["usage_unavailable_models"]) == ([], ["openai/gpt-oss-20b"])


def test_zero_rated_timeout_is_a_known_zero(client):
    free = Settings(groq_api_key="fixture", tiers={"small": TierSpec("example/free-model", 0.0, 0.0),
                                                   "medium": spec_for("qwen/qwen3.8-27b"),
                                                   "large": spec_for("openai/gpt-oss-120b")})
    prov = Timeout()
    t = ask(client, "Who painted the Mona Lisa?", free, prov)
    (m,) = t["steps"]
    assert prov.calls == [("example/free-model", 128)] and m["status"] == "failed"
    assert (m["cost_usd"], m["cost_unknown_reason"]) == (0.0, None)
    assert (t["total_cost_usd"], t["unpriced_models"], t["usage_unavailable_models"]) == (0.0, [], [])


def test_unpriced_model_with_tokens_is_missing_rates_not_usage(client):
    t = ask(client, "Who painted the Mona Lisa?", MIXED, Calc())
    (m,) = t["steps"]
    assert (m["input_tokens"], m["output_tokens"], m["cost_unknown_reason"]) == (IN, OUT, "missing_rates")
    assert (t["unpriced_models"], t["usage_unavailable_models"]) == ([CUSTOM], [])


class SmallOkMediumTimeout(Calc):
    """FIXTURE: the priced small model answers (wrongly, so NeuroRoute escalates); medium times out."""

    def complete(self, model, messages, *, max_tokens, temperature):
        if model == "qwen/qwen3.8-27b":
            self.calls.append(model)
            raise TimeoutError("read timed out")
        self.calls.append(model)
        return ProviderReply("The answer is 1.", IN, OUT)


SMALL_COST = (IN * 0.17 + OUT * 0.36) / 1e6


def test_successful_priced_call_plus_priced_timeout_is_incomplete_with_subtotal(client):
    prov = SmallOkMediumTimeout()
    t = ask(client, "What is 1847 * 392?", PRICED, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert prov.calls == ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    assert [(s["status"], s["cost_unknown_reason"]) for s in models] == [("ok", None), ("failed", "missing_usage")]
    assert models[0]["cost_usd"] == pytest.approx(SMALL_COST) and models[1]["cost_usd"] is None
    assert t["total_cost_usd"] is None and t["priced_cost_usd"] == pytest.approx(SMALL_COST)
    assert (t["unpriced_models"], t["usage_unavailable_models"]) == ([], ["qwen/qwen3.8-27b"])
    assert t["budget"]["model_calls_used"] == 2


def test_legacy_step_with_null_cost_and_no_reason_reads_as_missing_rates():
    t = Trace.model_validate({"query": "q", "steps": [
        {"step": {"kind": "model", "tier": "small"}, "model": "old-model", "cost_usd": None}]})
    assert (t.total_cost_usd, t.unpriced_models, t.usage_unavailable_models) == (None, ["old-model"], [])


def test_blocked_call_adds_no_cost_and_no_unpriced_model():
    from neuroroute.executor import execute
    from neuroroute.schemas import ComputeBudget, Plan, PlanStep
    prov = Timeout()
    plan = Plan(steps=[PlanStep(kind="model", tier="small")],
                budget=ComputeBudget(max_model_calls=0, max_tokens_per_call=128, max_output_tokens=256))
    t = execute(Gateway(prov, MIXED), "Who painted the Mona Lisa?", plan, retriever=lambda _: None, tools={})
    (m,) = t.steps
    assert prov.calls == []  # never reached the gateway
    assert (m.status, m.model, m.max_tokens, m.cost_usd) == ("budget_exhausted", None, None, 0.0)
    assert (t.total_cost_usd, t.priced_cost_usd, t.unpriced_models, t.usage_unavailable_models) == (0.0, 0.0, [], [])
    assert m.cost_unknown_reason is None
    assert t.budget.model_calls_used == 0 and t.stop_code == "budget_exhausted"


def test_blocked_priced_call_is_a_known_zero():
    from neuroroute.executor import execute
    from neuroroute.schemas import ComputeBudget, Plan, PlanStep
    prov = Timeout()
    plan = Plan(steps=[PlanStep(kind="model", tier="small")],
                budget=ComputeBudget(max_model_calls=0, max_tokens_per_call=128, max_output_tokens=256))
    t = execute(Gateway(prov, PRICED), "Who painted the Mona Lisa?", plan, retriever=lambda _: None, tools={})
    assert prov.calls == [] and t.steps[0].status == "budget_exhausted"
    assert (t.total_cost_usd, t.unpriced_models, t.usage_unavailable_models) == (0.0, [], [])


def test_benchmark_keeps_unpriced_timeout_incomplete():
    gw = Gateway(Timeout(), MIXED)
    rec = [_record(bm.run_arm(arm, gw, "Who painted the Mona Lisa?", retriever=lambda _: None, tools={}), "r1")
           for arm in bm.ARMS]
    a, b = rec
    assert (a["status"], a["models"], a["model_calls"]) == ("failed", [CUSTOM], 1)
    assert (a["cost_usd"], a["priced_cost_usd"], a["unpriced_models"]) == (None, 0.0, [CUSTOM])
    # the priced always-large timeout: rates known, usage missing
    assert (b["models"], b["cost_usd"], b["unpriced_models"], b["usage_unavailable_models"]) == (
        ["openai/gpt-oss-120b"], None, [], ["openai/gpt-oss-120b"])
    s = bm.summarize(rec)["arms"]
    assert (s["adaptive"]["cost_usd"], s["adaptive"]["priced_cost_usd"], s["adaptive"]["unpriced_models"]) == (
        None, 0.0, [CUSTOM])
    assert bd.fmt_arm_cost(s["adaptive"]) == f"incomplete (known-cost subtotal $0; unpriced: {CUSTOM})"
    assert bd.fmt_arm_cost(s["always_large"]) == (
        "incomplete (known-cost subtotal $0; usage unavailable: openai/gpt-oss-120b)")


# ---- benchmark --------------------------------------------------------------------------------------

def _record(out, row_id):
    return {"row_id": row_id, "split": "dev", "difficulty": "easy", "task": "t", **bm.asdict(out),
            "score": {"correct": True, "answered": True, "status": "correct", "reason": "", "extracted": ""}}


def test_benchmark_arm_with_an_unpriced_call_is_incomplete_with_priced_subtotal():
    gw = Gateway(Calc(), MIXED)
    rec = [_record(bm.run_arm(arm, gw, q, retriever=lambda _: None, tools=bm.TOOLS), rid)
           for rid, q in (("r1", "What is 1847 * 392?"), ("r2", "What is 12 * 12?")) for arm in bm.ARMS]
    adaptive = [r for r in rec if r["arm"] == "adaptive"]
    assert all(r["cost_usd"] is None and r["unpriced_models"] == [CUSTOM] for r in adaptive)
    assert [r["models"] for r in adaptive] == [[CUSTOM, "qwen/qwen3.8-27b"]] * 2
    s = bm.summarize(rec)["arms"]
    a, b = s["adaptive"], s["always_large"]
    assert (a["model_calls"], a["input_tokens"], a["output_tokens"]) == (4, 4 * IN, 4 * OUT)  # every call kept
    assert a["cost_usd"] is None and a["unpriced_models"] == [CUSTOM]
    assert a["priced_cost_usd"] == pytest.approx(2 * MEDIUM_COST, abs=1e-8)
    assert b["cost_usd"] == pytest.approx(2 * LARGE_COST, abs=1e-8) and b["unpriced_models"] == []
    assert b["priced_cost_usd"] == pytest.approx(b["cost_usd"])
    table = bm.format_table({"arms": s, "paired": bm.summarize(rec)["paired"]})
    assert "incomplete:0.00024+?" in table and "costs are not comparable" in table and f"{CUSTOM}" in table


def test_legacy_records_without_priced_fields_summarize_as_before():
    legacy = [{"arm": arm, "row_id": "r1", "latency_ms": 1.0, "model_calls": 1, "input_tokens": 1,
               "output_tokens": 1, "output_tokens_charged": 1, "cost_usd": c, "escalations": 0,
               "status": "complete", "score": {"correct": True, "answered": True, "status": "correct"}}
              for arm, c in (("adaptive", 0.0001), ("always_large", 0.0002))]
    s = bm.summarize(legacy)["arms"]
    assert (s["adaptive"]["cost_usd"], s["adaptive"]["priced_cost_usd"], s["adaptive"]["unpriced_models"]) == (
        0.0001, 0.0001, [])
    assert bd.fmt_arm_cost({"cost_usd": 0.0001}) == "$0.0001"  # old saved summary: no new fields


# ---- dashboard --------------------------------------------------------------------------------------

def test_fmt_arm_cost_never_shows_incomplete_as_zero():
    incomplete = {"cost_usd": None, "priced_cost_usd": 0.0, "unpriced_models": [CUSTOM]}
    assert bd.cost_incomplete(incomplete)
    assert bd.fmt_arm_cost(incomplete) == f"incomplete (known-cost subtotal $0; unpriced: {CUSTOM})"
    both = {"cost_usd": None, "priced_cost_usd": 0.00002, "unpriced_models": [CUSTOM],
            "usage_unavailable_models": ["qwen/qwen3.8-27b"]}
    assert bd.fmt_arm_cost(both) == (f"incomplete (known-cost subtotal $0.00002; unpriced: {CUSTOM}; "
                                     "usage unavailable: qwen/qwen3.8-27b)")
    assert not bd.cost_incomplete({"cost_usd": 0.0, "priced_cost_usd": 0.0, "unpriced_models": []})
    assert bd.fmt_arm_cost({"cost_usd": None}) == "unavailable"  # a malformed legacy value stays unavailable


@pytest.fixture
def mixed_run(tmp_path):
    ids = ["dev-multiplication-1", "dev-capitals-1"]
    rows = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
    gws = {arm: Gateway(Calc(), MIXED) for arm in bm.ARMS}
    results = bm.run_benchmark([rows[i] for i in ids], gws, retriever=lambda _: None)
    return bm.write_run(results, bm.build_meta("offline", "dev", [rows[i] for i in ids], gws), tmp_path)


def test_saved_mixed_run_and_dashboard_show_incomplete_cost(mixed_run, monkeypatch):
    from streamlit.testing.v1 import AppTest
    summary = json.loads((mixed_run / "summary.json").read_text(encoding="utf-8"))
    a, b = summary["arms"]["adaptive"], summary["arms"]["always_large"]
    assert a["cost_usd"] is None and a["unpriced_models"] == [CUSTOM] and a["model_calls"] >= 2
    assert isinstance(b["cost_usd"], float) and b["unpriced_models"] == []

    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(mixed_run.parent))
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "Benchmark_runs.py"), default_timeout=30).run()
    assert not at.exception
    shown = at.table[0].value
    cell = shown.loc["Estimated total cost (USD)", "Adaptive NeuroRoute"]
    assert cell.startswith("incomplete (known-cost subtotal $") and f"unpriced: {CUSTOM}" in cell
    assert shown.loc["Estimated total cost (USD)", "Always-large (matched tools)"] == bd.fmt_cost(b["cost_usd"])
    assert any("Cost comparison unavailable" in w.value and "not a saving" in w.value for w in at.warning)
    md = " ".join(m.value for m in at.markdown)
    assert "**Estimated cost:** incomplete (known-cost subtotal" in md


@pytest.fixture
def timeout_run(tmp_path):
    rows = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
    picked = [rows["dev-multiplication-1"]]
    gws = {"adaptive": Gateway(SmallOkMediumTimeout(), PRICED), "always_large": Gateway(Calc(), PRICED)}
    results = bm.run_benchmark(picked, gws, retriever=lambda _: None)
    return bm.write_run(results, bm.build_meta("offline", "dev", picked, gws), tmp_path)


def test_dashboard_explains_a_priced_timeout_as_usage_unavailable(timeout_run, monkeypatch):
    from streamlit.testing.v1 import AppTest
    a = json.loads((timeout_run / "summary.json").read_text(encoding="utf-8"))["arms"]["adaptive"]
    assert (a["model_calls"], a["cost_usd"], a["unpriced_models"], a["usage_unavailable_models"]) == (
        2, None, [], ["qwen/qwen3.8-27b"])
    assert a["priced_cost_usd"] == pytest.approx(SMALL_COST)  # the successful small call's estimate
    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(timeout_run.parent))
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "Benchmark_runs.py"), default_timeout=30).run()
    assert not at.exception
    cell = at.table[0].value.loc["Estimated total cost (USD)", "Adaptive NeuroRoute"]
    assert cell == f"incomplete (known-cost subtotal {bd.fmt_cost(a['priced_cost_usd'])}; " \
                   "usage unavailable: qwen/qwen3.8-27b)"
    warning = next(w.value for w in at.warning if "Cost comparison unavailable" in w.value)
    assert "usage unavailable: qwen/qwen3.8-27b" in warning
    assert "did not supply all token counts needed to estimate this call's cost" in warning
