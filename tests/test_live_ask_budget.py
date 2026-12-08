"""Live Ask budget reporting: the page must describe the budget the backend actually applied, from the
returned trace. Fully offline: the page's POST goes through a recording mock transport, either into the
real FastAPI /ask backed by the offline FIXTURE provider (real trace shape) or to a hand-written FIXTURE
trace. Questions are fresh synthetic ones, not benchmark rows."""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import live_client  # noqa: E402
import live_view  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")
COMBINED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
            "NR_TOKEN_POLICY": "adaptive_first_call"}
SHOP_Q = ("Pens cost $3 each and notebooks cost $5 each. Maya buys 4 pens and 2 notebooks and pays with a "
          "$50 bill. How much change does she get?")


@pytest.fixture
def backend(monkeypatch):
    """Forward the page's POST into the real /ask (offline FIXTURE provider) under a given configuration."""
    from neuroroute.api import app, get_gateway_provider
    from neuroroute.config import Settings
    from neuroroute.fixtures import OfflineFixtureProvider
    from neuroroute.models.gateway import Gateway

    def install(env: dict[str, str]):
        for k in COMBINED:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        class Recording(OfflineFixtureProvider):
            def complete(self, model, messages, *, max_tokens, temperature):
                self.sent.append({"model": model, "max_tokens": max_tokens})
                return super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)

        settings = Settings(groq_api_key="offline-fixture")
        # SHOP_Q is now computed by the calculator ("change = $28"); the FIXTURE small tier would otherwise
        # simulate an off-by-one slip on calculator questions and escalate. A correct canned reply keeps these
        # tests about the one-call budget display (10 words = 10 FIXTURE output tokens, as before).
        provider = Recording(settings, canned={SHOP_Q: "Maya gets $28 in change after buying pens and notebooks."})
        provider.sent = []
        gw = Gateway(provider, settings)
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
        api = TestClient(app)

        def handler(request: httpx.Request) -> httpx.Response:
            r = api.post("/ask", json=json.loads(request.content))
            return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})

        monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(handler))
        return provider

    yield install
    app.dependency_overrides.clear()


@pytest.fixture
def canned(monkeypatch):
    def install(t: dict):
        monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(lambda r: httpx.Response(200, json=t)))
    return install


def ask(text: str):
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.text_area(key="question").input(text)
    at.button[0].click()
    at.run()
    assert not at.exception
    return at


def table_with(at, column: str):
    found = [t.value for t in at.table if column in t.value.columns or column == t.value.index.name]
    assert found, f"no table with column {column!r}"
    return found[0]


def budget(at) -> dict[str, str]:
    t = table_with(at, "budget item")
    keys = t.index if t.index.name == "budget item" else t["budget item"]
    return dict(zip(keys, t["value"]))


def calls(at):
    return table_with(at, "cap sent")


# ---- the reported bug: combined candidate, multi-step question --------------------------------------------

def test_combined_candidate_header_reports_the_applied_first_call_cap(backend):
    provider = backend(COMBINED)
    at = ask(SHOP_Q)
    assert [c["max_tokens"] for c in provider.sent] == [512]  # what the small model was actually sent
    header = next(m.value for m in at.markdown if m.value.startswith("**Answer length:**"))
    assert "answer cap 128 tokens per attempt" not in header
    assert header == ("**Answer length:** Auto · first answer call 512 tokens · later answer calls 128 tokens "
                      "each · request budget 640 output tokens across up to 2 calls")


def test_combined_candidate_budget_breakdown_comes_from_the_trace(backend):
    backend(COMBINED)
    at = ask(SHOP_Q)
    b = budget(at)
    assert b["Requested answer length"] == "Auto"
    assert b["Applied answer length"] == "Auto"
    assert b["First-call allocation"] == "512 tokens (multi-step: word problem combining 5 quantities)"
    assert b["Regeneration cap"] == "128 tokens per later answer call"
    assert b["Same-model truncation retry"].startswith("not budgeted for this request: ")
    assert "not larger" in b["Same-model truncation retry"]
    assert b["Verification cap"] == "no verification planned"
    assert b["Total request budget"] == "640 output tokens across up to 2 model calls"
    assert b["Output tokens reported"] == "10 reported by the provider (10 charged against the budget)"
    assert b["Remaining"] == "630 output tokens · 1 model call"
    c = calls(at)
    assert list(c["call"]) == ["first answer call"] and list(c["cap sent"]) == ["512"]
    assert list(c["tier"]) == ["small"] and list(c["tokens reported"]) == ["10"]


def test_standard_configuration_keeps_the_route_cap_wording(backend):
    provider = backend({})
    at = ask(SHOP_Q)
    assert [c["max_tokens"] for c in provider.sent] == [128]
    assert next(m.value for m in at.markdown if m.value.startswith("**Answer length:**")) == ("**Answer length:** Auto · answer cap 128 tokens per attempt · "
                                    "request budget 256 output tokens across up to 2 calls")
    b = budget(at)
    assert b["First-call allocation"] == "128 tokens (the route cap; no adaptive first-call allocation)"
    assert b["Same-model truncation retry"] == "not enabled (policy: escalate to a stronger model)"
    assert list(calls(at)["cap sent"]) == ["128"]


# ---- hand-written FIXTURE traces -------------------------------------------------------------------------

def model_step(tier, attempt, cap, out_tokens, finish="stop", status="ok", trigger=None, model=None, output="x"):
    return {"step": {"kind": "model", "tier": tier}, "status": status, "attempt": attempt, "max_tokens": cap,
            "output_tokens": out_tokens, "finish_reason": finish, "trigger": trigger, "latency_ms": 100.0,
            "model": model or {"small": "openai/gpt-oss-20b", "medium": "qwen/qwen3.8-27b",
                               "large": "openai/gpt-oss-120b"}[tier], "output": output}


def fixture_trace(steps, limits, plan_extra=None, **kw):
    charged = sum(s.get("output_tokens") or 0 for s in steps)
    base = {"query": "q", "status": "complete", "answer": "x", "stop_code": "accepted", "escalations": 0,
            "total_latency_ms": 100.0, "total_cost_usd": 0.00001, "priced_cost_usd": 0.00001,
            "unpriced_models": [], "usage_unavailable_models": [], "steps": steps,
            "plan": {"steps": [{"kind": "model", "tier": steps[0]["step"]["tier"]}], "budget": limits,
                     "answer_length": "auto", **(plan_extra or {})},
            "budget": {"limits": limits, "model_calls_used": sum(1 for s in steps if s["status"] in ("ok", "failed")),
                       "output_tokens_charged": charged, "output_tokens_reported": charged}}
    base.update(kw)
    return base


def test_same_model_truncation_retry_is_labelled_and_shows_its_cap(canned):
    limits = {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 640,
              "max_tokens_per_truncation_retry": 512}
    trig = ("attempt 0 (small, openai/gpt-oss-20b) was cut off at its output cap (provider finish_reason=length, "
            "128 of 128 output tokens); experimental truncation_retry=same_model_larger_cap: one retry on the same "
            "model with up to 512 output tokens")
    canned(fixture_trace([model_step("small", 0, 128, 128, finish="length"),
                          model_step("small", 1, 512, 300, trigger=trig)], limits,
                         {"truncation_retry": "same_model_larger_cap"}, escalations=1))
    at = ask("A synthetic question")
    c = calls(at)
    assert list(c["call"]) == ["first answer call", "same-model retry (larger cap)"]
    assert list(c["cap sent"]) == ["128", "512"] and list(c["finish"]) == ["length (cut off)", "stop"]
    b = budget(at)
    assert b["Same-model truncation retry"] == "512 tokens (one retry on the same model if the first answer is cut off)"
    assert b["Remaining"] == "212 output tokens · 0 model calls"


def test_tier_escalation_is_not_called_a_retry(canned):
    limits = {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256}
    canned(fixture_trace([model_step("small", 0, 128, 20), model_step("medium", 1, 128, 25,
                                                                      trigger="attempt 0 (small) rejected: x")],
                         limits, escalations=1))
    assert list(calls(ask("A synthetic question"))["call"]) == ["first answer call", "escalation small → medium"]


def test_a_blocked_follow_up_is_never_shown_as_an_executed_call(canned):
    limits = {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 640, "max_tokens_first_call": 512}
    blocked = {"step": {"kind": "model", "tier": "small"}, "status": "budget_exhausted", "attempt": 1,
               "error": "the regeneration could use at most 128 output tokens", "latency_ms": 0.0}
    canned(fixture_trace([model_step("small", 0, 512, 512, finish="length"), blocked], limits,
                         {"token_policy": "adaptive_first_call"}, status="budget_exhausted", answer="",
                         stop_code="budget_exhausted", stop_reason="follow-up not attempted"))
    at = ask("A synthetic question")
    c = calls(at)
    assert list(c["call"]) == ["first answer call"] and list(c["cap sent"]) == ["512"]
    assert any("not executed" in m.value and "budget" in m.value for m in at.caption)


def test_verification_cap_is_shown_when_a_verify_step_is_planned(canned):
    limits = {"max_model_calls": 3, "max_tokens_per_call": 512, "max_output_tokens": 1024,
              "max_tokens_per_verify_call": 256}
    verify = {"step": {"kind": "verify", "tier": "medium"}, "status": "ok", "attempt": 0, "max_tokens": 256,
              "output_tokens": 12, "verdict": "supported", "model": "qwen/qwen3.8-27b", "latency_ms": 90.0,
              "finish_reason": "stop"}
    t = fixture_trace([model_step("large", 0, 512, 80), verify], limits)
    t["plan"]["steps"].append({"kind": "verify"})
    canned(t)
    at = ask("A synthetic question")
    assert budget(at)["Verification cap"] == "256 tokens per verifier call"
    assert list(calls(at)["call"]) == ["first answer call", "verification"]


def test_historical_trace_without_the_new_fields_still_renders(canned):
    legacy = {"query": "q", "status": "complete", "answer": "x", "stop_code": "accepted", "escalations": 0,
              "total_latency_ms": 10.0, "total_cost_usd": 0.0, "priced_cost_usd": 0.0, "unpriced_models": [],
              "usage_unavailable_models": [],
              "plan": {"steps": [{"kind": "model", "tier": "small"}],
                       "budget": {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256}},
              "budget": {"limits": {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256},
                         "model_calls_used": 1, "output_tokens_charged": 9},
              "steps": [{"step": {"kind": "model", "tier": "small"}, "status": "ok", "attempt": 0, "output": "x",
                         "model": "openai/gpt-oss-20b", "latency_ms": 10.0}]}
    canned(legacy)
    at = ask("A synthetic question")
    b = budget(at)
    assert b["Applied answer length"] == "not recorded (older trace)"
    assert b["Output tokens reported"] == "not recorded (9 charged against the budget)"
    assert b["Remaining"] == "247 output tokens · 1 model call"
    assert list(calls(at)["cap sent"]) == ["not recorded"]


def test_budget_helpers_never_raise_on_an_empty_trace():
    assert live_view.budget_rows("auto", {}) and live_view.executed_calls({}) == []
