"""Live Ask "Why this route?": every line comes from the returned trace. Offline: real /ask with the
offline FIXTURE provider, or hand-written FIXTURE traces. Fresh synthetic questions only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_view  # noqa: E402
from strip_helpers import metric_strip  # noqa: E402
from test_live_ask_budget import (COMBINED, ask, backend, canned, fixture_trace, model_step,  # noqa: E402,F401
                                  table_with)

JACKET_Q = "A jacket costs $80. It is discounted by 25%, then a 10% sales tax is added. What is the final price?"
FACT_Q = "What is the capital of Peru? Reply in one sentence."
CALC_Q = "What is 6143 * 29?"
RISK_Q = "Is it safe to take ibuprofen together with warfarin?"


def why(at) -> dict[str, str]:
    t = table_with(at, "aspect")
    keys = t.index if t.index.name == "aspect" else t["aspect"]
    return dict(zip(keys, t["detail"]))


def path(at) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("**Path taken:**")).removeprefix("**Path taken:** ")


def test_direct_fact_on_the_small_model(backend):
    backend({})
    at = ask(FACT_Q)
    assert path(at) == "Input → Small model → Confidence check → Accepted"
    w = why(at)
    assert w["Active inference policy"].startswith("standard profile (production defaults)")
    assert w["Selected model and tier"] == "small · openai/gpt-oss-20b"
    assert w["Why this model"] == "easy route → small tier"
    assert w["Tools"] == "none: the question needed no lookup or calculation"
    assert w["Retry or escalation"] == "none: the first draft decided the outcome"
    assert w["Final stopping reason"].startswith("`accepted`")


def test_calculator_then_a_tier_escalation(backend):
    backend({})
    at = ask(CALC_Q)
    assert path(at) == ("Input → Calculator → Small model → Check rejected → Escalation → Medium model → "
                        "Confidence check → Accepted")
    w = why(at)
    assert w["Tool: Calculator"].startswith("why: ") and "result: " in w["Tool: Calculator"]
    assert "escalation small → medium (tier escalation)" in w["Retry or escalation"]
    m = metric_strip(at)
    assert (m["Tier escalations"], m["Same-model retries"], m["Verification calls"]) == ("1", "0", "0")


def test_optimized_policy_with_price_based_drafting(backend):
    backend(COMBINED)
    at = ask(JACKET_Q)
    w = why(at)
    assert w["Active inference policy"].startswith("optimized profile (EXPERIMENTAL)")
    assert w["Price-based drafting"].startswith("applied: medium route drafted on large (openai/gpt-oss-120b)")
    assert w["Selected model and tier"] == "large · openai/gpt-oss-120b"
    assert w["Initial token allocation"].startswith("512 tokens: first call may use 512 tokens")
    assert w["Estimated complexity"].startswith("medium (difficulty")


def test_high_risk_question_goes_through_a_verifier(backend):
    backend({})
    at = ask(RISK_Q)
    p = path(at)
    assert "Large model" in p and "Verifier" in p
    assert why(at)["Why this model"].startswith("high-risk request: the large tier answers and a different model verifies")


def test_same_model_retry_is_not_called_an_escalation(canned):
    limits = {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 640,
              "max_tokens_per_truncation_retry": 512}
    trig = ("attempt 0 (small, openai/gpt-oss-20b) was cut off at its output cap (provider finish_reason=length, "
            "128 of 128 output tokens); experimental truncation_retry=same_model_larger_cap: one retry on the same "
            "model with up to 512 output tokens")
    first = model_step("small", 0, 128, 128, finish="length")
    first["assessment"] = {"decision": "escalate", "score": 0.3, "threshold": 0.5, "reasons": ["cut off"]}
    retry = model_step("small", 1, 512, 300, trigger=trig)
    retry["assessment"] = {"decision": "accept", "score": 0.5, "threshold": 0.5, "reasons": []}
    canned(fixture_trace([first, retry], limits, {"truncation_retry": "same_model_larger_cap"}, escalations=1))
    at = ask("A synthetic question")
    assert path(at) == "Input → Small model → Check rejected → Larger-cap retry → Confidence check → Accepted"
    assert "same-model retry (larger cap) (same-model retry, not an escalation)" in why(at)["Retry or escalation"]
    m = metric_strip(at)
    assert (m["Tier escalations"], m["Same-model retries"], m["Verification calls"]) == ("0", "1", "0")


def test_withheld_by_the_budget_shows_the_blocked_follow_up(canned):
    limits = {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 640, "max_tokens_first_call": 512}
    first = model_step("small", 0, 512, 512, finish="length", output="DRAFT-MARKER partial working")
    first["assessment"] = {"decision": "escalate", "score": 0.3, "threshold": 0.5, "reasons": ["cut off"]}
    blocked = {"step": {"kind": "model", "tier": "small"}, "status": "budget_exhausted", "attempt": 1,
               "error": "a regeneration could use at most 128 output tokens", "latency_ms": 0.0}
    canned(fixture_trace([first, blocked], limits, {"token_policy": "adaptive_first_call"}, status="budget_exhausted",
                         answer="", stop_code="budget_exhausted", draft="DRAFT-MARKER partial working",
                         stop_reason="follow-up not attempted: a regeneration could use at most 128 output tokens"))
    at = ask("A synthetic question")
    assert path(at) == "Input → Small model → Check rejected → Stopped: budget"
    w = why(at)
    assert w["Retry or escalation"].startswith("follow-up blocked by the budget: a regeneration could use at most 128")
    assert w["Final stopping reason"].startswith("`budget_exhausted`: follow-up not attempted")
    assert not any("DRAFT-MARKER" in v for v in w.values())  # model text is not repeated in this section


def test_older_trace_without_estimate_or_policies_renders():
    t = {"status": "complete", "stop_code": "accepted", "steps": [
        {"step": {"kind": "model", "tier": "small"}, "status": "ok", "attempt": 0, "model": "m"}]}
    rows = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert rows["Estimated complexity"] == "not recorded (older trace)"
    assert rows["Active inference policy"] == "not recorded (older trace)"
    assert live_view.route_pathway(t) == ["Input", "Small model", "Accepted"]
    assert live_view.route_pathway({}) == ["Input", "Not released"]
