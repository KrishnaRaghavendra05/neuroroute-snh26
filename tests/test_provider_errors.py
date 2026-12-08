"""Provider error diagnostics and bounded recovery (neuroroute.models.provider_errors, executor fallback).

Every HTTP response here is SCRIPTED FIXTURE data behind an offline httpx.MockTransport or a scripted provider:
no request leaves the process. Error bodies follow the OpenAI-compatible {"error": {...}} shape; their wording is
invented for the tests, not copied from any provider log."""
import json

import httpx
import pytest

from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.models.groq_provider import GroqProvider
from neuroroute.models.provider_errors import MAX_MESSAGE, ProviderError, classify, sanitize
from neuroroute.planning import Policies, plan_request
from neuroroute.schemas import Message

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
FAKE_KEY = "gsk_" + "Z" * 40
MSG = [Message(role="user", content="Which river flows through Lyon?")]


def err(message, type_="invalid_request_error", code=None):
    e = {"message": message, "type": type_}
    if code:
        e["code"] = code
    return {"error": e}


def groq(*responses):
    """GroqProvider behind a MockTransport; each item is (status, body, headers) or httpx.TimeoutException."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        item = responses[min(len(seen), len(responses)) - 1]
        if isinstance(item, Exception):
            raise item
        status, body, headers = item
        return httpx.Response(status, json=body, headers=headers or {})

    p = GroqProvider(Settings(groq_api_key=FAKE_KEY), max_retries=2)
    p.client = httpx.Client(base_url="https://groq.invalid/openai/v1", transport=httpx.MockTransport(handler))
    return p, seen


# ---------------------------------------------------------------- classification

@pytest.mark.parametrize("status,body,category,recoverable", [
    (400, err("The model `old/model` has been decommissioned and is no longer supported.", code="model_decommissioned"),
     "unsupported_model", True),
    (404, err("The model `x/y` does not exist or you do not have access to it.", code="model_not_found"),
     "unsupported_model", True),
    (400, err("max_tokens must be less than or equal to 8192"), "invalid_parameters", False),
    (400, err("Please reduce the length of the messages: maximum context length exceeded",
              code="context_length_exceeded"), "invalid_parameters", False),
    (401, err("Invalid API Key", code="invalid_api_key"), "auth_permission", False),
    (403, err("Access denied for this organization", type_="permission_error"), "auth_permission", False),
    (400, err("Request was flagged by content moderation", code="content_filter"), "content_refusal", False),
    (429, err("Rate limit reached", type_="tokens", code="rate_limit_exceeded"), "rate_limit", False),
    (503, err("Service unavailable", type_="internal_server_error"), "temporary", False),
    (400, err("Bad request"), "unknown", False),       # an unexplained 400 is never guessed at
    (400, None, "unknown", False),
    (418, err("teapot"), "unknown", False),
])
def test_classification(status, body, category, recoverable):
    f = classify(status=status, body=body, model="m", max_tokens=256)
    assert (f.category, f.recoverable, f.http_status, f.model, f.max_tokens) == (category, recoverable, status, "m", 256)


def test_timeout_is_its_own_category_and_not_recoverable():
    f = classify(timeout=True, model="m", max_tokens=64, message="the request timed out")
    assert (f.category, f.recoverable, f.http_status) == ("timeout", False, None)


def test_messages_are_sanitized_and_length_limited():
    long = f"Invalid API Key {FAKE_KEY} Bearer abc.def api_key=supersecret " + "x " * 400
    f = classify(status=401, body=err(long), model="m", max_tokens=1)
    assert FAKE_KEY not in f.message and "supersecret" not in f.message and "abc.def" not in f.message
    assert len(f.message) <= MAX_MESSAGE + 1
    assert sanitize(None) == "" and sanitize("a\n\n  b") == "a b"


# ---------------------------------------------------------------- HTTP provider

def test_http_400_raises_classified_error_with_request_id_and_no_unchanged_retry():
    p, seen = groq((400, err("Unrecognized request argument supplied: foo", code="invalid_value"),
                    {"x-request-id": "req_123", "set-cookie": "secret"}))
    with pytest.raises(ProviderError) as ei:
        p.complete(LARGE, MSG, max_tokens=300, temperature=0.2)
    f = ei.value.failure
    assert len(seen) == 1                                       # a malformed request is never resent unchanged
    assert (f.category, f.http_status, f.error_code, f.request_id, f.model, f.max_tokens) == (
        "invalid_parameters", 400, "invalid_value", "req_123", LARGE, 300)
    dumped = f.model_dump_json()
    assert "secret" not in dumped and FAKE_KEY not in dumped and "Lyon" not in dumped  # no headers, no prompt


def test_http_unexplained_400_is_unknown():
    p, seen = groq((400, {"error": {"message": "Bad request", "type": "invalid_request_error"}}, None))
    with pytest.raises(ProviderError) as ei:
        p.complete(LARGE, MSG, max_tokens=300, temperature=0.2)
    assert ei.value.failure.category == "unknown" and not ei.value.failure.recoverable and len(seen) == 1


def test_http_rate_limit_still_retries_then_classifies(monkeypatch):
    monkeypatch.setattr("neuroroute.models.groq_provider.time.sleep", lambda s: None)
    p, seen = groq((429, err("Rate limit reached", code="rate_limit_exceeded"), {"retry-after": "0"}))
    with pytest.raises(ProviderError) as ei:
        p.complete(SMALL, MSG, max_tokens=64, temperature=0.2)
    assert len(seen) == 3 and ei.value.failure.category == "rate_limit"


def test_http_timeout_is_classified():
    p, _ = groq(httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError) as ei:
        p.complete(SMALL, MSG, max_tokens=64, temperature=0.2)
    assert ei.value.failure.category == "timeout"


def test_gateway_keeps_diagnostics_on_the_result():
    p, _ = groq((404, err("The model `openai/gpt-oss-120b` does not exist", code="model_not_found"), None))
    res = Gateway(p, S).generate("large", MSG, max_tokens=128)
    assert not res.ok and res.provider_error.category == "unsupported_model"
    assert res.provider_error.model == LARGE and res.provider_error.max_tokens == 128


# ---------------------------------------------------------------- executor recovery

class Scripted:
    """FIXTURE provider: per-model queues of replies (text) or exceptions."""

    def __init__(self, **by_model):
        self.by_model = {k: list(v) for k, v in by_model.items()}
        self.calls = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        q = self.by_model.get(model)
        if not q:
            raise AssertionError(f"unexpected call to {model}")
        item = q.pop(0)
        if isinstance(item, Exception):
            raise item
        return ProviderReply(item, 40, 12, "stop")


def gone(model):
    return ProviderError(classify(status=404, body=err(f"The model `{model}` does not exist", code="model_not_found"),
                                  model=model, max_tokens=256))


def plan_for(q, **pol):
    est = estimate(q)
    return est, plan_request(est, "auto", lambda t: S.tiers[t], Policies(**pol))


def model_steps(t):
    return [s for s in t.steps if s.step.kind == "model"]


def test_unavailable_model_gets_one_bounded_fallback():
    q = "Which river flows through Lyon?"
    est, plan = plan_for(q)
    first = plan.steps[[s.kind for s in plan.steps].index("model")].tier
    first_model = S.tiers[first].model
    other = {SMALL: ["The Rhône (and the Saône) flow through Lyon."],
             MEDIUM: ["The Rhône (and the Saône) flow through Lyon."],
             LARGE: ["The Rhône (and the Saône) flow through Lyon."]}
    other[first_model] = [gone(first_model)]
    prov = Scripted(**other)
    t = execute(Gateway(prov, S), q, plan, estimate=est)
    ms = model_steps(t)
    assert ms[0].status == "failed" and ms[0].provider_error.category == "unsupported_model"
    assert ms[1].status == "ok" and ms[1].model != first_model and ms[1].attempt == 0
    assert "provider fallback" in ms[1].trigger and "unsupported_model" in ms[1].trigger
    assert t.status == "complete" and t.escalations == 0
    assert len(prov.calls) == 2                      # exactly one extra call
    assert t.budget.model_calls_used == 2            # both calls charged to the same ledger


@pytest.mark.parametrize("failure", [
    classify(status=401, body=err("Invalid API Key", code="invalid_api_key")),
    classify(status=400, body=err("Request was flagged by content moderation", code="content_filter")),
    classify(status=400, body=err("Bad request")),
    classify(status=400, body=err("max_tokens must be less than or equal to 8192")),
    classify(timeout=True, message="the request timed out"),
])
def test_non_recoverable_failures_are_never_routed_around(failure):
    q = "Which river flows through Lyon?"
    est, plan = plan_for(q)
    first = plan.steps[[s.kind for s in plan.steps].index("model")].tier
    prov = Scripted(**{S.tiers[first].model: [ProviderError(failure)]})
    t = execute(Gateway(prov, S), q, plan, estimate=est)
    assert t.status == "failed" and t.stop_code == "step_failed" and len(prov.calls) == 1
    rec = model_steps(t)[0]
    assert rec.provider_error.category == failure.category and t.answer == ""


def test_fallback_respects_the_budget():
    q = "Which river flows through Lyon?"
    est, plan = plan_for(q)
    plan = plan.model_copy(update={"budget": plan.budget.model_copy(update={"max_model_calls": 1})})
    first = plan.steps[[s.kind for s in plan.steps].index("model")].tier
    prov = Scripted(**{S.tiers[first].model: [gone(S.tiers[first].model)]})
    t = execute(Gateway(prov, S), q, plan, estimate=est)
    assert t.status == "failed" and len(prov.calls) == 1
    assert "no fallback: the request budget has no call left" in model_steps(t)[0].error


def test_fallback_happens_at_most_once():
    q = "Which river flows through Lyon?"
    est, plan = plan_for(q)
    prov = Scripted(**{m: [gone(m)] for m in (SMALL, MEDIUM, LARGE)})
    t = execute(Gateway(prov, S), q, plan, estimate=est)
    assert t.status == "failed" and len(prov.calls) == 2
    assert all(s.provider_error.category == "unsupported_model" for s in model_steps(t))


def test_verifier_fallback_keeps_verification_with_a_distinct_model():
    q = "Is it safe to take ibuprofen with warfarin?"           # high risk: a mandatory verify step
    est, plan = plan_for(q)
    assert "verify" in [s.kind for s in plan.steps]
    drafter = S.tiers[plan.steps[[s.kind for s in plan.steps].index("model")].tier].model
    verdict = json.dumps({"verdict": "supported", "reason": "consistent with known interaction guidance"})
    draft = ("Combining ibuprofen with warfarin raises bleeding risk; do not combine them without a "
             "clinician's advice.")
    script = {m: [verdict] for m in (SMALL, MEDIUM, LARGE) if m != drafter}
    script[drafter] = [draft]
    # whichever model verifies first is unavailable; the other non-drafter model must take over
    prov = Scripted(**script)
    from neuroroute import confidence
    vtier, _ = confidence.choose_verifier(Gateway(prov, S), plan.steps[[s.kind for s in plan.steps].index("model")].tier)
    script[S.tiers[vtier].model] = [gone(S.tiers[vtier].model)]
    prov = Scripted(**script)
    t = execute(Gateway(prov, S), q, plan, estimate=est)
    vs = [s for s in t.steps if s.step.kind == "verify"]
    assert vs[0].status == "failed" and vs[0].provider_error.category == "unsupported_model"
    assert vs[1].status == "ok" and vs[1].model not in (drafter, S.tiers[vtier].model)
    assert "provider fallback" in vs[1].trigger
