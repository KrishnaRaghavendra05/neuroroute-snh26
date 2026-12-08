"""The two unresolved live development failures (2026-12-07 first pass, L01 and L22), reproduced offline with the
REAL GroqProvider behind an httpx.MockTransport (scripted fixture responses; no network, no key).

L01  first call (gpt-oss-20b, 128 tokens) cut off with no visible text; the 512-token same-model retry got HTTP 400
     tool_use_failed "Tool choice is none, but model called a tool": the MODEL emitted a native tool call although
     the request offered none. Now: classified model_tool_call (recoverable: one bounded fallback on another model
     when the budget has a call left), the prompt says no tools are available, and no request ever carries tools.
L22  first call and the 512-token retry both ended at the cap with no visible text: hidden reasoning used it all.
     Now: the provider's reasoning-token COUNT is recorded per step (the reasoning text never is).

    py -m pytest -q -p no:cacheprovider tests/test_live_failure_modes.py
"""
import json

import httpx

from neuroroute.config import Settings
from neuroroute.executor import SYSTEM_PROMPT
from neuroroute.models.groq_provider import GroqProvider
from neuroroute.models.provider_errors import classify
from test_knowledge_aware_scenarios import _api

FAKE_KEY = "gsk_" + "Z" * 40
SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
MERCURY = "What is the chemical symbol for mercury and its boiling point?"
SILVER = "What is the symbol for silver and who discovered it?"
TOOL_400 = {"error": {"message": "Tool choice is none, but model called a tool", "type": "invalid_request_error",
                      "code": "tool_use_failed"}}
SECRET_REASONING = "PRIVATE-CHAIN-OF-THOUGHT-should-never-be-stored"


def ok(content, prompt=160, completion=40, finish="stop", reasoning=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    msg = {"role": "assistant", "content": content, "reasoning": SECRET_REASONING}
    return 200, {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage}


def groq(route):
    """route(body, n) -> (status, json body). Records every request body."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        status, data = route(body, len(seen))
        return httpx.Response(status, json=data)

    p = GroqProvider(Settings(groq_api_key=FAKE_KEY), max_retries=2)
    p.client = httpx.Client(base_url="https://groq.invalid/openai/v1", transport=httpx.MockTransport(handler))
    return p, seen


def independent(body):
    return "Answer ONLY the numbered parts" in body["messages"][0]["content"] or \
        "from your own knowledge" in body["messages"][0]["content"]


def test_tool_use_failed_is_classified_as_a_recoverable_model_tool_call():
    f = classify(status=400, body=TOOL_400, model=SMALL, max_tokens=512)
    assert f.category == "model_tool_call" and f.recoverable
    # a genuinely invalid parameter is still not recoverable
    assert not classify(status=400, body={"error": {"message": "max_tokens must be less than 8192"}}).recoverable


def test_the_answer_prompt_offers_no_tools():
    assert "no tools or functions" in SYSTEM_PROMPT


def l01_route(body, n):
    if independent(body):
        return ok('{"answers": [{"answer": "356.7 degrees Celsius", "certain": true}]}', completion=117)
    if body["model"] == SMALL and body["max_tokens"] <= 128:
        return ok("", completion=128, finish="length", reasoning=128)       # cut off before any visible text
    if body["model"] == SMALL:
        return 400, TOOL_400                                               # the retry calls a native tool
    return ok("The symbol for mercury is Hg, and it boils at 356.7 degrees Celsius.")


def test_l01_replayed_with_the_live_budget_reports_the_classified_failure(monkeypatch):
    """The live sequence, exactly: 3 calls allowed, all used before the tool call; nothing is released and the
    trace names the cause (model_tool_call) and why no fallback ran."""
    prov, seen = groq(l01_route)
    t = _api(MERCURY, "reliable", prov, monkeypatch)
    failed = [s for s in t["steps"] if s.get("provider_error")]
    assert t["status"] != "complete" and failed
    assert failed[0]["provider_error"]["category"] == "model_tool_call"
    assert all("tools" not in b and "tool_choice" not in b for b in seen)   # native tools never enabled


def test_l01_tool_call_falls_back_to_another_model_when_the_budget_allows():
    """Same replies, one more call in the budget: the tool-calling model is not retried; another configured
    model answers, the answer is checked as usual and released."""
    from test_knowledge_aware_scenarios import run
    prov, seen = groq(l01_route)
    t, _ = run(MERCURY, prov=prov, budget_calls=4)
    models = [b["model"] for b in seen]
    assert models[:3] == [SMALL, LARGE, SMALL] and len(models) == 4 and models[3] != SMALL
    fallback = t.steps[-1]
    assert "provider fallback" in (fallback.trigger or "") and "model_tool_call" in fallback.trigger
    assert t.status == "complete" and "Hg" in t.answer and "356.7" in t.answer
    assert all("tools" not in b and "tool_choice" not in b for b in seen)


def test_l22_reasoning_tokens_are_recorded_and_reasoning_text_never_stored(monkeypatch):
    def route(body, n):
        if independent(body):
            return ok('{"answers": [{"answer": "No single discoverer; known since ancient times", "certain": true}]}')
        return ok("", completion=body["max_tokens"], finish="length", reasoning=body["max_tokens"])

    prov, seen = groq(route)
    t = _api(SILVER, "reliable", prov, monkeypatch)
    drafts = [s for s in t["steps"] if s["step"]["kind"] == "model" and s["status"] == "ok"]
    assert t["status"] != "complete" and drafts
    assert all(s["reasoning_tokens"] == s["output_tokens"] == s["max_tokens"] for s in drafts)
    assert SECRET_REASONING not in json.dumps(t)
