"""Live Ask dashboard page: request discipline and rendering, fully offline.

Every HTTP request from the page goes through a recording httpx.MockTransport;
nothing reaches the network. Traces are hand-written FIXTURE responses, plus one
integration path where the mock forwards the page's POST into the real FastAPI
/ask endpoint backed by the offline fixture provider (real response shape)."""
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from neuroroute.api import MISSING_KEY
from strip_helpers import metric_strip

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
from live_view import md  # noqa: E402
import live_client  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")
Q1 = "What is the capital of Japan? Reply in one sentence."
Q2 = "What is 2359 * 47?"


def step(kind, status="ok", **kw):
    return {"step": {"kind": kind, "tier": kw.pop("tier", None), "tool": kw.pop("tool", None)},
            "status": status, "latency_ms": kw.pop("latency_ms", 250.0), **kw}


def trace(**kw):
    """A FIXTURE trace in the serialized /ask shape."""
    base = {"query": Q1, "status": "complete", "answer": "Tokyo is the capital of Japan.", "draft": "",
            "stop_code": "accepted", "stop_reason": None, "escalations": 0, "total_latency_ms": 250.0,
            "total_cost_usd": 0.0000413, "priced_cost_usd": 0.0000413, "unpriced_models": [],
            "usage_unavailable_models": [],
            "assessment": {"decision": "accept", "score": 0.5, "threshold": 0.5,
                           "reasons": ["no independent evidence for this answer; accepted on a single call"]},
            "budget": {"limits": {"max_model_calls": 2, "max_tokens_per_call": 128, "max_output_tokens": 256},
                       "model_calls_used": 1, "output_tokens_charged": 59, "output_tokens_reported": 59},
            "steps": [step("model", tier="small", model="openai/gpt-oss-20b", attempt=0,
                           output="Tokyo is the capital of Japan.",
                           assessment={"decision": "accept", "score": 0.5, "threshold": 0.5, "reasons": []})]}
    base.update(kw)
    return base


class Recorder:
    """Recording mock transport. Each request pops the next scripted response."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, str(request.url), json.loads(request.content)))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def http(monkeypatch):
    def install(*responses):
        rec = Recorder(*responses)
        monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(rec))
        return rec
    monkeypatch.delenv("NEUROROUTE_API_URL", raising=False)
    monkeypatch.delenv("NEUROROUTE_ASK_TIMEOUT_S", raising=False)
    return install


def ok(t):
    return httpx.Response(200, json=t)


def page():
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not at.exception
    return at


def submit(at, text):
    at.text_area(key="question").input(text)
    at.button[0].click()  # the form's "Ask NeuroRoute" submit button
    at.run()
    assert not at.exception
    return at


def metrics(at):
    return metric_strip(at)


def page_text(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [s.value for s in at.success]
                    + [e.value for e in at.error] + [c.value for c in at.code])


# ---- request discipline ------------------------------------------------------------------------------

def test_opening_typing_and_rerendering_make_no_requests(http):
    rec = http()
    at = page()
    assert at.button[0].label == "Ask NeuroRoute" and "Nothing is sent until you do" in at.info[0].value
    at.text_area(key="question").input(Q1).run()   # typing inside the form: no submission
    at.run()
    assert rec.requests == [] and not at.success and not at.error


def test_one_submit_sends_one_post_and_reruns_do_not_repeat_it(http):
    rec = http(ok(trace()))
    at = submit(page(), Q1)
    assert rec.requests == [("POST", "http://127.0.0.1:8000/ask", {"query": Q1, "answer_length": "auto"})]
    at.run()
    at.text_area(key="question").input("an edited question, not submitted").run()
    assert len(rec.requests) == 1
    assert at.success[0].value == "**Answer:** Tokyo is the capital of Japan."
    assert at.markdown[0].value == f"**Question:** {Q1}"  # still labelled with the question that produced it


def test_blank_submission_sends_nothing(http):
    rec = http()
    at = submit(page(), "   \n ")
    assert rec.requests == [] and at.warning[0].value == "Type a question first. Nothing was sent."


def test_api_url_comes_from_environment(http, monkeypatch):
    monkeypatch.setenv("NEUROROUTE_API_URL", "http://127.0.0.1:9001/ask")
    rec = http(ok(trace()))
    submit(page(), Q1)
    assert rec.requests[0][1] == "http://127.0.0.1:9001/ask"


def test_client_makes_one_attempt_on_a_connect_error(http):
    rec = http(httpx.ConnectError("refused"))
    out = live_client.ask(Q1)
    assert len(rec.requests) == 1 and out.kind == "unreachable"  # no automatic retry


# ---- what the page shows -------------------------------------------------------------------------------

def test_successful_answer_with_steps_confidence_budget_and_time(http):
    http(ok(trace()))
    at = submit(page(), Q1)
    m = metrics(at)
    assert m["Model calls (used / allowed)"] == "1 / 2" and m["Tier escalations"] == "0"
    assert m["Same-model retries"] == "0" and m["Verification calls"] == "0"
    assert m["Estimated cost"] == "$0.0000413"
    assert m["Request time (client, end to end)"].endswith(" ms")
    text = page_text(at)
    assert "**Decision:** `accept` (heuristic score 0.5 vs threshold 0.5; an evidence score, not a probability)" in text
    assert "Sum of step times (trace.total_latency_ms): 250 ms" in text
    table = at.table[0].value
    assert list(table["model"]) == ["openai/gpt-oss-20b"] and list(table["tier or tool"]) == ["small"]
    assert table["detail"].iloc[0] == "released answer: Tokyo is the capital of Japan."


def test_escalation_labels_the_rejected_draft(http):
    t = trace(escalations=1, answer="The answer is 110873.", budget={
        "limits": {"max_model_calls": 2, "max_output_tokens": 256}, "model_calls_used": 2,
        "output_tokens_charged": 8}, steps=[
        step("tool", tool="calculator", output="2359 Ã— 47 = 110873"),
        step("model", tier="small", model="openai/gpt-oss-20b", attempt=0, output="The answer is 110874.",
             assessment={"decision": "escalate", "score": 0.1, "threshold": 0.5, "reasons": ["arithmetic mismatch"]}),
        step("model", tier="medium", model="qwen/qwen3.8-27b", attempt=1, output="The answer is 110873.",
             trigger="attempt 0 rejected", assessment={"decision": "accept", "score": 0.8, "threshold": 0.5,
                                                       "reasons": []})])
    http(ok(t))
    at = submit(page(), Q2)
    table = at.table[0].value
    assert list(table["step"]) == ["Run tool", "Model answer", "Model answer"]
    assert list(table["tier or tool"]) == ["calculator", "small", "medium"]
    assert list(table["detail"])[1:] == ["rejected draft (not released): The answer is 110874.",
                                         "released answer: The answer is 110873."]
    m = metrics(at)
    assert m["Model calls (used / allowed)"] == "2 / 2" and m["Tier escalations"] == "1"
    assert m["Same-model retries"] == "0" and m["Verification calls"] == "0"


def test_withheld_trace_shows_status_reason_and_labelled_draft(http):
    t = trace(status="budget_exhausted", answer="", stop_code="budget_exhausted",
              stop_reason="regeneration blocked: model-call limit reached (2/2 calls used)",
              draft="The answer is 110874.", escalations=1,
              assessment={"decision": "escalate", "score": 0.1, "threshold": 0.5, "reasons": ["arithmetic mismatch"]},
              steps=[step("model", tier="small", model="openai/gpt-oss-20b", attempt=0, output="The answer is 110874.",
                          assessment={"decision": "escalate", "score": 0.1, "threshold": 0.5, "reasons": []})])
    http(ok(t))
    at = submit(page(), Q2)
    assert not at.success  # HTTP 200, but nothing was released
    # a draft existed but was held back: a warning, distinct from both an answer and a failure
    assert not at.error
    assert at.warning[0].value.startswith("**Answer withheld.**")
    assert "Terminal status `budget_exhausted`, stop code `budget_exhausted`." in " ".join(m.value for e in at.expander if e.label == "Diagnostic details" for m in e.markdown)
    text = page_text(at)
    assert "**Why:** regeneration blocked: model-call limit reached (2/2 calls used)" in text
    assert "**Withheld draft (not released):**" in text and at.code[0].value == "The answer is 110874."
    assert at.table[0].value["detail"].iloc[0] == "rejected draft (not released): The answer is 110874."
    assert "**Decision:** `escalate`" in text


def test_failed_trace_without_a_draft(http):
    http(ok(trace(status="failed", answer="", stop_code="step_failed", assessment=None,
                  stop_reason="model step failed: RuntimeError: TimeoutError: read timed out",
                  total_cost_usd=None, priced_cost_usd=0.0, usage_unavailable_models=["openai/gpt-oss-20b"],
                  steps=[step("model", status="failed", tier="small", model="openai/gpt-oss-20b", attempt=0,
                              error="RuntimeError: TimeoutError: read timed out")])))
    at = submit(page(), Q1)
    text = page_text(at)
    assert at.error[0].value.startswith("**No answer released.**")
    assert "Terminal status `failed`, stop code `step_failed`" in " ".join(m.value for e in at.expander if e.label == "Diagnostic details" for m in e.markdown)
    assert "**Why:** model step failed: RuntimeError: TimeoutError: read timed out" in text
    assert "No confidence decision was recorded" in text and not at.code
    assert at.table[0].value["detail"].iloc[0] == ("call did not produce a draft: "
                                                   "RuntimeError: TimeoutError: read timed out")


@pytest.mark.parametrize("gaps, expected", [
    ({"usage_unavailable_models": ["openai/gpt-oss-20b"]},
     "missing usage: openai/gpt-oss-20b (the provider did not supply all token counts needed to estimate the cost)"),
    ({"unpriced_models": ["example/custom-model"]}, "missing rates: example/custom-model (no configured price)"),
])
def test_incomplete_cost_shows_subtotal_and_reason(http, gaps, expected):
    http(ok(trace(total_cost_usd=None, priced_cost_usd=0.00002, **gaps)))
    at = submit(page(), Q1)
    assert metrics(at)["Estimated cost"] == "Estimate incomplete"
    assert f"Known-cost subtotal $0.00002; {expected}." in page_text(at)
    assert "$0" not in metrics(at)["Estimated cost"]


def test_numeric_zero_cost_shows_as_zero_dollars(http):
    http(ok(trace(total_cost_usd=0.0, priced_cost_usd=0.0)))
    assert metrics(submit(page(), Q1))["Estimated cost"] == "$0"


# ---- errors ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("response, kind, phrases", [
    (httpx.ConnectError("connection refused"), "unreachable",
     ["Cannot reach the NeuroRoute API at http://127.0.0.1:8000/ask",
      "py -m uvicorn neuroroute.api:app --host 127.0.0.1 --port 8000"]),
    (httpx.ReadTimeout("timed out"), "timeout", ["No response from http://127.0.0.1:8000/ask within 300 s",
                                                 "may still be working", "NEUROROUTE_ASK_TIMEOUT_S"]),
    (httpx.Response(422, json={"detail": [{"loc": ["body", "query"], "type": "value_error",
                                           "msg": "Value error, query must not be blank"}]}), "validation",
     ["HTTP 422", "query: Value error, query must not be blank", "Edit the question"]),
    (httpx.Response(503, json={"detail": MISSING_KEY}), "missing_key",
     ["no Groq API key (HTTP 503)", "GROQ_API_KEY", "restart uvicorn"]),
    (httpx.Response(500, text="Internal Server Error"), "http_error", ["HTTP 500"]),
    (httpx.Response(200, json={"hello": "world"}), "bad_response", ["not with a NeuroRoute trace"]),
], ids=["backend-stopped", "timeout", "422", "503-missing-key", "500", "not-a-trace"])
def test_errors_show_actionable_messages(http, response, kind, phrases):
    rec = http(response)
    at = submit(page(), Q1)
    assert len(rec.requests) == 1 and not at.success and not metrics(at)
    message = at.error[0].value
    assert all(p in message for p in phrases), message
    rec2 = http(response)  # the client alone: same classification, one attempt, no retry
    assert live_client.ask(Q1).kind == kind and len(rec2.requests) == 1


def test_failed_second_submission_never_shows_the_first_answer(http):
    rec = http(ok(trace()), httpx.ConnectError("connection refused"))
    at = submit(page(), Q1)
    assert at.success[0].value == "**Answer:** Tokyo is the capital of Japan."
    at = submit(at, Q2)
    assert len(rec.requests) == 2 and rec.requests[1][2] == {"query": Q2, "answer_length": "auto"}
    assert not at.success and not metrics(at) and not at.table
    assert at.markdown[0].value == f"**Question:** {md(Q2)}"
    assert "Cannot reach the NeuroRoute API" in at.error[0].value
    assert "Tokyo" not in page_text(at)


def assert_nothing_from_before(at):
    assert not at.success and not metrics(at) and not at.table and not at.code
    assert "Tokyo" not in page_text(at) and "**Question:**" not in page_text(at)


def test_blank_submission_after_a_success_clears_the_old_answer(http):
    rec = http(ok(trace()), ok(trace(answer="Paris is the capital of France.")))
    at = submit(page(), Q1)
    assert at.success[0].value == "**Answer:** Tokyo is the capital of Japan." and len(metrics(at)) == 10
    at = submit(at, "  \n\t ")
    assert len(rec.requests) == 1  # blank: nothing sent
    assert [w.value for w in at.warning] == ["Type a question first. Nothing was sent."]
    assert_nothing_from_before(at) and not at.markdown
    at.run()  # an ordinary rerun does not bring the cleared answer back
    assert len(rec.requests) == 1 and not at.warning and "Nothing is sent until you do" in at.info[0].value
    assert_nothing_from_before(at)
    at = submit(at, "What is the capital of France?")  # the page still works afterwards
    assert len(rec.requests) == 2 and at.success[0].value == "**Answer:** Paris is the capital of France."


MALFORMED_COMPLETE = {
    "minimal body": {"status": "complete", "steps": []},
    "answer missing": {k: v for k, v in trace().items() if k != "answer"},
    "answer null": trace(answer=None),
    "answer empty": trace(answer=""),
    "answer whitespace": trace(answer="  \n\t "),
    "answer not a string": trace(answer=42),
}


@pytest.mark.parametrize("body", MALFORMED_COMPLETE.values(), ids=MALFORMED_COMPLETE.keys())
def test_complete_trace_without_a_released_answer_is_a_bad_response(http, body):
    rec = http(ok(trace()), ok(body))
    at = submit(page(), Q1)
    assert at.success  # control: the first answer was shown
    at = submit(at, Q2)
    assert len(rec.requests) == 2 and rec.requests[1][2] == {"query": Q2, "answer_length": "auto"}
    assert at.markdown[0].value == f"**Question:** {md(Q2)}" and len(at.markdown) == 2
    assert not at.success and not metrics(at) and not at.table and "Tokyo" not in page_text(at)
    assert "trace marked complete but no released answer" in at.error[0].value
    assert "did not return a usable trace" in page_text(at)
    rec2 = http(ok(body))
    out = live_client.ask(Q2)
    assert out.kind == "bad_response" and out.trace is None and len(rec2.requests) == 1


@pytest.mark.parametrize("status, stop_code, reason", [
    ("budget_exhausted", "budget_exhausted", "regeneration blocked: model-call limit reached (2/2 calls used)"),
    ("failed", "step_failed", "model step failed: RuntimeError: TimeoutError: read timed out"),
])
@pytest.mark.parametrize("answer", ["", None, "missing"], ids=["empty", "null", "missing"])
def test_withheld_trace_with_no_answer_is_still_shown(http, status, stop_code, reason, answer):
    body = trace(status=status, stop_code=stop_code, stop_reason=reason, answer=answer)
    if answer == "missing":
        del body["answer"]
    rec = http(ok(body))
    at = submit(page(), Q2)
    assert len(rec.requests) == 1 and not at.success
    assert at.error[0].value.startswith("**No answer released.**")
    assert f"Terminal status `{status}`, stop code `{stop_code}`." in " ".join(m.value for e in at.expander if e.label == "Diagnostic details" for m in e.markdown)
    assert f"**Why:** {reason}" in page_text(at)
    assert "no released answer" not in page_text(at) and len(metrics(at)) == 10 and at.table


# ---- integration: a real /ask response (fixture provider) ------------------------------------------------

@pytest.fixture
def real_api(monkeypatch):
    """Forward the page's POST into the real FastAPI app; the model is the offline fixture."""
    from neuroroute.api import app, get_gateway_provider
    from neuroroute.config import Settings
    from neuroroute.fixtures import OfflineFixtureProvider
    from neuroroute.models.gateway import Gateway

    settings = Settings(groq_api_key="offline-fixture")
    provider = OfflineFixtureProvider(settings)
    gw = Gateway(provider, settings)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    api = TestClient(app)
    forwarded = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        forwarded.append(body)
        r = api.post("/ask", json=body)
        return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})

    monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(handler))
    yield forwarded, provider
    app.dependency_overrides.clear()


def test_integration_with_a_real_ask_response(real_api):
    forwarded, provider = real_api
    at = submit(page(), Q2)
    assert forwarded == [{"query": Q2, "answer_length": "auto"}] and len(provider.calls) == 2  # small draft + medium regeneration
    assert at.success[0].value == "**Answer:** The answer is 110873."
    table = at.table[0].value
    assert list(table["tier or tool"]) == ["calculator", "small", "medium"]
    assert list(table["model"]) == ["", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    assert table["detail"].iloc[1].startswith("rejected draft (not released): The answer is 110874.")
    assert table["detail"].iloc[2] == "released answer: The answer is 110873."
    m = metrics(at)
    assert m["Model calls (used / allowed)"] == "2 / 2" and m["Tier escalations"] == "1"
    assert m["Same-model retries"] == "0" and m["Verification calls"] == "0"
    assert "**Evidence:** Supported by tool evidence" in page_text(at)
    assert m["Estimated cost"].startswith("$") and m["Estimated cost"] != "$0"
    text = page_text(at)
    assert "**Decision:** `accept` (heuristic score" in text and "Sum of step times (trace.total_latency_ms):" in text
    at.run()
    assert len(forwarded) == 1  # rerun: no second request


def test_client_formats_the_real_apis_422(real_api):
    forwarded, provider = real_api
    # The page never sends a blank query, so drive the client directly to get a genuine 422 body from /ask.
    out = live_client.ask(" ")
    assert out.kind == "validation" and out.http_status == 422
    assert "query: Value error, query must not be blank" in out.message
    assert forwarded == [{"query": " ", "answer_length": "auto"}] and provider.calls == []


def test_live_ask_never_imports_inference_code_or_reads_the_key():
    for name in ("live_client.py", "live_view.py", "pages/2_Live_Ask.py"):
        src = (ROOT / "dashboard" / name).read_text(encoding="utf-8")
        imports = [l.strip() for l in src.splitlines() if l.strip().startswith(("import ", "from "))]
        assert not [l for l in imports if "neuroroute" in l or "groq" in l.lower() or "dotenv" in l], imports
        assert "GROQ_API_KEY\")" not in src and "getenv(\"GROQ" not in src and ".env\"" not in src
