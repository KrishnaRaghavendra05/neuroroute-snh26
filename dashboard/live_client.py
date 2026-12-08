"""HTTP client for the dashboard's Live Ask page: one POST /ask to a running
NeuroRoute API. No Streamlit and no neuroroute imports: the backend owns routing,
the Groq key and inference; this module only sends the question and reports back.

    outcome = ask("Who painted the Mona Lisa?")   # exactly one POST, never retried
    if outcome.trace: ...                          # the serialized Trace (HTTP 200)
    else: print(outcome.message)                   # an actionable error

Settings (environment): NEUROROUTE_API_URL (default http://127.0.0.1:8000/ask)
and NEUROROUTE_ASK_TIMEOUT_S (default 300; a routed request may make several
model calls). Tests set TRANSPORT to an httpx.MockTransport.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

DEFAULT_URL = "http://127.0.0.1:8000/ask"
DEFAULT_TIMEOUT_S = 300.0
START_BACKEND = "py -m uvicorn neuroroute.api:app --host 127.0.0.1 --port 8000"
TRANSPORT: httpx.BaseTransport | None = None  # tests only; None = real network


def api_url() -> str:
    return os.environ.get("NEUROROUTE_API_URL") or DEFAULT_URL


def health(url: str | None = None, timeout: float = 1.5) -> bool:
    """Whether the NeuroRoute API at `url` (default api_url()) answers GET /health: a local liveness probe. It
    says nothing about the backend's Groq key, which never leaves the backend."""
    base = (url or api_url()).rsplit("/ask", 1)[0]
    try:
        with httpx.Client(timeout=timeout, transport=TRANSPORT) as client:
            return client.get(base + "/health").status_code == 200
    except httpx.HTTPError:
        return False


def timeout_s() -> float:
    try:
        return float(os.environ.get("NEUROROUTE_ASK_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    except ValueError:
        return DEFAULT_TIMEOUT_S


@dataclass(frozen=True)
class AskOutcome:
    """One submission's result. trace is set only for an HTTP 200 trace; otherwise
    kind/message explain the failure. elapsed_ms is the client's end-to-end time."""
    elapsed_ms: float
    trace: dict | None = None
    http_status: int | None = None
    kind: str = "ok"   # ok | unreachable | timeout | validation | missing_key | http_error | bad_response | transport
    message: str = ""


def _detail(resp: httpx.Response) -> str:
    """The API's error detail as text, without echoing submitted values."""
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        return resp.text[:300]
    if isinstance(detail, list):  # /ask validation errors: [{loc, type, msg}]
        parts = []
        for e in detail:
            if isinstance(e, dict):
                loc = ".".join(str(x) for x in e.get("loc", []) if x != "body")
                parts.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
        return "; ".join(parts) or "invalid request"
    return str(detail) if detail is not None else resp.text[:300]


ANSWER_LENGTHS = ("brief", "auto", "detailed")  # POST /ask answer_length values; the backend sizes each


def ask(query: str, answer_length: str = "auto", url: str | None = None, timeout: float | None = None,
        *, image: str | None = None, audio: str | None = None) -> AskOutcome:
    """POST {"query": query, "answer_length": answer_length} once, plus "image" / "audio" (a base64 data URL)
    when given. Never raises for network or HTTP problems. The attachment is sent in this one request body only:
    it is never logged, stored or put into a message."""
    url = url or api_url()
    timeout = timeout if timeout is not None else timeout_s()
    t0 = time.perf_counter()

    def done(**kw) -> AskOutcome:
        return AskOutcome(elapsed_ms=(time.perf_counter() - t0) * 1000, **kw)

    try:
        # A plain client makes one request: httpx does not retry unless asked to.
        with httpx.Client(timeout=timeout, transport=TRANSPORT) as client:
            body = {"query": query, "answer_length": answer_length}
            if image is not None:
                body["image"] = image
            if audio is not None:
                body["audio"] = audio
            resp = client.post(url, json=body)
    except httpx.TimeoutException:
        return done(kind="timeout", message=(
            f"No response from {url} within {timeout:g} s. The backend may still be working on this request "
            "(and may still make model calls); check the uvicorn window before asking again. "
            "Set NEUROROUTE_ASK_TIMEOUT_S to wait longer."))
    except httpx.ConnectError:
        return done(kind="unreachable", message=(
            f"Cannot reach the NeuroRoute API at {url}. Start it from the repo root in another "
            f"PowerShell window:  {START_BACKEND}  (or set NEUROROUTE_API_URL to where it runs)."))
    except httpx.HTTPError as e:
        return done(kind="transport", message=f"Request to {url} failed: {type(e).__name__}: {e}")

    status = resp.status_code
    if status == 200:
        try:
            trace = resp.json()
        except ValueError:
            trace = None
        if not isinstance(trace, dict) or not isinstance(trace.get("steps"), list):
            return done(http_status=status, kind="bad_response",
                        message=f"{url} answered HTTP 200 but not with a NeuroRoute trace. Is NEUROROUTE_API_URL "
                                "pointing at the /ask endpoint?")
        answer = trace.get("answer")
        if trace.get("status") == "complete" and not (isinstance(answer, str) and answer.strip()):
            # A released answer must exist. Withheld statuses (failed, budget_exhausted, ...) may have an empty one.
            return done(http_status=status, kind="bad_response",
                        message=f"{url} answered HTTP 200 with a trace marked complete but no released answer "
                                "(answer missing, null or blank). Nothing is shown as an answer; check the backend's "
                                "uvicorn window for errors.")
        return done(trace=trace, http_status=status)
    if status == 422:
        return done(http_status=status, kind="validation",
                    message=f"The API rejected the request (HTTP 422): {_detail(resp)}. "
                            + ("Check the attachment, or edit the question, and try again."
                               if image is not None or audio is not None else "Edit the question and try again."))
    if status == 503:
        return done(http_status=status, kind="missing_key", message=(
            f"This question needs a model call, and the backend has no Groq API key (HTTP 503): {_detail(resp)} "
            "The key stays in the backend: add GROQ_API_KEY to the .env file beside requirements.txt, then restart "
            "uvicorn. Requests the backend completes locally (Reliable and Scoped profiles) work without a key."))
    return done(http_status=status, kind="http_error",
                message=f"The API answered HTTP {status}: {_detail(resp)}")
