"""Keyless local operation: POST /ask with NO API key, no .env value and the network blocked.

Requests that the Reliable and Scoped profiles complete deterministically (no model call) must answer; the live
provider is created only when a model call is genuinely needed, and then the request gets the informative 503
missing-key error. Nothing here uses a dependency override: this is the real live gateway path."""
from __future__ import annotations

import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import media_factory as mf  # noqa: E402
from launch import PROFILES  # noqa: E402

from neuroroute import api  # noqa: E402
from neuroroute.api import MISSING_KEY, app  # noqa: E402

R, B = (255, 0, 0, 255), (0, 0, 255, 255)


@pytest.fixture
def keyless(monkeypatch):
    """No key (an empty value: python-dotenv never overrides a set variable), the network refused."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    app.dependency_overrides.clear()

    real_connect = socket.socket.connect

    def refuse(sock, address):     # the in-process event loop's own loopback socket pair is allowed
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost"):
            return real_connect(sock, address)
        raise AssertionError(f"network access attempted: {address!r}")

    def refuse_dns(*a, **k):
        raise AssertionError("DNS lookup attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_dns)
    api._live_provider.cache_clear()
    client = TestClient(app)

    def ask(body, profile):
        for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY",
                  "NR_COMPLETION_POLICY"):
            monkeypatch.delenv(k, raising=False)
        for k, v in PROFILES[profile].items():
            monkeypatch.setenv(k, v)
        return client.post("/ask", json=body)
    yield ask
    api._live_provider.cache_clear()


DETERMINISTIC = [
    ({"query": "What is 17 * 23?"}, "391"),
    ({"query": "How many integers from 21 to 35 inclusive are divisible by 7?"}, "3"),
    ({"query": "Which element has the symbol Fe?"}, "Iron"),
    ({"query": "How many meters are in 3 feet?"}, "0.9144"),
    ({"query": "Does red or blue cover more of this image?", "image": mf.b64(mf.png_bytes([R, R, R, B]))}, "red"),
    ({"query": "Which half of this recording is louder?",
      "audio": mf.b64(mf.wav_bytes(mf.halves(3000, 300)), "audio")}, "first"),
]


@pytest.mark.parametrize("profile", ["reliable", "scoped", "scoped_checked"])
@pytest.mark.parametrize("body,expect", DETERMINISTIC, ids=["arithmetic", "range", "element", "unit", "png", "wav"])
def test_deterministic_requests_answer_without_a_key(keyless, profile, body, expect):
    r = keyless(body, profile)
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["status"] == "complete" and expect.lower() in t["answer"].lower()
    assert t["budget"]["model_calls_used"] == 0 and t["total_cost_usd"] == 0
    assert t["completion"] is not None                           # recorded as a local, deterministic completion
    assert not [s for s in t["steps"] if s["step"]["kind"] in ("model", "verify") and s["status"] == "ok"]
    assert api._live_provider.cache_info().currsize == 0         # no live provider was ever created


@pytest.mark.parametrize("profile", ["reliable", "scoped"])
def test_clarification_answers_without_a_key(keyless, profile):
    r = keyless({"query": "Can you compare these?"}, profile)
    assert r.status_code == 200 and r.json()["status"] == "needs_clarification"


@pytest.mark.parametrize("profile", ["reliable", "scoped", "standard"])
def test_a_model_dependent_request_gets_the_missing_key_error(keyless, profile):
    r = keyless({"query": "Who painted the Mona Lisa?"}, profile)
    assert r.status_code == 503 and r.json()["detail"] == MISSING_KEY


def test_standard_profile_arithmetic_still_needs_a_model(keyless):
    """Standard has no deterministic completion: its drafts are model calls, so no key means 503 (unchanged)."""
    assert keyless({"query": "What is 17 * 23?"}, "standard").status_code == 503


def test_invalid_input_is_still_422_without_a_key(keyless):
    assert keyless({"query": " "}, "reliable").status_code == 422
    assert keyless({"query": "Does red or blue cover more?", "image": "not-base64!"}, "reliable").status_code == 422


def test_tier_endpoint_without_a_key_is_503(keyless):
    assert TestClient(app).post("/tier", json={"query": "hi"}).status_code == 503


def test_keyless_requests_are_isolated_under_concurrency(keyless):
    """Mixed deterministic and model-dependent requests at once: each gets its own outcome."""
    bodies = [(DETERMINISTIC[i % 6][0], 200) if i % 3 else ({"query": f"Who wrote book number {i}?"}, 503)
              for i in range(18)]
    with ThreadPoolExecutor(6) as ex:
        codes = list(ex.map(lambda b: keyless(b[0], "reliable").status_code, bodies))
    assert codes == [c for _, c in bodies]


def test_a_live_provider_is_created_once_and_only_on_a_model_call(monkeypatch):
    """With a key, the provider is built lazily on the first model call and then reused."""
    from neuroroute.models import gateway
    built = []

    class Fake:
        def __init__(self, settings):
            built.append(settings)

        def complete(self, model, messages, *, max_tokens, temperature):
            return gateway.ProviderReply("ok", 1, 1, finish_reason="stop")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(api, "_provider_class", lambda: Fake)
    api._live_provider.cache_clear()
    gw = api.live_gateway()
    assert built == []                                     # not at gateway creation
    gw.generate("small", "hi")
    api.live_gateway().generate("small", "hi")
    assert len(built) == 1
    api._live_provider.cache_clear()


def test_dashboard_explains_local_operation_and_when_a_key_is_needed(monkeypatch):
    import httpx
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_client
    monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(
        lambda req: httpx.Response(503, json={"detail": MISSING_KEY})))
    res = live_client.ask("Who painted the Mona Lisa?")
    assert res.kind == "missing_key" and "needs a model call" in res.message and "without a key" in res.message
    page = (Path(__file__).resolve().parent.parent / "dashboard" / "live_ask.py").read_text(encoding="utf-8")
    assert "completed locally with no model call" in page and "without an API key" in page
