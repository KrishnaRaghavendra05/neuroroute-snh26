"""HTTP tests for /ask, /tier, /health. Offline: the real Gateway with a recording
fixture provider; all usage and timings here are offline fixture measurements."""
import pytest
from fastapi.testclient import TestClient

from neuroroute import api
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

SETTINGS = Settings(groq_api_key="fixture")
DOUBLE_Q = "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"
SINGLE_Q = "According to the campus handbook, what is the total single-room dorm fee for three semesters?"
AMBIGUOUS_Q = "According to the campus handbook, what is the total dorm fee for three semesters?"


class RecordingProvider:
    def __init__(self, reply="[offline fixture reply]", fail=False):
        self.reply, self.fail = reply, fail
        self.calls = []  # (model, prompt)

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, messages[-1].content))
        if self.fail:
            raise ConnectionError("fixture provider down")
        reply = self.reply.pop(0) if isinstance(self.reply, list) else self.reply  # scripted replies
        return ProviderReply(reply, 120, 30)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(provider):
    """Override only the gateway; handler, estimator, router, executor, tools stay real."""
    gw = Gateway(provider, SETTINGS)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    return provider


def ask(client, query):
    r = client.post("/ask", json={"query": query})
    assert r.status_code == 200, r.text
    return r.json()


def steps(trace):
    return [(s["step"]["kind"], s["status"]) for s in trace["steps"]]


# ---- adaptive routes ------------------------------------------------------------------

def test_direct_fact_one_small_call(client):
    prov = use(RecordingProvider())
    t = ask(client, "Who painted the Mona Lisa?")
    assert steps(t) == [("model", "ok")]
    assert t["status"] == "complete" and t["answer"] == "[offline fixture reply]"
    assert t["estimate"]["level"] == "easy" and t["estimate"]["reasons"]
    assert t["plan"]["steps"][0]["tier"] == "small"
    (model, prompt), = prov.calls
    assert model == SETTINGS.tiers["small"].model and "Who painted the Mona Lisa?" in prompt
    m = t["steps"][0]
    assert (m["model"], m["input_tokens"], m["output_tokens"]) == (model, 120, 30)
    assert t["total_cost_usd"] == pytest.approx(m["cost_usd"]) and t["total_cost_usd"] > 0
    assert t["total_latency_ms"] >= 0


def test_arithmetic_result_reaches_provider(client):
    prov = use(RecordingProvider(reply="724024"))  # Day 5: a correct draft, so no regeneration
    t = ask(client, "What is 1847 * 392?")
    assert steps(t) == [("tool", "ok"), ("model", "ok")]
    assert t["steps"][0]["output"] == "1847 × 392 = 724024"
    assert "1847 × 392 = 724024" in prov.calls[0][1]


def test_central_acceptance_then_single_room_without_carryover(client):
    # Day 4: the draft must state the calculated total to be accepted.
    prov = use(RecordingProvider(reply=["The total is $4,350 [housing.md#dorm-fees].",
                                        "The total is $5,670 [housing.md#dorm-fees]."]))
    t = ask(client, DOUBLE_Q)
    assert steps(t) == [("retrieval", "ok"), ("tool", "ok"), ("model", "ok")]
    assert t["status"] == "complete" and t["assessment"]["decision"] == "accept"
    assert t["steps"][0]["source"] == "housing.md#dorm-fees"
    assert "$4,350" in t["steps"][1]["output"]
    prompt1 = prov.calls[0][1]
    assert DOUBLE_Q in prompt1 and "housing.md#dorm-fees" in prompt1 and "$1,450 × 3 = $4,350" in prompt1

    t2 = ask(client, SINGLE_Q)
    assert "$1,890 × 3 = $5,670" in t2["steps"][1]["output"]
    prompt2 = prov.calls[1][1]
    assert "$5,670" in prompt2 and "$4,350" not in prompt2 and DOUBLE_Q not in prompt2
    assert t2["id"] != t["id"] and len(prov.calls) == 2
    assert t2["status"] == "complete" and t2["answer"] == "The total is $5,670 [housing.md#dorm-fees]."


def test_missing_room_type_keeps_evidence_skips_model(client):
    prov = use(RecordingProvider())
    t = ask(client, AMBIGUOUS_Q)
    # The evidence lists several room types and the question names none: a clarification, never a guess.
    assert steps(t) == [("retrieval", "ok"), ("tool", "not_applicable"), ("model", "skipped")]
    assert (t["status"], t["stop_code"], t["answer"]) == ("needs_clarification", "needs_clarification", "")
    assert t["steps"][0]["source"] == "housing.md#dorm-fees" and "$1,450" in t["steps"][0]["output"]
    assert "specify the type" in t["steps"][1]["output"]
    c = t["clarification"]
    assert c["code"] == "ambiguous_calculation" and c["question"].startswith("The sources list ")
    assert "Which type do you mean?" in c["question"]
    assert prov.calls == []


def test_high_risk_runs_verifier_before_final_answer(client):
    # Day 4: the planned verify step now calls a second, distinct model.
    prov = use(RecordingProvider(reply=["draft: do not combine without advice",
                                        '{"verdict": "supported", "reason": "fixture verdict"}']))
    t = ask(client, "Is it safe to take ibuprofen with warfarin?")
    assert steps(t) == [("model", "ok"), ("verify", "ok")]
    assert t["status"] == "complete" and t["answer"] == "draft: do not combine without advice"
    assert t["confidence"] is not None and t["estimate"]["risk"] > 0
    (primary, _), (verifier, _) = prov.calls
    assert primary == SETTINGS.tiers["large"].model and verifier == SETTINGS.tiers["medium"].model


def test_provider_error_returns_failure_trace(client):
    prov = use(RecordingProvider(fail=True))
    t = ask(client, "Who painted the Mona Lisa?")
    assert steps(t) == [("model", "failed")]
    assert t["status"] == "failed" and t["answer"] == ""
    assert "fixture provider down" in t["steps"][0]["error"]
    assert t["steps"][0]["model"] == SETTINGS.tiers["small"].model
    assert len(prov.calls) == 1


# ---- input validation -----------------------------------------------------------------

@pytest.mark.parametrize(
    "body",
    [{}, {"query": ""}, {"query": "   \n"}, {"query": 42}, {"query": None}, {"query": ["x"]},
     {"query": "Who painted the Mona Lisa?", "tier": "large"}],
    ids=["missing", "empty", "blank", "int", "null", "list", "tier-override"],
)
def test_invalid_body_422_no_calls(client, body):
    prov = use(RecordingProvider())
    r = client.post("/ask", json=body)
    assert r.status_code == 422
    assert prov.calls == []


# ---- live gateway configuration --------------------------------------------------------

@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")  # .env cannot fill an already-set variable
    api._live_provider.cache_clear()
    yield
    api._live_provider.cache_clear()


def test_missing_key_health_ok_ask_503(client, no_key):
    assert client.get("/health").json() == {"ok": True}
    r = client.post("/ask", json={"query": "Who painted the Mona Lisa?"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]
    assert client.post("/tier", json={"query": "hi"}).status_code == 503


def test_missing_key_invalid_body_still_422(client, no_key):
    assert client.post("/ask", json={"query": " "}).status_code == 422


# ---- /tier regression -----------------------------------------------------------------

def test_tier_endpoint_unchanged(client):
    prov = use(RecordingProvider())
    r = client.post("/tier", json={"query": "hello", "tier": "large"})
    assert r.status_code == 200
    body = r.json()
    assert body["tier"] == "large" and body["model"] == SETTINGS.tiers["large"].model
    assert body["text"] == "[offline fixture reply]"
    assert prov.calls[0] == (SETTINGS.tiers["large"].model, "hello")
