"""Answer-length control (brief | auto | detailed) through the public entry points.

POST /ask with a RECORDING FIXTURE provider: every reply, token count and finish
reason here is fixture data; what is real is the estimator, router, budget ledger,
executor, confidence check and the max_tokens actually sent to the provider. The
Live Ask page is driven with Streamlit AppTest; its one POST is forwarded into the
real /ask app in-process. No request leaves the process."""
import base64
import importlib.util
import io
import json
import struct
import sys
import wave
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.executor import LENGTH_INSTRUCTIONS, SYSTEM_PROMPT
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.tools.retrieval import LocalRetriever

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import live_client  # noqa: E402

if "benchmark" in sys.modules:
    bm = sys.modules["benchmark"]
else:
    _spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
    bm = importlib.util.module_from_spec(_spec)
    sys.modules["benchmark"] = bm
    _spec.loader.exec_module(bm)

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
HANUMAN = "Why did Hanuman meet Yamraj?"
SUM = "What is 500 + 456?"
RISKY = "Is it safe to take ibuprofen with warfarin?"
AUDIO_Q = "Which half of this recording is louder, the first or the second?"
STORY = ("Fixture story. In the tale as it is usually told, Hanuman confronts Yamraj over a life the god of death "
         "came to claim.\n\nA second paragraph develops the encounter.\n\nA third paragraph gives its meaning.")
CUT = "In the tale as it is usually told, Hanuman went to Yamraj because"
SUPPORTED = '{"verdict": "supported", "reason": "fixture: matches the known interaction"}'


class Recorder:
    """FIXTURE provider. Replies come from a script of (text, output_tokens | None=cap, finish);
    with no script left it answers the calculator, the audio verdict, or the story."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        system, prompt = messages[0].content, messages[-1].content
        self.calls.append({"model": model, "max_tokens": max_tokens, "system": system, "prompt": prompt})
        if self.script:
            text, out, finish = self.script.pop(0)
            return ProviderReply(text, 120, max_tokens if out is None else out, finish_reason=finish)
        if "result: second" in prompt:
            return ProviderReply("Louder half: second.", 120, 8, finish_reason="stop")
        if "= 956" in prompt:
            return ProviderReply("500 + 456 = 956.", 120, 9, finish_reason="stop")
        return ProviderReply(STORY, 120, 400, finish_reason="stop")


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, body, *script):
    prov = Recorder(*script)
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
    r = client.post("/ask", json=body)
    return r, prov


def wav_b64(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---- the user's question: the cap actually sent to the model ------------------------------------

@pytest.mark.parametrize("mode, cap, total", [("brief", 128, 256), ("auto", 512, 1024), ("detailed", 2048, 4096)])
def test_explanatory_question_cap_per_mode(client, mode, cap, total):
    r, prov = ask(client, {"query": HANUMAN, "answer_length": mode})
    t = r.json()
    assert r.status_code == 200 and t["status"] == "complete"
    assert [c["max_tokens"] for c in prov.calls] == [cap] and prov.calls[0]["model"] == SMALL  # tier unchanged
    assert t["plan"]["answer_length"] == mode
    assert t["plan"]["budget"] == {"max_model_calls": 2, "max_tokens_per_call": cap, "max_output_tokens": total,
                                   "max_tokens_per_verify_call": None, "max_tokens_per_truncation_retry": None}
    assert [s["kind"] for s in t["plan"]["steps"]] == ["model"]  # detail adds no tools
    assert t["estimate"]["long_form"] == "Why" and t["estimate"]["level"] == "easy"
    system = prov.calls[0]["system"]
    # auto adds no length instruction (changed 2026-12-07: the prompt now ends with the no-tools sentence)
    assert (LENGTH_INSTRUCTIONS[mode] in system) if mode != "auto" else (system == SYSTEM_PROMPT)


def test_detailed_retry_after_a_full_length_cut_off_gets_the_same_cap(client):
    r, prov = ask(client, {"query": HANUMAN, "answer_length": "detailed"},
                  (CUT, None, "length"),     # first attempt: all 2,048 tokens, cut off
                  (STORY, 1500, "stop"))     # second attempt: complete
    t = r.json()
    assert [(c["model"], c["max_tokens"]) for c in prov.calls] == [(SMALL, 2048), (MEDIUM, 2048)]
    assert t["status"] == "complete" and t["answer"] == STORY and t["escalations"] == 1
    first, second = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert (first["output"], first["output_tokens"], first["finish_reason"]) == (CUT, 2048, "length")
    assert first["assessment"]["decision"] == "escalate" and "cut off" in first["assessment"]["reasons"][0]
    assert second["trigger"].startswith("attempt 0 (small, openai/gpt-oss-20b) rejected: incomplete draft")
    assert all(LENGTH_INSTRUCTIONS["detailed"] in c["system"] for c in prov.calls)  # retry keeps the preference
    assert CUT in prov.calls[1]["prompt"]  # the cut-off draft is shown to correct, never released
    b = t["budget"]
    assert b["model_calls_used"] == 2 and b["output_tokens_charged"] == 2048 + 1500 <= 4096


def test_detailed_double_cut_off_stays_within_4096(client):
    r, prov = ask(client, {"query": HANUMAN, "answer_length": "detailed"}, (CUT, None, "length"), (CUT, None, "length"))
    t = r.json()
    assert [c["max_tokens"] for c in prov.calls] == [2048, 2048]
    assert t["status"] == "budget_exhausted" and t["answer"] == ""
    assert t["budget"]["output_tokens_charged"] == 4096 == t["budget"]["limits"]["max_output_tokens"]


# ---- controls ------------------------------------------------------------------------------------

def test_short_calculation_keeps_its_economical_auto_budget(client):
    r, prov = ask(client, {"query": SUM})
    t = r.json()
    assert t["answer"] == "500 + 456 = 956." and [c["max_tokens"] for c in prov.calls] == [128]
    assert t["plan"]["budget"]["max_tokens_per_call"] == 128 and t["plan"]["budget"]["max_output_tokens"] == 256
    assert t["estimate"]["long_form"] is None


def test_detailed_never_changes_the_tier_or_tools(client):
    plans = {}
    for mode in ("brief", "auto", "detailed"):
        r, prov = ask(client, {"query": SUM, "answer_length": mode})
        plans[mode] = r.json()["plan"]
        assert prov.calls[0]["model"] == SMALL
    assert plans["brief"]["steps"] == plans["auto"]["steps"] == plans["detailed"]["steps"]
    assert [s["kind"] for s in plans["detailed"]["steps"]] == ["tool", "model"]
    assert plans["detailed"]["budget"]["max_tokens_per_call"] == 2048


def test_omitted_mode_is_auto(client):
    omitted, _ = ask(client, {"query": HANUMAN})
    explicit, _ = ask(client, {"query": HANUMAN, "answer_length": "auto"})
    assert omitted.json()["plan"]["answer_length"] == "auto"
    assert omitted.json()["plan"]["budget"] == explicit.json()["plan"]["budget"]


@pytest.mark.parametrize("bad", ["Detailed", "long", "", None, 5, ["brief"]])
def test_invalid_mode_is_422_before_any_model_call(client, bad):
    r, prov = ask(client, {"query": HANUMAN, "answer_length": bad})
    assert r.status_code == 422 and prov.calls == []
    assert [e["loc"] for e in r.json()["detail"]] == [["body", "answer_length"]]


@pytest.mark.parametrize("mode, cap", [("auto", 128), ("detailed", 2048)])
def test_audio_answer_format_wins_over_length(client, mode, cap):
    r, prov = ask(client, {"query": AUDIO_Q, "audio": wav_b64([100, -100] * 4 + [3000, -3000] * 4),
                           "answer_length": mode})
    t = r.json()
    assert r.status_code == 200 and t["status"] == "complete" and t["answer"] == "Louder half: second."
    assert prov.calls[0]["max_tokens"] == cap
    assert not any(text in prov.calls[0]["system"] for text in LENGTH_INSTRUCTIONS.values())
    assert "Answer format: one line 'Louder half:" in prov.calls[0]["prompt"]


def test_png_request_still_valid_with_a_length(client):
    from PIL import Image
    img = Image.new("RGBA", (3, 1))
    img.putdata([(255, 0, 0, 255)] * 2 + [(0, 0, 255, 255)])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r, prov = ask(client, {"query": "Does red or blue cover more of this image?",
                           "image": base64.b64encode(buf.getvalue()).decode(), "answer_length": "brief"},
                  ("Red covers more of the image.", 9, "stop"))
    assert r.status_code == 200 and r.json()["answer"] == "Red covers more of the image."
    assert prov.calls[0]["max_tokens"] == 128


@pytest.mark.parametrize("mode, answer_cap, total", [("brief", 128, 2 * 128 + 512), ("detailed", 2048, 2 * 2048 + 512)])
def test_verification_keeps_its_own_cap_and_is_in_the_total(client, mode, answer_cap, total):
    r, prov = ask(client, {"query": RISKY, "answer_length": mode},
                  ("Combining them raises bleeding risk; ask a clinician.", 40, "stop"), (SUPPORTED, 30, "stop"))
    t = r.json()
    assert t["status"] == "complete"
    assert [(c["model"], c["max_tokens"]) for c in prov.calls] == [(LARGE, answer_cap), (MEDIUM, 512)]
    b = t["plan"]["budget"]
    assert (b["max_model_calls"], b["max_tokens_per_call"], b["max_tokens_per_verify_call"], b["max_output_tokens"]) \
        == (3, answer_cap, 512, total)


def test_benchmark_adaptive_arm_uses_the_same_auto_policy():
    prov = Recorder()
    out = bm.run_arm("adaptive", Gateway(prov, S), HANUMAN, retriever=LocalRetriever().retrieve, tools={})
    assert [c["max_tokens"] for c in prov.calls] == [512] and out.released
    base = Recorder()
    bm.run_arm("always_large", Gateway(base, S), HANUMAN, retriever=LocalRetriever().retrieve, tools={})
    assert [(c["model"], c["max_tokens"]) for c in base.calls] == [(LARGE, 512)]  # one call, fixed cap


# ---- Live Ask page -------------------------------------------------------------------------------

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")


@pytest.fixture
def live(monkeypatch):
    """Forward the page's POSTs into the real /ask app with a recording fixture provider."""
    prov = Recorder()
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
    api, posts = TestClient(app), []

    def handler(request):
        posts.append(json.loads(request.content))
        r = api.post("/ask", json=posts[-1])
        return httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"})

    monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(handler))
    yield posts, prov
    app.dependency_overrides.clear()


def test_selector_changes_send_nothing_and_detailed_submits_once(live):
    posts, prov = live
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    radio = at.radio(key="answer_length")
    assert radio.label == "Answer length" and radio.options == ["Brief", "Auto", "Detailed"] and radio.value == "Auto"
    for choice in ("Brief", "Detailed", "Auto", "Detailed"):
        radio.set_value(choice)
        at.run()
    assert posts == [] and prov.calls == []  # changing the selector makes no request

    at.text_area(key="question").input(HANUMAN)
    at.radio(key="answer_length").set_value("Detailed")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert posts == [{"query": HANUMAN, "answer_length": "detailed"}]
    assert [c["max_tokens"] for c in prov.calls] == [2048]
    assert at.success[0].value == f"**Answer:** {STORY}"
    assert next(m.value for m in at.markdown if m.value.startswith("**Answer length:**")) == ("**Answer length:** Detailed · answer cap 2,048 tokens per attempt · "
                                    "request budget 4,096 output tokens across up to 2 calls")
    at.run()
    assert len(posts) == 1  # rerun: no second request
    at.radio(key="answer_length").set_value("Brief")
    at.run()
    assert len(posts) == 1 and next(m.value for m in at.markdown if m.value.startswith("**Answer length:**")).startswith("**Answer length:** Detailed")  # stored with result


def test_page_default_sends_auto(live):
    posts, prov = live
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.text_area(key="question").input(HANUMAN)
    at.button[0].click()
    at.run()
    assert posts == [{"query": HANUMAN, "answer_length": "auto"}] and prov.calls[0]["max_tokens"] == 512
    assert next(m.value for m in at.markdown if m.value.startswith("**Answer length:**")) == ("**Answer length:** Auto · answer cap 512 tokens per attempt · "
                                    "request budget 1,024 output tokens across up to 2 calls")
