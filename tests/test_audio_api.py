"""POST /ask with a WAV: the audio branch at the public entry point.

Real estimator, router, executor, audio and vision tools, confidence check and
budget; only the model provider is a recording FIXTURE (replies and token
counts are fixture data; RMS values are real measurements)."""
import base64
import io
import re
import struct
import wave

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from neuroroute import api
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.fixtures import OfflineFixtureProvider
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.tools import audio, vision

S = Settings(groq_api_key="fixture")
Q = "Which half of this recording is louder, the first or the second?"
SHORT_Q = "Which half of this recording is louder?"
QUIET, LOUD = [100, -100] * 4, [3000, -3000] * 4


def wav_bytes(samples: list[int]) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def wav_b64(samples: list[int]) -> str:
    return base64.b64encode(wav_bytes(samples)).decode("ascii")


def png_b64(red: int, blue: int) -> str:
    img = Image.new("RGBA", (red + blue, 1))
    img.putdata([(255, 0, 0, 255)] * red + [(0, 0, 255, 255)] * blue)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Recording:
    """FIXTURE provider: records prompts; answers each tool's evidence, or a scripted
    sequence of drafts (the last one repeats)."""

    def __init__(self, *drafts):
        self.drafts, self.calls = list(drafts), []

    def complete(self, model, messages, *, max_tokens, temperature):
        prompt = messages[-1].content
        self.calls.append({"model": model, "prompt": prompt})
        if self.drafts:
            return ProviderReply(self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0], 50, 10)
        if m := re.search(r"result: (first|second|equal|silent)", prompt):
            return ProviderReply(f"Louder half: {m.group(1)}.", 50, 10)
        if m := re.search(r"result: (red|blue|tie|none)", prompt):
            return ProviderReply(f"{m.group(1).capitalize()} covers more of the image.", 50, 10)
        calc = re.search(r"= (\d+)", prompt)
        return ProviderReply(f"The answer is {calc.group(1)}." if calc else "Leonardo da Vinci.", 50, 10)


class FixtureRecording(OfflineFixtureProvider):
    """The shared offline FIXTURE provider (its RMS-annotated replies), also recording prompts."""

    def __init__(self):
        super().__init__(S)
        self.prompts = []

    def complete(self, model, messages, **kw):
        self.prompts.append(messages[-1].content)
        return super().complete(model, messages, **kw)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def measured(monkeypatch):
    """Count real audio and vision measurements (the functions stay real)."""
    count = {"audio": 0, "vision": 0}
    real_a, real_v = audio.compare_half_levels, vision.compare_red_blue

    def a(b):
        count["audio"] += 1
        return real_a(b)

    def v(b):
        count["vision"] += 1
        return real_v(b)
    monkeypatch.setattr(audio, "compare_half_levels", a)
    monkeypatch.setattr(vision, "compare_red_blue", v)
    return count


def ask(client, body, provider=None):
    prov = provider or Recording()
    gw = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    return client.post("/ask", json=body), prov


def tools(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "tool"]


def models(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model"]


# ---- same question, swapped halves ----------------------------------------------------------------

def test_swapped_halves_give_opposite_measured_answers(client, measured):
    seen = {}
    for name, samples in (("quiet_then_loud", QUIET + LOUD), ("loud_then_quiet", LOUD + QUIET)):
        r, prov = ask(client, {"query": Q, "audio": wav_b64(samples)})
        assert r.status_code == 200
        t = r.json()
        (step,) = tools(t)
        assert step["step"]["tool"] == "audio_half_levels" and step["status"] == "ok"
        assert "audio: asks whether the first or second half of the attached recording is louder" in t["estimate"]["reasons"]
        assert len(prov.calls) == 1
        assert f"[Tool result: audio_half_levels]\n{step['output']}" in prov.calls[0]["prompt"]
        seen[name] = (step["output"], t["answer"], models(t)[0]["assessment"]["decision"])
    assert "first-half RMS: 100.00; second-half RMS: 3000.00" in seen["quiet_then_loud"][0]
    assert "first-half RMS: 3000.00; second-half RMS: 100.00" in seen["loud_then_quiet"][0]
    assert seen["quiet_then_loud"][1:] == ("Louder half: second.", "accept")
    assert seen["loud_then_quiet"][1:] == ("Louder half: first.", "accept")
    assert measured["audio"] == 2


def test_short_question_routes_to_audio_and_swapped_halves_reverse_the_answer(client, measured):
    """Regression: 'Which half of this recording is louder?' used to take the text route."""
    seen = {}
    for name, samples in (("quiet_then_loud", QUIET + LOUD), ("loud_then_quiet", LOUD + QUIET)):
        r, prov = ask(client, {"query": SHORT_Q, "audio": wav_b64(samples)}, provider=FixtureRecording())
        t = r.json()
        (step,) = tools(t)
        assert (step["step"]["tool"], step["status"]) == ("audio_half_levels", "ok")
        assert "audio: asks whether the first or second half of the attached recording is louder" in t["estimate"]["reasons"]
        assert len(prov.calls) == 1 and f"[Tool result: audio_half_levels]\n{step['output']}" in prov.prompts[0]
        assert models(t)[0]["assessment"]["decision"] == "accept"
        seen[name] = (step["output"], t["status"], t["answer"])
    assert "first-half RMS: 100.00; second-half RMS: 3000.00" in seen["quiet_then_loud"][0]
    assert "first-half RMS: 3000.00; second-half RMS: 100.00" in seen["loud_then_quiet"][0]
    assert seen["quiet_then_loud"][1:] == (
        "complete", "Louder half: second (first-half RMS 100.00, second-half RMS 3000.00).")
    assert seen["loud_then_quiet"][1:] == (
        "complete", "Louder half: first (first-half RMS 3000.00, second-half RMS 100.00).")
    assert measured["audio"] == 2


def test_short_question_without_audio_is_missing_audio_with_zero_calls(client, measured):
    r, prov = ask(client, {"query": SHORT_Q})
    t = r.json()
    # "this recording" with nothing attached: ask for the recording (no tool run, no model call)
    assert [(s["step"]["tool"], s["status"]) for s in tools(t)] == [("audio_half_levels", "skipped")]
    assert (t["status"], t["stop_code"], t["answer"], len(prov.calls)) == ("needs_clarification", "needs_clarification", "", 0)
    assert t["clarification"]["code"] == "missing_attachment" and "attach the recording" in t["clarification"]["question"]
    assert measured["audio"] == 0


@pytest.mark.parametrize("query", [
    "Who painted the Mona Lisa?",
    "Which half of the recording features the interview?",   # names halves and a recording, no loudness
])
def test_unrelated_questions_with_wav_stay_on_text_route(client, measured, query):
    r, prov = ask(client, {"query": query, "audio": wav_b64(QUIET + LOUD)})
    t = r.json()
    assert not tools(t) and measured["audio"] == 0 and len(prov.calls) == 1
    assert not any(x.startswith("audio:") for x in t["estimate"]["reasons"])


@pytest.mark.parametrize("samples, result", [
    ([700, -700] * 3 + [-700, 700] * 3, "equal"),
    ([0] * 12, "silent"),
    ([200, -200, 200, 32767, -300, 300, -300], "second"),  # odd length: middle omitted
])
def test_other_results_through_the_api(client, samples, result):
    r, prov = ask(client, {"query": Q, "audio": wav_b64(samples)})
    t = r.json()
    assert f"result: {result}" in tools(t)[0]["output"]
    assert (t["status"], t["answer"]) == ("complete", f"Louder half: {result}.")


def test_requests_do_not_share_audio_state(client):
    a, _ = ask(client, {"query": Q, "audio": wav_b64(LOUD + QUIET)})
    b, prov = ask(client, {"query": Q, "audio": wav_b64(QUIET + LOUD)})
    assert "result: first" in tools(a.json())[0]["output"]
    assert "result: second" in tools(b.json())[0]["output"] and "result: second" in prov.calls[0]["prompt"]
    assert api.TOOLS["audio_half_levels"] is audio.missing_audio


# ---- the question decides ---------------------------------------------------------------------------

def test_unrelated_question_with_audio_skips_measurement(client, measured):
    r, prov = ask(client, {"query": "Who painted the Mona Lisa?", "audio": wav_b64(QUIET + LOUD)})
    t = r.json()
    assert [s["step"]["kind"] for s in t["steps"]] == ["model"] and measured["audio"] == 0
    assert not any("audio" in x for x in t["estimate"]["reasons"])
    assert "Tool result" not in prov.calls[0]["prompt"] and t["answer"] == "Leonardo da Vinci."


@pytest.mark.parametrize("query", [
    "Is the first half of the match louder than the second?",          # no recording, no attachment
    "Was the first half or the second half of the season better?",     # no loudness cue
])
def test_non_audio_questions_without_attachment_stay_text(client, measured, query):
    r, _ = ask(client, {"query": query})
    assert not tools(r.json()) and measured["audio"] == 0


def test_png_and_wav_together_run_only_the_relevant_measurement(client, measured):
    both = {"image": png_b64(6, 3), "audio": wav_b64(QUIET + LOUD)}
    r, prov = ask(client, {"query": Q, **both})
    t = r.json()
    assert [s["step"]["tool"] for s in tools(t)] == ["audio_half_levels"]
    assert measured == {"audio": 1, "vision": 0} and "vision_red_blue" not in prov.calls[0]["prompt"]
    r, prov = ask(client, {"query": "Does red or blue cover more of this image?", **both})
    t = r.json()
    assert [s["step"]["tool"] for s in tools(t)] == ["vision_red_blue"]
    assert measured == {"audio": 1, "vision": 1} and "audio_half_levels" not in prov.calls[0]["prompt"]
    r, _ = ask(client, {"query": "Who painted the Mona Lisa?", **both})
    assert not tools(r.json()) and measured == {"audio": 1, "vision": 1}


# ---- missing and invalid input ------------------------------------------------------------------

def test_missing_audio_outcome_zero_calls(client, measured):
    r, prov = ask(client, {"query": Q})
    t = r.json()
    assert r.status_code == 200 and len(prov.calls) == 0 and measured["audio"] == 0
    assert [(s["step"]["kind"], s["status"]) for s in t["steps"]] == [("tool", "skipped"), ("model", "skipped")]
    assert (t["status"], t["stop_code"], t["answer"]) == ("needs_clarification", "needs_clarification", "")
    assert "this recording" in t["clarification"]["reason"] and "no audio was attached" in t["stop_reason"]


def truncated_b64() -> str:
    return base64.b64encode(wav_bytes(QUIET + LOUD)[:-6]).decode()


@pytest.mark.parametrize("payload, message", [
    ("", "audio is empty"),
    (truncated_b64(), "truncated: header declares 16 frames but only 13 are present"),
    (wav_b64([7]), "too short"),
    ("%%%", "not valid base64"),
    (png_b64(2, 2), "only WAV"),
    ("A" * (audio._MAX_B64_CHARS + 4), "too large"),
], ids=["empty", "truncated", "one-frame", "bad-base64", "png-as-audio", "oversized"])
def test_invalid_audio_is_422_before_any_provider_call(client, measured, payload, message):
    r, prov = ask(client, {"query": Q, "audio": payload})
    assert r.status_code == 422
    assert r.json()["detail"].startswith("audio: ") and message in r.json()["detail"]
    assert len(prov.calls) == 0 and measured["audio"] == 0
    if payload:
        assert payload[:24] not in r.text  # the attachment is not echoed back


@pytest.mark.parametrize("body, field", [
    ({"audio": "WAV"}, "query"),
    ({"query": Q, "audio": ["WAV"]}, "audio"),
], ids=["missing-query", "audio-as-list"])
def test_structural_422_names_field_and_omits_payload(client, body, field):
    data = wav_b64(QUIET + LOUD)
    body = {k: (data if v == "WAV" else [data] if v == ["WAV"] else v) for k, v in body.items()}
    r, prov = ask(client, body)
    assert r.status_code == 422 and any(e["loc"][-1] == field for e in r.json()["detail"])
    assert data[:24] not in r.text and not prov.calls


def test_audio_bytes_never_reach_prompt_or_trace(client):
    data = wav_b64(QUIET + LOUD)
    r, prov = ask(client, {"query": Q, "audio": data})
    assert data[:24] not in r.text and all(data[:24] not in c["prompt"] and "UklGR" not in c["prompt"]
                                           for c in prov.calls)  # base64 of "RIFF"


# ---- confidence check and escalation ------------------------------------------------------------

def test_wrong_draft_then_correction_is_released(client):
    r, prov = ask(client, {"query": Q, "audio": wav_b64(QUIET + LOUD)},
                  provider=Recording("Louder half: first.", "Louder half: second."))
    t = r.json()
    first, second = models(t)
    assert first["assessment"]["decision"] == "escalate"
    assert any("audio mismatch: draft says 'first' but the RMS measurement gave 'second'" in x
               for x in first["assessment"]["reasons"])
    assert (second["step"]["tier"], second["assessment"]["decision"]) == ("medium", "accept")
    assert (t["status"], t["answer"], t["escalations"], len(prov.calls)) == ("complete", "Louder half: second.", 1, 2)


AMBIGUOUS = "Louder half: second or first; I cannot tell."
RETRACTED = 'The label "Louder half: second" is wrong. The first half is louder.'


@pytest.mark.parametrize("query", [Q, SHORT_Q])
@pytest.mark.parametrize("draft", [
    "Louder half: first.",                              # contradicts
    "The second half sounds louder to me.",            # no answer line: unclear
    "Louder half: first. Louder half: second.",         # conflicting
    "Louder half: maybe.",                              # not a valid value
    AMBIGUOUS,                                          # regression: alternatives around a matching verdict
    RETRACTED,                                          # regression: matching verdict quoted, then retracted
], ids=["contradicts", "no-line", "conflicting", "invalid", "ambiguous", "retracted"])
def test_repeated_wrong_or_unclear_drafts_end_by_budget_with_nothing_released(client, query, draft):
    r, prov = ask(client, {"query": query, "audio": wav_b64(QUIET + LOUD)}, provider=Recording(draft))
    t = r.json()
    assert all(m["assessment"]["decision"] == "escalate" for m in models(t) if m["assessment"])
    assert (t["status"], t["stop_code"], t["answer"], len(prov.calls)) == ("budget_exhausted", "budget_exhausted", "", 2)
    assert "first-half RMS: 100.00; second-half RMS: 3000.00" in tools(t)[0]["output"]  # evidence stays in the trace


@pytest.mark.parametrize("draft, why", [
    (AMBIGUOUS, "appears inside other text"),
    (RETRACTED, "appears inside other text"),
])
def test_unclear_draft_then_valid_correction_is_released(client, draft, why):
    r, prov = ask(client, {"query": SHORT_Q, "audio": wav_b64(QUIET + LOUD)},
                  provider=Recording(draft, "Louder half: second (first-half RMS 100.00, second-half RMS 3000.00)."))
    t = r.json()
    first, second = models(t)
    assert first["assessment"]["decision"] == "escalate"
    assert any("audio tool measured 'second', but" in x and why in x for x in first["assessment"]["reasons"])
    assert second["assessment"]["decision"] == "accept"
    assert (t["status"], t["escalations"], len(prov.calls)) == ("complete", 1, 2)
    assert t["answer"] == "Louder half: second (first-half RMS 100.00, second-half RMS 3000.00)."
    assert "first-half RMS: 100.00; second-half RMS: 3000.00" in tools(t)[0]["output"]


@pytest.mark.parametrize("draft, claim", [
    ("Louder half: second (RMS 3000 vs 100).", "second"),
    ("Louder half: second (first-half RMS 100.00, second-half RMS 3000.00).", "second"),  # fixture form
    ("louder half:   EQUAL", "equal"),
    ("Louder half: silent.", "silent"),
    ("  Louder half: First!\n", "first"),
    ("The first half.", None),
    ("Louder half: first. Louder half: second.", None),
    ("Louder half: loud.", None),
    (AMBIGUOUS, None),
    (RETRACTED, None),
    ("I think Louder half: second", None),
    ("Louder half: second. Actually, the first.", None),
    ("Louder half: second (or maybe first).", None),
    ('"Louder half: second"', None),
])
def test_draft_half_convention(draft, claim):
    from neuroroute.confidence import draft_half
    assert draft_half(draft)[0] == claim


# ---- existing paths unchanged ---------------------------------------------------------------------

def test_png_and_calculator_paths_unchanged(client, measured):
    r, _ = ask(client, {"query": "Does red or blue cover more of this image?", "image": png_b64(6, 3)})
    assert "result: red" in tools(r.json())[0]["output"] and r.json()["answer"] == "Red covers more of the image."
    r, _ = ask(client, {"query": "What is 1847 * 392?"})
    t = r.json()
    assert tools(t)[0]["output"] == "1847 × 392 = 724024" and t["answer"] == "The answer is 724024."
    assert measured["audio"] == 0
