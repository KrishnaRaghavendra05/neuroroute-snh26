"""Deterministic zero-model-call media completion (Reliable profile): the challenge suite.

Everything goes through POST /ask with the real estimator, router, executor, media tools, deterministic completion,
confidence check and budget. Only the model provider is a counting FIXTURE. Expected counts, energies and verdicts
come from tests/media_factory.py, computed independently of neuroroute. Positive cases are paired with negative
variants so an over-broad deterministic route fails a test."""
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import media_factory as mf  # noqa: E402
from launch import PROFILES  # noqa: E402

from neuroroute import deterministic  # noqa: E402
from neuroroute.api import app, get_gateway_provider  # noqa: E402
from neuroroute.config import Settings  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402
from neuroroute.media_completion import answer_for, unsupported_wording  # noqa: E402
from neuroroute.models.gateway import Gateway  # noqa: E402
from neuroroute.schemas import MediaMeasurement  # noqa: E402
from neuroroute.tools import audio, vision  # noqa: E402

S = Settings(groq_api_key="fixture")
IQ = "Does red or blue cover more of this image?"
AQ = "Which half of this recording is louder?"
R, B, G, T = (255, 0, 0, 255), (0, 0, 255, 255), (0, 200, 0, 255), (0, 0, 0, 0)
RESULTS: list[tuple[str, str, str | None]] = []   # (case, expected verdict, released deterministic verdict)


class Counting(OfflineFixtureProvider):
    def __init__(self):
        super().__init__(S)


@pytest.fixture
def api(monkeypatch):
    def use(profile="reliable"):
        for k, v in PROFILES[profile].items():
            monkeypatch.setenv(k, v)
        return client
    client = TestClient(app)
    yield use
    app.dependency_overrides.clear()


def post(client, body):
    prov = Counting()
    gw = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    r = client.post("/ask", json=body)
    return r, prov


def model_steps(t):
    return [s for s in t["steps"] if s["step"]["kind"] in ("model", "verify")]


def assert_zero_call(t, prov):
    assert prov.calls == [], "no provider call may be made"
    assert t["status"] == "complete" and t["stop_code"] == "accepted"
    assert t["budget"]["model_calls_used"] == 0 and t["budget"]["output_tokens_charged"] == 0
    assert t["total_cost_usd"] == 0
    ms = model_steps(t)
    assert ms and all(s["status"] == "skipped" and s["input_tokens"] == 0 and s["output_tokens"] == 0 for s in ms)
    assert all("answered the question deterministically" in (s["error"] or "") for s in ms)
    assert t["completion"]["local_ms"] >= 0 and t["assessment"]["evidence"] == "tool_evidence"
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "ok" and tool["measurement"] == t["completion"]["measurement"]
    return t["completion"]


def released_verdict(t):
    done = t.get("completion")
    return done["measurement"]["result"] if done and done.get("measurement") else None


# ---- images: exact counts and every verdict --------------------------------------------------------------------

IMAGE_CASES = {
    "red dominant": [R] * 6 + [B] * 3,
    "blue dominant": [R] * 2 + [B] * 7 + [G] * 3,
    "tie": [R] * 4 + [B] * 4 + [G] * 2,
    "no qualifying colours": [G] * 5 + [(120, 120, 120, 255)] * 4,
    "extreme red (1 px of 2,500 is blue)": [R] * 2499 + [B],
    "extreme blue (single red)": [B] * 999 + [R],
    "single red pixel": [R],
    "single blue pixel": [B],
    "all transparent": [T] * 12,
    "transparency hides colour": [(255, 0, 0, 0)] * 50 + [B] * 3,          # alpha-0 red never counts
    "partial alpha counts whole": [(255, 0, 0, 1)] * 3 + [B] * 2,          # alpha 1-255 is visible
    "channel ties are other": [(200, 200, 10, 255)] * 9 + [(10, 200, 200, 255)] * 9 + [(90, 0, 90, 255)] * 9 + [R],
    "near-grey margins": [(101, 100, 100, 255)] * 3 + [(100, 100, 101, 255)] * 2,
    "dark colours count": [(1, 0, 0, 255)] * 4 + [(0, 0, 1, 255)] * 5,
}


@pytest.mark.parametrize("name", list(IMAGE_CASES))
def test_image_completion_matches_independent_counts(api, name):
    pixels = IMAGE_CASES[name]
    exp = mf.expect_image(pixels)
    width = 50 if len(pixels) % 50 == 0 and len(pixels) >= 100 else len(pixels)
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes(pixels, width))})
    t = r.json()
    done = assert_zero_call(t, prov)
    m = done["measurement"]
    assert (m["red"], m["blue"], m["other"], m["transparent"]) == (exp["red"], exp["blue"], exp["other"],
                                                                   exp["transparent"])
    assert m["result"] == exp["result"] and m["width"] * m["height"] == len(pixels)
    assert t["answer"] == answer_for(MediaMeasurement(**m))
    RESULTS.append((f"image {name}", exp["result"], released_verdict(t)))


@pytest.mark.parametrize("w,h", [(1, 1), (1, 37), (37, 1), (64, 48), (4096, 1), (1, 4096), (1000, 1000)])
def test_image_dimensions(api, w, h):
    rng = random.Random(w * 7919 + h)
    if w * h > 50_000:  # random noise does not compress below the 1 MB limit: large images use colour runs
        runs = [rng.choice([R, B, G, T]) for _ in range(64)]
        pixels = [runs[(i * 64) // (w * h)] for i in range(w * h)]
    else:
        pixels = [rng.choice([R, B, G, T, (rng.randrange(256), rng.randrange(256), rng.randrange(256), 255)])
                  for _ in range(w * h)]
    exp = mf.expect_image(pixels)
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes(pixels, w))})
    m = assert_zero_call(r.json(), prov)["measurement"]
    assert (m["width"], m["height"], m["red"], m["blue"], m["transparent"]) == (w, h, exp["red"], exp["blue"],
                                                                                exp["transparent"])
    RESULTS.append((f"image {w}x{h}", exp["result"], m["result"]))


@pytest.mark.parametrize("seed", range(12))
def test_image_random_mixed_colours(api, seed):
    rng = random.Random(seed)
    n = rng.randrange(1, 900)
    pixels = [(rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.choice([0, 255, 255, 128]))
              for _ in range(n)]
    exp = mf.expect_image(pixels)
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes(pixels))})
    m = assert_zero_call(r.json(), prov)["measurement"]
    assert (m["red"], m["blue"], m["other"], m["transparent"], m["result"]) == (
        exp["red"], exp["blue"], exp["other"], exp["transparent"], exp["result"])
    RESULTS.append((f"image random {seed}", exp["result"], m["result"]))


@pytest.mark.parametrize("mode", ["RGB", "P", "L", "LA"])
def test_other_png_colour_modes(api, mode):
    pixels = [R] * 3 + [B] * 5 + [G] * 2
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes(pixels, mode=mode))})
    t = r.json()
    exp = {"RGB": "blue", "P": "blue", "L": "none", "LA": "none"}[mode]  # greyscale has no dominant channel
    assert assert_zero_call(t, prov)["measurement"]["result"] == exp
    RESULTS.append((f"image mode {mode}", exp, released_verdict(t)))


def test_image_size_boundary(api):
    raw = mf.png_bytes([R] * 3 + [B])
    at = mf.pad_png(raw, vision.MAX_IMAGE_BYTES)
    r, prov = post(api(), {"query": IQ, "image": mf.b64(at)})
    assert r.status_code == 200 and assert_zero_call(r.json(), prov)["measurement"]["result"] == "red"
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.pad_png(raw, vision.MAX_IMAGE_BYTES + 1))})
    assert r.status_code == 422 and "too large" in r.json()["detail"] and prov.calls == []


@pytest.mark.parametrize("body,needle", [
    (b"not a png at all", "only PNG"),
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 40, "not a readable PNG"),
    (b"", "empty"),
], ids=["text", "bad-png", "empty"])
def test_invalid_png_is_422_without_calls(api, body, needle):
    r, prov = post(api(), {"query": IQ, "image": mf.b64(body)})
    assert r.status_code == 422 and needle in r.json()["detail"] and prov.calls == []
    assert "base64" not in r.json()["detail"].lower() or needle == "base64"


def test_truncated_png_is_422(api):
    raw = mf.png_bytes([R] * 50 + [B] * 50, 10)
    r, prov = post(api(), {"query": IQ, "image": mf.b64(raw[: len(raw) // 2])})
    assert r.status_code == 422 and prov.calls == []


# ---- audio: exact energies and every verdict --------------------------------------------------------------------

AUDIO_CASES = {
    "second louder": (mf.halves(200, 4000), 8000),
    "first louder": (mf.halves(3000, 100), 8000),
    "equal": (mf.halves(500, 500), 8000),
    "silence": (mf.halves(0, 0), 8000),
    "quiet then silent": (mf.halves(1, 0), 16000),
    "silent then quiet": (mf.halves(0, 1), 16000),
    "odd frames, loud middle omitted": ([10] * 100 + [32767] + [-10] * 100, 8000),
    "alternating signs average to zero": ([(-1) ** i * 9000 for i in range(200)] + [5] * 200, 44100),
    "full scale": ([-32768] * 200 + [32767] * 200, 48000),
    "two frames": ([3, -4], 8000),
    "three frames": ([5, 30000, -6], 22050),
    "equal energy, different shape": ([3, 4] * 50 + [5, 0] * 50, 8000),       # 9+16 = 25+0 per pair
}


@pytest.mark.parametrize("name", list(AUDIO_CASES))
def test_audio_completion_matches_independent_energies(api, name):
    samples, rate = AUDIO_CASES[name]
    exp = mf.expect_audio(samples, rate)
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(mf.wav_bytes(samples, rate), "audio")})
    t = r.json()
    m = assert_zero_call(t, prov)["measurement"]
    assert (m["frames"], m["frames_per_half"], m["sample_rate"]) == (exp["frames"], exp["half"], rate)
    assert (m["first_energy"], m["second_energy"], m["result"]) == (exp["e1"], exp["e2"], exp["result"])
    assert (m["first_rms"], m["second_rms"]) == (exp["rms1"], exp["rms2"])
    assert m["middle_omitted"] is (exp["frames"] % 2 == 1)
    assert t["answer"] == answer_for(MediaMeasurement(**m))
    RESULTS.append((f"audio {name}", exp["result"], m["result"]))


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 44100, 48000, 96000])
def test_audio_sample_rates(api, rate):
    rng = random.Random(rate)
    samples = [rng.randrange(-3000, 3000) for _ in range(rng.randrange(2, 3000))]
    exp = mf.expect_audio(samples, rate)
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(mf.wav_bytes(samples, rate), "audio")})
    m = assert_zero_call(r.json(), prov)["measurement"]
    assert (m["sample_rate"], m["first_energy"], m["second_energy"], m["result"]) == (rate, exp["e1"], exp["e2"],
                                                                                     exp["result"])
    RESULTS.append((f"audio rate {rate}", exp["result"], m["result"]))


def test_audio_with_unknown_chunk_is_parsed_by_both_readers(api):
    samples = mf.halves(100, 900)
    raw = mf.wav_bytes(samples, extra_chunk=mf.junk_chunk(33))
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(raw, "audio")})
    assert assert_zero_call(r.json(), prov)["measurement"]["result"] == "second"


def test_audio_boundaries(api):
    at = mf.wav_bytes([1] * (audio.MAX_FRAMES // 2) + [2] * (audio.MAX_FRAMES - audio.MAX_FRAMES // 2), 48000)
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(at, "audio")})
    assert assert_zero_call(r.json(), prov)["measurement"]["result"] == "second"
    over = mf.wav_bytes([1] * (audio.MAX_FRAMES + 1), 48000)
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(over, "audio")})
    assert r.status_code == 422 and "too long" in r.json()["detail"] and prov.calls == []
    small = mf.wav_bytes([5, 9])
    pad = audio.MAX_AUDIO_BYTES - len(small) - 8
    exact = mf.wav_bytes([5, 9], extra_chunk=b"JUNK" + pad.to_bytes(4, "little") + b"\x00" * pad)
    assert len(exact) == audio.MAX_AUDIO_BYTES
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(exact, "audio")})
    assert assert_zero_call(r.json(), prov)["measurement"]["result"] == "second"
    one_more = mf.wav_bytes([5, 9], extra_chunk=b"JUNK" + (pad + 2).to_bytes(4, "little") + b"\x00" * (pad + 2))
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(one_more, "audio")})
    assert r.status_code == 422 and "too large" in r.json()["detail"]


@pytest.mark.parametrize("raw,needle", [
    (b"RIFX" + b"\x00" * 40, "only WAV"),
    (b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20, "not a readable WAV"),
    (mf.wav_bytes([0] * 10, channels=2), "only mono"),
    (mf.wav_bytes([0] * 10, width=1), "16-bit"),
    (mf.wav_bytes([0] * 10, width=3), "16-bit"),
    (mf.wav_bytes([7]), "too short"),
    (mf.wav_bytes([1, 2, 3, 4])[:-3], "truncated"),
], ids=["rifx", "no-fmt", "stereo", "8-bit", "24-bit", "one-frame", "truncated"])
def test_invalid_or_unsupported_wav_is_422(api, raw, needle):
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(raw, "audio")})
    assert r.status_code == 422 and needle in r.json()["detail"] and prov.calls == []


def test_float_wav_encoding_is_rejected(api):
    raw = bytearray(mf.wav_bytes([0] * 8))
    i = raw.index(b"fmt ") + 8
    raw[i:i + 2] = (3).to_bytes(2, "little")  # WAVE_FORMAT_IEEE_FLOAT
    r, prov = post(api(), {"query": AQ, "audio": mf.b64(bytes(raw), "audio")})
    assert r.status_code == 422 and prov.calls == []


# ---- routing and safety: paired positive / negative questions -----------------------------------------------------

IMAGE_PAIRS = [
    (IQ, "Does red or blue cover more of this image, and why?"),
    ("Which colour covers more area, red or blue?", "Which colour covers more area, red or blue, by how many percent?"),
    ("Does red or blue cover more of this picture?", "Does red or blue cover more of this picture? Also describe it."),
    ("Does red or blue cover more of this image?", "Does red or blue cover more of this image by more than 10%?"),
    ("Does red or blue cover more of the attached image?", "Does red or blue cover less of the attached image?"),
    ("Which covers more of this image, red or blue?", "Which covers more of this image, red or blue or green?"),
    ("Does red or blue dominate this image?", "Does the red car or the blue sky cover more of this image?"),
    ("Does red or blue cover more pixels in this image?", "Explain whether red or blue covers more pixels in this image."),
    ("Does red or blue cover more of this photo?", "Does red or blue not cover more of this photo?"),
]
AUDIO_PAIRS = [
    (AQ, "Which half of this recording is louder, and what is said in it?"),
    ("Is the first or second half of the recording louder?", "Is the first or second half of the recording quieter?"),
    ("Which half of the audio has the higher volume?", "Which half of the audio has the higher volume above 3 kHz?"),
    ("Which of the two halves of this clip is louder?", "Why is one of the two halves of this clip louder?"),
    ("Which half of this recording is louder?", "Which half of this recording is louder in decibels?"),
    ("Which half of this sound file has the higher RMS amplitude?",
     "Which half of this sound file has the higher RMS amplitude; what is the peak?"),
]


def _pair(api, question, media):
    if media == "image":
        body = {"query": question, "image": mf.b64(mf.png_bytes([R] * 6 + [B] * 3))}
    else:
        body = {"query": question, "audio": mf.b64(mf.wav_bytes(mf.halves(200, 4000)), "audio")}
    r, prov = post(api(), body)
    assert r.status_code == 200
    return r.json(), prov


@pytest.mark.parametrize("pos,neg", IMAGE_PAIRS)
def test_image_pairs(api, pos, neg):
    t, prov = _pair(api, pos, "image")
    assert_zero_call(t, prov)
    RESULTS.append((f"pair+ {pos}", "red", released_verdict(t)))
    t, prov = _pair(api, neg, "image")
    assert t.get("completion") is None, f"over-broad deterministic route: {neg}"
    assert t.get("completion_note") or not any(s["step"].get("tool") == "vision_red_blue" for s in t["steps"])


@pytest.mark.parametrize("pos,neg", AUDIO_PAIRS)
def test_audio_pairs(api, pos, neg):
    t, prov = _pair(api, pos, "audio")
    assert_zero_call(t, prov)
    RESULTS.append((f"pair+ {pos}", "second", released_verdict(t)))
    t, prov = _pair(api, neg, "audio")
    assert t.get("completion") is None, f"over-broad deterministic route: {neg}"


def test_negative_with_tool_falls_back_to_the_model_with_the_reason(api):
    t, prov = _pair(api, "Does red or blue cover more of this image by more than 10%?", "image")
    assert len(prov.calls) == 1 and "number ('10')" in t["completion_note"]
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["measurement"]["red"] == 6  # the measurement is still recorded on the model path


@pytest.mark.parametrize("profile", ["standard", "optimized"])
@pytest.mark.parametrize("media", ["image", "audio"])
def test_standard_and_optimized_are_unchanged(api, profile, media):
    r, prov = post(api(profile), {"query": IQ if media == "image" else AQ,
                                  media: mf.b64(mf.png_bytes([R] * 6 + [B] * 3)) if media == "image"
                                  else mf.b64(mf.wav_bytes(mf.halves(200, 4000)), "audio")})
    t = r.json()
    assert len(prov.calls) == 1 and t.get("completion") is None and "completion_note" not in t
    assert t["status"] == "complete" and t["plan"].get("completion_policy") is None


def test_detailed_answer_length_uses_the_model(api):
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes([R, B, B])), "answer_length": "detailed"})
    assert len(prov.calls) == 1 and r.json().get("completion") is None


def test_missing_attachment_asks_instead_of_answering(api):
    r, prov = post(api(), {"query": IQ})
    t = r.json()
    assert prov.calls == [] and t["status"] == "needs_clarification" and t.get("completion") is None
    r, prov = post(api(), {"query": AQ})
    assert prov.calls == [] and r.json()["status"] == "needs_clarification"


def test_unrelated_attachment_is_never_measured_as_the_other_kind(api):
    # a recording attached to an image question: no pixel count, no deterministic answer
    r, prov = post(api(), {"query": IQ, "audio": mf.b64(mf.wav_bytes(mf.halves(1, 2)), "audio")})
    t = r.json()
    assert t.get("completion") is None and t["status"] == "needs_clarification"
    # an image attached to an audio question
    r, prov = post(api(), {"query": AQ, "image": mf.b64(mf.png_bytes([R]))})
    assert r.json().get("completion") is None and r.json()["status"] == "needs_clarification"


def test_both_attachments_with_one_question_measure_only_the_asked_one(api):
    r, prov = post(api(), {"query": IQ, "image": mf.b64(mf.png_bytes([B, B, R])),
                           "audio": mf.b64(mf.wav_bytes(mf.halves(1, 2)), "audio")})
    t = r.json()
    assert assert_zero_call(t, prov)["source"] == "vision_red_blue" and t["completion"]["measurement"]["result"] == "blue"


def test_text_question_with_attachment_does_not_use_media_completion(api):
    r, prov = post(api(), {"query": "What is 125 times 8?", "image": mf.b64(mf.png_bytes([R]))})
    t = r.json()
    assert t["status"] == "complete" and (t.get("completion") or {}).get("source") != "vision_red_blue"


# ---- contradictory, malformed or unconfirmed evidence ----------------------------------------------------------------

def test_independent_recount_disagreement_blocks_release(api, monkeypatch):
    monkeypatch.setattr(vision, "recount_red_blue", lambda raw: (1, 99, 0))
    t, prov = _pair(api, IQ, "image")
    assert t.get("completion") is None and "MISMATCH" in t["completion_note"] and len(prov.calls) == 1


def test_recount_failure_blocks_release(api, monkeypatch):
    def boom(raw):
        raise RuntimeError("decoder crashed")
    monkeypatch.setattr(audio, "recount_half_energies", boom)
    t, prov = _pair(api, AQ, "audio")
    assert t.get("completion") is None and "recount failed" in t["completion_note"]


def test_inconsistent_measurement_blocks_release(api, monkeypatch):
    real = vision.compare_red_blue

    def bad(raw):
        r = real(raw)
        return r.model_copy(update={"measurement": r.measurement.model_copy(update={"other": r.measurement.other + 1})})
    monkeypatch.setattr(vision, "compare_red_blue", bad)
    t, prov = _pair(api, IQ, "image")
    assert t.get("completion") is None and "do not add up" in t["completion_note"]


def test_verdict_that_does_not_follow_from_counts_blocks_release(api, monkeypatch):
    real = audio.compare_half_levels

    def flipped(raw):
        r = real(raw)
        return r.model_copy(update={"measurement": r.measurement.model_copy(update={"result": "first"})})
    monkeypatch.setattr(audio, "compare_half_levels", flipped)
    t, prov = _pair(api, AQ, "audio")
    assert t.get("completion") is None and "does not follow" in t["completion_note"]


def test_missing_measurement_blocks_release(api, monkeypatch):
    real = vision.compare_red_blue
    monkeypatch.setattr(vision, "compare_red_blue", lambda raw: real(raw).model_copy(update={"measurement": None}))
    t, prov = _pair(api, IQ, "image")
    assert t.get("completion") is None and "no structured measurement" in t["completion_note"]


def test_nondeterministic_tool_blocks_release(api, monkeypatch):
    real, n = vision.compare_red_blue, {"i": 0}

    def drifting(raw):
        n["i"] += 1
        r = real(raw)
        return r if n["i"] == 1 else r.model_copy(update={"output": r.output + " "})
    monkeypatch.setattr(vision, "compare_red_blue", drifting)
    t, prov = _pair(api, IQ, "image")
    assert t.get("completion") is None and "identical result (it did NOT)" in t["completion_note"]


def test_handler_without_recheck_is_not_released():
    trace = type("T", (), {"query": IQ})()
    r = vision.compare_red_blue(mf.png_bytes([R, R, B]))
    from neuroroute.media_completion import complete_media
    done, why = complete_media(trace, "vision_red_blue", r, lambda name: r, None)
    assert done is None and "no independent recount" in why


# ---- request isolation, repetition -------------------------------------------------------------------------------

def test_concurrent_requests_with_different_files_stay_isolated(api):
    client = api()
    prov = Counting()
    gw = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    rng = random.Random(5)
    jobs = []
    for i in range(24):
        if i % 2:
            px = [rng.choice([R, B, G]) for _ in range(rng.randrange(1, 300))]
            jobs.append(({"query": IQ, "image": mf.b64(mf.png_bytes(px))}, mf.expect_image(px)["result"]))
        else:
            s = [rng.randrange(-5000, 5000) for _ in range(rng.randrange(2, 500))]
            jobs.append(({"query": AQ, "audio": mf.b64(mf.wav_bytes(s), "audio")}, mf.expect_audio(s)["result"]))
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda j: client.post("/ask", json=j[0]).json(), jobs))
    for (_, want), t in zip(jobs, out):
        assert t["completion"]["measurement"]["result"] == want
    assert prov.calls == []


def test_repeated_submissions_give_identical_answers(api):
    body = {"query": AQ, "audio": mf.b64(mf.wav_bytes(mf.halves(700, 300)), "audio")}
    answers = set()
    for _ in range(5):
        r, prov = post(api(), body)
        answers.add(r.json()["answer"])
        assert prov.calls == []
    assert answers == {"The first half is louder. Its RMS amplitude is 700 compared with 300 in the second half."}


def test_no_attachment_bytes_in_trace(api):
    raw = mf.png_bytes([R] * 40 + [B] * 10)
    body = {"query": IQ, "image": mf.b64(raw)}
    r, _ = post(api(), body)
    text = r.text
    assert body["image"][30:90] not in text and "base64" not in text and "iVBOR" not in text


# ---- wording rules ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q", [IQ, "Which colour covers more area, red or blue?", "Does red or blue dominate this image?",
                               "Does red or blue cover more of this picture?"])
def test_supported_image_wording(q):
    assert unsupported_wording(q, "vision_red_blue") is None


@pytest.mark.parametrize("q", ["Does red or blue cover the image?", "Is red or blue darker in this image?",
                               "Does red cover more than 50% of this image?", "Does red or blue cover more of this image > half?"])
def test_unsupported_image_wording(q):
    assert unsupported_wording(q, "vision_red_blue") is not None


# ---- the suite-level guarantee ---------------------------------------------------------------------------------------

def test_zero_incorrect_deterministic_releases():
    """Runs last in this module: every deterministic release above stated the independently expected verdict."""
    if len(RESULTS) < 60:
        pytest.skip("only meaningful when the whole module runs")
    wrong = [(c, e, g) for c, e, g in RESULTS if g is not None and g != e]
    assert wrong == []
