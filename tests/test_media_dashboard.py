"""Dashboard side of multimodal Live Ask: attachment inspection, the measurement view, the pathway's media nodes,
the client's request body and the page's request discipline. Offline: traces come from the real FastAPI /ask with
the FIXTURE provider, or are hand-written FIXTURE traces; HTTP goes through a recording httpx.MockTransport."""
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_client  # noqa: E402
import media_factory as mf  # noqa: E402
import media_input as mi  # noqa: E402
import media_view as mv  # noqa: E402
import pathway_graph as pg  # noqa: E402
from launch import PROFILES  # noqa: E402

from neuroroute.api import app, get_gateway_provider  # noqa: E402
from neuroroute.config import Settings  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402
from neuroroute.models.gateway import Gateway  # noqa: E402
from neuroroute.tools import audio, vision  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "2_Live_Ask.py")
S = Settings(groq_api_key="fixture")
R, B, G = (255, 0, 0, 255), (0, 0, 255, 255), (0, 200, 0, 255)
IQ, AQ = "Does red or blue cover more of this image?", "Which half of this recording is louder?"


def real_trace(profile, body, monkeypatch):
    for k, v in PROFILES[profile].items():
        monkeypatch.setenv(k, v)
    gw = Gateway(OfflineFixtureProvider(S), S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    try:
        return TestClient(app).post("/ask", json=body).json()
    finally:
        app.dependency_overrides.clear()


# ---- limits and attachment inspection ---------------------------------------------------------------------------

def test_page_limits_equal_the_backend_limits():
    assert (mi.MAX_IMAGE_BYTES, mi.MAX_PIXELS, mi.MAX_SIDE) == (vision.MAX_IMAGE_BYTES, vision.MAX_PIXELS, vision.MAX_SIDE)
    assert (mi.MAX_AUDIO_BYTES, mi.MAX_FRAMES) == (audio.MAX_AUDIO_BYTES, audio.MAX_FRAMES)


def test_inspect_valid_png_and_wav():
    png = mi.inspect("image", mf.png_bytes([R, B, G, R], 2), "a.png")
    assert png.ok and ("Dimensions", "2 × 2 px (4 pixels)") in png.props and len(png.digest) == 64
    wav = mi.inspect("audio", mf.wav_bytes([1, 2, 3, 4], 16000), "a.wav")
    assert wav.ok and ("Sample rate", "16,000 Hz") in wav.props and ("Frames", "4") in wav.props
    assert png.summary()["digest"] == png.digest[:12] and "props" in png.summary()


@pytest.mark.parametrize("kind,raw,needle", [
    ("image", b"GIF89a....", "not a PNG"),
    ("image", b"", "empty"),
    ("image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 30, "could not be read"),
    ("image", mf.pad_png(mf.png_bytes([R]), mi.MAX_IMAGE_BYTES + 1), "too large"),
    ("audio", b"ID3\x04" + b"\x00" * 40, "not a WAV"),
    ("audio", mf.wav_bytes([0] * 10, channels=2), "2 channels"),
    ("audio", mf.wav_bytes([0] * 10, width=1), "8-bit"),
    ("audio", mf.wav_bytes([1]), "too short"),
    ("audio", mf.wav_bytes([1, 2, 3, 4])[:-3], "truncated"),
], ids=["gif", "empty", "bad-png", "png-over-limit", "mp3", "stereo", "8-bit", "one-frame", "truncated"])
def test_inspect_rejects_with_a_readable_reason(kind, raw, needle):
    info = mi.inspect(kind, raw, "x")
    assert not info.ok and needle in info.error and info.error[0].isupper()
    with pytest.raises(ValueError):
        mi.payload(info, raw)


def test_payload_is_a_data_url_the_backend_accepts():
    raw = mf.png_bytes([R, B, B])
    field, url = mi.payload(mi.inspect("image", raw), raw)
    assert field == "image" and url.startswith("data:image/png;base64,") and vision.decode_png(url) == raw
    raw = mf.wav_bytes([1, -1, 5, -5])
    field, url = mi.payload(mi.inspect("audio", raw), raw)
    assert field == "audio" and audio.decode_wav(url) == raw


def test_preview_enlarges_small_images_with_sharp_pixels():
    from PIL import Image
    import io
    out = mi.preview_png(mf.png_bytes([R, B], 2))
    with Image.open(io.BytesIO(out)) as img:
        # 64x is the largest enlargement, so a 2 x 1 image becomes 128 x 64 with each pixel a solid block
        assert img.size == (128, 64) and img.getpixel((63, 63))[:3] == (255, 0, 0) and img.getpixel((64, 0))[:3] == (0, 0, 255)


# ---- measurement view -------------------------------------------------------------------------------------------

def test_image_view_uses_visible_pixels_as_the_denominator():
    v = mv.measurement_view({"kind": "image_red_blue", "result": "red", "width": 4, "height": 3, "red": 6, "blue": 3,
                             "other": 1, "transparent": 2})
    rows = dict(v["rows"])
    assert rows["Red pixels"].startswith("6 · 60.0% of 10 visible pixels")
    assert rows["Transparent pixels ignored"].startswith("2 ")
    assert [b["share"] for b in v["bars"]] == [0.6, 0.3, 0.1] and v["consistent"]


def test_image_view_with_no_visible_pixels_and_inconsistent_counts():
    v = mv.measurement_view({"kind": "image_red_blue", "result": "none", "width": 2, "height": 2, "red": 0, "blue": 0,
                             "other": 0, "transparent": 4})
    assert dict(v["rows"])["Red pixels"].startswith("0 · n/a") and all(b["share"] == 0 for b in v["bars"])
    bad = mv.measurement_view({"kind": "image_red_blue", "result": "red", "width": 2, "height": 2, "red": 3, "blue": 0,
                               "other": 0, "transparent": 0})
    assert not bad["consistent"] and "INCONSISTENT" in dict(bad["rows"])["Consistency"]
    assert "nr-meas-bad" in mv.measurement_html(bad)


def test_audio_view_states_the_comparison_and_scales_to_the_louder_half():
    v = mv.measurement_view({"kind": "audio_half_rms", "result": "second", "sample_rate": 8000, "frames": 401,
                             "frames_per_half": 200, "middle_omitted": True, "first_energy": 8_000_000,
                             "second_energy": 3_200_000_000, "first_rms": 200.0, "second_rms": 4000.0})
    rows = dict(v["rows"])
    assert "20.00×" in rows["Comparison"] and "middle frame is omitted" in rows["Window per half"]
    assert [b["share"] for b in v["bars"]] == [0.05, 1.0] and rows["Frames"] == "401 (0.050 s)"
    silent = mv.measurement_view({"kind": "audio_half_rms", "result": "silent", "sample_rate": 8000, "frames": 4,
                                  "frames_per_half": 2, "first_rms": 0.0, "second_rms": 0.0})
    assert dict(silent["rows"])["Comparison"] == "no energy in either half" and silent["bars"][0]["share"] == 0


@pytest.mark.parametrize("m", [None, "x", {}, {"kind": "image_red_blue", "red": 1}, {"kind": "video"},
                               {"kind": "image_red_blue", "width": 1, "height": 1, "red": -1, "blue": 0, "other": 2,
                                "transparent": 0},
                               {"kind": "image_red_blue", "width": 1, "height": 1, "red": True, "blue": 0, "other": 0,
                                "transparent": 0},
                               {"kind": "audio_half_rms", "sample_rate": 0, "frames": 2, "frames_per_half": 1,
                                "first_rms": 1, "second_rms": 2},
                               {"kind": "audio_half_rms", "sample_rate": 8000, "frames": 2, "frames_per_half": 1,
                                "first_rms": float("nan"), "second_rms": 2}])
def test_malformed_measurements_are_not_drawn(m):
    assert mv.measurement_view(m) is None


def test_measurement_html_escapes_everything():
    v = mv.measurement_view({"kind": "image_red_blue", "result": "<b>x</b>", "width": 1, "height": 1, "red": 1,
                             "blue": 0, "other": 0, "transparent": 0})
    html = mv.measurement_html(v, source="<script>alert(1)</script>")
    assert "<script>" not in html and "&lt;script&gt;" in html


# ---- pathway ----------------------------------------------------------------------------------------------------

def test_zero_call_media_pathway_reflects_the_recorded_execution(monkeypatch):
    t = real_trace("reliable", {"query": IQ, "image": mf.b64(mf.png_bytes([R] * 6 + [B] * 3))}, monkeypatch)
    g = pg.build(t)
    executed = [n["type"] for n in g["nodes"] if n["seq"] is not None]
    assert executed == ["user_input", "complexity_estimator", "knowledge_assessment", "dynamic_router", "vision",
                        "local_validation", "deterministic_completion", "released_answer"]
    skipped = [n for n in g["nodes"] if n["seq"] is None]
    assert [n["state"] for n in skipped] == ["skipped"] and skipped[0]["type"].startswith("model_")
    tool = next(n for n in g["nodes"] if n["type"] == "vision")
    assert dict(tool["facts"])["Red pixels"].startswith("6 · 66.7% of 9 visible")
    assert [b["text"] for b in tool["measurement"]["bars"]][:2] == ["6 · 66.7%", "3 · 33.3%"]
    val = next(n for n in g["nodes"] if n["type"] == "local_validation")
    facts = dict(val["facts"])
    assert "independent per-pixel recount" in facts["Check 3"] and "measured locally" in facts["Stage time"]
    m = dict((k, v) for k, v, *_ in g["metrics"])
    assert m["Model calls (used / allowed)"] == "0 / 2" and m["Input tokens"] == "0" and m["Estimated cost"] == "$0"


def test_model_backed_media_pathway_has_no_validation_stage(monkeypatch):
    t = real_trace("standard", {"query": AQ, "audio": mf.b64(mf.wav_bytes(mf.halves(200, 4000)), "audio")}, monkeypatch)
    g = pg.build(t)
    types = [n["type"] for n in g["nodes"] if n["seq"] is not None]
    assert "audio" in types and "local_validation" not in types and "deterministic_completion" not in types
    assert any(tp.startswith("model_") for tp in types)
    audio_node = next(n for n in g["nodes"] if n["type"] == "audio")
    assert audio_node["measurement"]["bars"][1]["cls"] == "loud"   # the measurement is shown on the model path too


def test_calculator_completion_is_drawn_as_before(monkeypatch):
    t = real_trace("reliable", {"query": "What is 125 times 8?"}, monkeypatch)
    g = pg.build(t)
    assert t["completion"]["source"] == "calculator"
    assert "local_validation" not in [n["type"] for n in g["nodes"]]


def test_media_completion_without_measurement_still_draws_validation_without_bars():
    t = {"query": IQ, "status": "complete", "stop_code": "accepted", "answer": "Red covers more.",
         "plan": {"steps": [{"kind": "tool", "tool": "vision_red_blue"}], "completion_policy": "deterministic"},
         "steps": [{"step": {"kind": "tool", "tool": "vision_red_blue"}, "status": "ok", "latency_ms": 1.0,
                    "output": "red pixels: 1; blue pixels: 0; result: red"}],
         "completion": {"source": "vision_red_blue", "detail": "red vs blue coverage", "answer": "Red covers more.",
                        "evidence": "x", "validation": ["a", "b"]}}
    g = pg.build(t)
    det = next(n for n in g["nodes"] if n["type"] == "deterministic_completion")
    assert "measurement" not in det and dict(next(n for n in g["nodes"] if n["type"] == "local_validation")["facts"])[
        "Stage time"] == pg.NOT_RECORDED


# ---- client and page ------------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        return self.responses.pop(0)


@pytest.fixture
def http(monkeypatch):
    def install(*responses):
        rec = Recorder(*responses)
        monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(rec))
        return rec
    monkeypatch.delenv("NEUROROUTE_API_URL", raising=False)
    return install


def test_client_sends_the_attachment_only_when_given(http):
    rec = http(httpx.Response(200, json={"steps": [], "status": "complete", "answer": "x"}),
               httpx.Response(200, json={"steps": [], "status": "complete", "answer": "x"}))
    live_client.ask("q")
    live_client.ask("q", image="data:image/png;base64,AAAA")
    assert rec.requests[0] == {"query": "q", "answer_length": "auto"}
    assert rec.requests[1] == {"query": "q", "answer_length": "auto", "image": "data:image/png;base64,AAAA"}


def test_client_422_for_an_attachment_says_check_the_attachment(http):
    http(httpx.Response(422, json={"detail": "image: unsupported image type: only PNG is accepted"}))
    out = live_client.ask("q", image="data:image/png;base64,AAAA")
    assert out.kind == "validation" and "Check the attachment" in out.message and "AAAA" not in out.message


def test_image_mode_without_a_file_sends_nothing(http):
    rec = http()
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.segmented_control(key="input_mode").set_value("Image").run()
    assert "PNG" in " ".join(h.proto.body for h in at.get("html") if hasattr(h, "proto"))
    at.text_area(key="question").input(IQ)
    next(b for b in at.button if b.label == "Ask NeuroRoute").click()
    at.run()
    assert rec.requests == [] and "Attach a PNG image first" in at.warning[0].value


def test_suggested_question_fills_the_box_and_sends_nothing(http):
    rec = http()
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.segmented_control(key="input_mode").set_value("Audio").run()
    at.pills(key="suggest_Audio").set_value(AQ).run()
    assert at.text_area(key="question").value == AQ and at.pills(key="suggest_Audio").value is None
    assert rec.requests == []


def test_switching_mode_clears_a_previous_answer(http):
    rec = http(httpx.Response(200, json={"query": "q", "status": "complete", "answer": "Tokyo.", "steps": []}))
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.text_area(key="question").input("What is the capital of Japan?")
    next(b for b in at.button if b.label == "Ask NeuroRoute").click()
    at.run()
    assert at.success and len(rec.requests) == 1
    at.segmented_control(key="input_mode").set_value("Image").run()
    assert not at.success and "previous answer and pathway were cleared" in " ".join(c.value for c in at.caption)
    assert len(rec.requests) == 1


def test_cleared_note_disappears_when_a_new_answer_arrives(http):
    t = {"query": "q", "status": "complete", "answer": "Tokyo.", "steps": []}
    rec = http(httpx.Response(200, json=t), httpx.Response(200, json=t))
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    at.text_area(key="question").input("What is the capital of Japan?")
    next(b for b in at.button if b.label == "Ask NeuroRoute").click()
    at.run()
    at.segmented_control(key="input_mode").set_value("Image").run()
    at.segmented_control(key="input_mode").set_value("Text").run()
    assert "were cleared" in " ".join(c.value for c in at.caption)
    next(b for b in at.button if b.label == "Ask NeuroRoute").click()
    at.run()
    assert at.success and len(rec.requests) == 2
    assert "were cleared" not in " ".join(c.value for c in at.caption)   # never shown next to a fresh answer
