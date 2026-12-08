"""POST /ask with an image: the vision branch at the public entry point.

Real estimator, router, executor, vision tool, confidence check and budget; only
the model provider is a recording FIXTURE that restates the evidence it was sent
(replies and token counts are fixture data)."""
import base64
import io
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from neuroroute import api
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.tools import vision

S = Settings(groq_api_key="fixture")
Q = "Does red or blue cover more of this image?"
RED, BLUE = (255, 0, 0, 255), (0, 0, 255, 255)


def png_b64(red: int, blue: int, extra: list | None = None) -> str:
    pixels = [RED] * red + [BLUE] * blue + (extra or [])
    img = Image.new("RGBA", (len(pixels), 1))
    img.putdata(pixels)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Recording:
    """FIXTURE provider: records every prompt; restates the vision result it was given,
    or a scripted reply. `override` forces one reply (e.g. a wrong colour)."""

    def __init__(self, override: str | None = None):
        self.override, self.calls = override, []

    def complete(self, model, messages, *, max_tokens, temperature):
        prompt = messages[-1].content
        self.calls.append({"model": model, "system": messages[0].content, "prompt": prompt})
        if self.override:
            return ProviderReply(self.override, 50, 10)
        m = re.search(r"result: (red|blue|tie|none)", prompt)
        if m:
            return ProviderReply(f"{m.group(1).capitalize()} covers more of the image.", 50, 10)
        calc = re.search(r"= (\d+)", prompt)
        return ProviderReply(f"The answer is {calc.group(1)}." if calc else "Leonardo da Vinci.", 50, 10)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def measured(monkeypatch):
    """Count real pixel measurements (the function stays real)."""
    count = {"n": 0}
    real = vision.compare_red_blue

    def counted(png):
        count["n"] += 1
        return real(png)
    monkeypatch.setattr(vision, "compare_red_blue", counted)
    return count


def ask(client, body, provider=None):
    prov = provider or Recording()
    gw = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
    return client.post("/ask", json=body), prov


def tool_step(t):
    return next((s for s in t["steps"] if s["step"]["kind"] == "tool"), None)


# ---- same question, opposite images -------------------------------------------------------------

def test_opposite_images_give_opposite_measured_answers(client, measured):
    results = {}
    for name, image in (("mostly_red", png_b64(6, 3)), ("mostly_blue", png_b64(3, 6))):
        r, prov = ask(client, {"query": Q, "image": image})
        assert r.status_code == 200
        t = r.json()
        step = tool_step(t)
        assert step["step"]["tool"] == "vision_red_blue" and step["status"] == "ok"
        assert "vision: asks whether red or blue covers more of the attached image" in t["estimate"]["reasons"]
        assert [s["step"]["kind"] for s in t["steps"]] == ["tool", "model"]
        assert len(prov.calls) == 1
        # the measured evidence is what the model was sent
        assert f"[Tool result: vision_red_blue]\n{step['output']}" in prov.calls[0]["prompt"]
        results[name] = (step["output"], t["answer"], t["status"], t["assessment"]["decision"])
    assert results["mostly_red"][0].startswith("red pixels: 6; blue pixels: 3;") and "result: red" in results["mostly_red"][0]
    assert results["mostly_blue"][0].startswith("red pixels: 3; blue pixels: 6;") and "result: blue" in results["mostly_blue"][0]
    assert results["mostly_red"][1:] == ("Red covers more of the image.", "complete", "accept")
    assert results["mostly_blue"][1:] == ("Blue covers more of the image.", "complete", "accept")
    assert measured["n"] == 2


def test_transparent_pixels_measured_through_the_api(client):
    # 5 blue + 3 red visible; 4 fully transparent red must not count.
    r, _ = ask(client, {"query": Q, "image": png_b64(3, 5, [(255, 0, 0, 0)] * 4)})
    out = tool_step(r.json())["output"]
    assert "red pixels: 3; blue pixels: 5" in out and "fully transparent pixels ignored: 4" in out
    assert "result: blue" in out


def test_tie_through_the_api(client):
    r, _ = ask(client, {"query": Q, "image": png_b64(4, 4)})
    assert "result: tie" in tool_step(r.json())["output"]


def test_requests_do_not_share_image_state(client):
    first, _ = ask(client, {"query": Q, "image": png_b64(9, 1)})
    second, prov = ask(client, {"query": Q, "image": png_b64(1, 9)})
    assert "result: red" in tool_step(first.json())["output"]
    assert "result: blue" in tool_step(second.json())["output"] and "result: blue" in prov.calls[0]["prompt"]
    assert api.TOOLS["vision_red_blue"] is vision.missing_image  # the shared table never holds image bytes


# ---- the question decides: unrelated text skips vision --------------------------------------------

def test_unrelated_question_with_image_skips_vision(client, measured):
    r, prov = ask(client, {"query": "Who painted the Mona Lisa?", "image": png_b64(6, 3)})
    t = r.json()
    assert r.status_code == 200 and measured["n"] == 0
    assert [(s["step"]["kind"], s["step"]["tier"]) for s in t["steps"]] == [("model", "small")]
    assert not any("vision" in reason for reason in t["estimate"]["reasons"])
    assert "Tool result" not in prov.calls[0]["prompt"] and t["answer"] == "Leonardo da Vinci."


def test_text_only_calculator_flow_unchanged(client, measured):
    r, prov = ask(client, {"query": "What is 1847 * 392?"})
    t = r.json()
    assert [(s["step"]["kind"], s["step"]["tool"]) for s in t["steps"]][0] == ("tool", "calculator")
    assert t["steps"][0]["output"] == "1847 × 392 = 724024" and t["answer"] == "The answer is 724024."
    assert t["status"] == "complete" and measured["n"] == 0
    assert any("matches the calculator result 724024" in x for x in t["assessment"]["reasons"])


# ---- missing and invalid input ------------------------------------------------------------------

def test_image_question_without_image_is_missing_image_with_zero_calls(client, measured):
    r, prov = ask(client, {"query": Q})
    t = r.json()
    assert r.status_code == 200 and len(prov.calls) == 0 and measured["n"] == 0
    # "this image" with nothing attached: ask for the image (no tool run, no model call)
    assert [(s["step"]["kind"], s["status"]) for s in t["steps"]] == [("tool", "skipped"), ("model", "skipped")]
    assert (t["status"], t["stop_code"], t["answer"]) == ("needs_clarification", "needs_clarification", "")
    assert t["clarification"]["code"] == "missing_attachment" and "attach the image" in t["clarification"]["question"]
    assert "no image was attached" in t["stop_reason"]
    assert "no image is attached" in " ".join(t["estimate"]["reasons"])


def test_color_question_without_image_word_or_attachment_stays_text(client, measured):
    r, prov = ask(client, {"query": "Is red or blue more popular as a team colour?"})
    assert [s["step"]["kind"] for s in r.json()["steps"]] == ["model"] and measured["n"] == 0


@pytest.mark.parametrize("image, message", [
    ("not base64!!", "image is not valid base64"),
    (base64.b64encode(b"GIF89a" + b"\0" * 20).decode(), "only PNG"),
    ("data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff").decode(), "only PNG"),
    (base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 40).decode(), "not a readable PNG"),
    ("A" * (vision._MAX_B64_CHARS + 4), "too large"),
], ids=["bad-base64", "gif", "jpeg-url", "corrupt-png", "oversized"])
def test_invalid_image_is_422_before_any_provider_call(client, measured, image, message):
    r, prov = ask(client, {"query": Q, "image": image})
    assert r.status_code == 422 and message in r.json()["detail"]
    assert r.json()["detail"].startswith("image: ")
    assert len(prov.calls) == 0 and measured["n"] == 0
    assert image[:40] not in r.text  # the attachment is not echoed back


def test_oversized_pixels_is_422(client, monkeypatch):
    monkeypatch.setattr(vision, "MAX_PIXELS", 8)
    r, prov = ask(client, {"query": Q, "image": png_b64(6, 6)})
    assert r.status_code == 422 and "12x1 pixels" in r.json()["detail"] and not prov.calls


def test_non_string_image_is_422(client):
    r, prov = ask(client, {"query": Q, "image": 123})
    assert r.status_code == 422 and not prov.calls


def test_invalid_image_is_422_even_without_a_key(client, monkeypatch):
    monkeypatch.setattr(api, "_live_provider", lambda: (_ for _ in ()).throw(RuntimeError("GROQ_API_KEY missing")))
    app.dependency_overrides.clear()
    r = client.post("/ask", json={"query": Q, "image": "%%%"})
    assert r.status_code == 422


# ---- image data stays out of prompts and traces --------------------------------------------------

def test_image_bytes_never_reach_prompt_or_trace(client):
    image = png_b64(6, 3)
    r, prov = ask(client, {"query": Q, "image": image})
    assert image not in r.text and image[:24] not in r.text
    for c in prov.calls:
        assert image[:24] not in c["prompt"] and "iVBOR" not in c["prompt"]  # PNG base64 prefix
    assert "image" not in r.json()["estimate"]["rationale"].replace("attached image", "")


# ---- confidence check keeps the meaning of vision evidence --------------------------------------

def test_wrong_colour_draft_is_rejected_and_escalated(client):
    prov = Recording(override="Blue covers more of the image.")
    r, _ = ask(client, {"query": Q, "image": png_b64(6, 3)}, provider=prov)
    t = r.json()
    first = next(s for s in t["steps"] if s["step"]["kind"] == "model")
    assert first["assessment"]["decision"] == "escalate"
    assert any("vision mismatch: draft concludes 'blue' but the pixel count gave 'red'" in x
               for x in first["assessment"]["reasons"])
    assert t["status"] != "complete" and t["answer"] == ""  # always wrong -> never released


@pytest.mark.parametrize("draft, claim", [
    ("Red covers more of the image (6 red vs 3 blue pixels).", "red"),
    ("More blue than red.", "blue"),
    ("It is a tie: red and blue each cover 4 pixels.", "tie"),
    ("Neither: no red or blue pixels.", "none"),
    ("Blue is visible. Red covers more overall.", "red"),
    ("Red and blue both appear.", None),
    ("Red does not cover more.", None),
    # direction, negated ties and clause binding (fresh wording)
    ("Blue occupies less of the picture than red.", "red"),
    ("Red has fewer pixels than blue.", "blue"),
    ("Comparing blue with red, red takes up more.", "red"),
    ("There are more blue pixels than red ones.", "blue"),
    ("The colours are not equal.", None),
    ("This one isn't tied.", None),
    ("It isn't a tie; blue covers more.", "blue"),
    ("Red and blue are equal, but red covers more.", None),
    ("Neither colour covers more.", None),
])
def test_draft_colour_reading(draft, claim):
    from neuroroute.confidence import draft_colour
    assert draft_colour(draft)[0] == claim


# ---- regressions from independent review (through POST /ask) ---------------------------------------

class Script:
    """FIXTURE provider replying with a scripted sequence of drafts (last one repeats)."""

    def __init__(self, *drafts):
        self.drafts, self.calls = list(drafts), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "prompt": messages[-1].content})
        return ProviderReply(self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0], 50, 10)


def model_steps(t):
    return [s for s in t["steps"] if s["step"]["kind"] == "model"]


@pytest.mark.parametrize("red, blue, draft, measured", [
    (4, 2, "Red covers less of the image.", "red"),
    (4, 2, "Between red and blue, blue covers more.", "red"),
    (2, 2, "It is not a tie.", "tie"),
    (5, 3, "Blue takes up more of the picture than red.", "red"),       # fresh wording
    (3, 3, "These two colours are not evenly split.", "tie"),           # fresh wording
], ids=["red-less", "between-blue", "not-a-tie", "fresh-blue-more", "fresh-not-even"])
def test_wrong_or_unclear_vision_draft_is_never_released(client, red, blue, draft, measured):
    r, prov = ask(client, {"query": Q, "image": png_b64(red, blue)}, provider=Script(draft))
    t = r.json()
    assert f"result: {measured}" in tool_step(t)["output"]
    first = model_steps(t)[0]
    assert first["assessment"]["decision"] == "escalate"
    assert any(("vision mismatch" in x) or ("vision tool measured" in x) for x in first["assessment"]["reasons"])
    assert t["answer"] == "" and t["status"] != "complete" and len(prov.calls) == 2  # budget: 2 calls, none released


def test_later_correct_draft_can_pass(client):
    r, prov = ask(client, {"query": Q, "image": png_b64(4, 2)},
                  provider=Script("Between red and blue, blue covers more.", "Red covers more of the image."))
    t = r.json()
    first, second = model_steps(t)
    assert (first["assessment"]["decision"], second["assessment"]["decision"]) == ("escalate", "accept")
    assert (t["status"], t["answer"], t["escalations"]) == ("complete", "Red covers more of the image.", 1)


@pytest.mark.parametrize("red, blue, extra, draft", [
    (2, 4, [], "Between red and blue, blue covers more."),
    (4, 2, [], "Red covers more."),
    (2, 2, [], "It is a tie: red and blue each cover 2 pixels."),
    (0, 0, [(128, 128, 128, 255)] * 3, "Neither: the image has no red or blue pixels under the counting rule."),
], ids=["blue-majority", "red-majority", "tie", "no-qualifying"])
def test_correct_vision_drafts_accepted_first_time(client, red, blue, extra, draft):
    r, prov = ask(client, {"query": Q, "image": png_b64(red, blue, extra)}, provider=Script(draft))
    t = r.json()
    assert model_steps(t)[0]["assessment"]["decision"] == "accept"
    assert (t["status"], t["answer"], len(prov.calls)) == ("complete", draft, 1)


@pytest.mark.parametrize("query", [
    "Is red wine more expensive than blue cheese?",
    "Is the red team or the blue team more popular this season?",
    "Are red apples more common than blue berries?",
])
def test_price_or_popularity_comparison_with_image_takes_text_route(client, measured, query):
    r, prov = ask(client, {"query": query, "image": png_b64(4, 2)})
    t = r.json()
    assert [s["step"]["kind"] for s in t["steps"]] == ["model"] and measured["n"] == 0
    assert all("vision_red_blue" not in c["prompt"] for c in prov.calls)
    assert not any("vision" in x for x in t["estimate"]["reasons"])


@pytest.mark.parametrize("query", [
    "Does red or blue cover more of this image?",
    "Are there more red or blue pixels?",
    "Which takes up a bigger area here, red or blue?",
])
def test_coverage_questions_still_route_to_vision(client, measured, query):
    r, _ = ask(client, {"query": query, "image": png_b64(4, 2)})
    assert tool_step(r.json())["step"]["tool"] == "vision_red_blue" and measured["n"] == 1


@pytest.mark.parametrize("body, field", [
    ({"image": "IMAGE"}, "query"),
    ({"query": Q, "image": ["IMAGE"]}, "image"),
    ({"query": Q, "image": {"data": "IMAGE"}}, "image"),
], ids=["missing-query", "image-as-list", "image-as-object"])
def test_structural_422_names_field_and_never_echoes_image(client, measured, body, field):
    image = png_b64(4, 2)
    body = {k: (image if v == "IMAGE" else [image] if v == ["IMAGE"] else {"data": image} if isinstance(v, dict) else v)
            for k, v in body.items()}
    r, prov = ask(client, body)
    assert r.status_code == 422
    assert any(e["loc"][-1] == field for e in r.json()["detail"])
    assert image not in r.text and image[:16] not in r.text and '"input"' not in r.text
    assert len(prov.calls) == 0 and measured["n"] == 0


def test_tier_validation_keeps_default_response(client):
    r = client.post("/tier", json={"query": "x", "tier": "huge"})
    assert r.status_code == 422 and r.json()["detail"][0]["input"] == "huge"  # FastAPI default, unchanged
