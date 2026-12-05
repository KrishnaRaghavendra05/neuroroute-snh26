"""Offline vision tool: exact red/blue pixel counts on small in-memory PNGs."""
import base64
import io

import pytest
from PIL import Image

from neuroroute.tools import vision

RED, BLUE, GREEN, GREY = (255, 0, 0, 255), (0, 0, 255, 255), (0, 200, 0, 255), (128, 128, 128, 255)


def png(pixels: list[tuple], width: int | None = None, mode: str = "RGBA") -> bytes:
    """A width x height PNG from a flat pixel list (row-major)."""
    width = width or len(pixels)
    img = Image.new(mode, (width, len(pixels) // width))
    img.putdata(pixels)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def result(r):
    return r.output.rsplit("result: ", 1)[1].split(" ", 1)[0]


# ---- the counting rule -----------------------------------------------------------------------------

def test_red_majority():
    r = vision.compare_red_blue(png([RED] * 6 + [BLUE] * 3 + [GREY]))
    assert r.status == "ok"
    assert r.output.startswith("red pixels: 6; blue pixels: 3; other visible pixels: 1; fully transparent pixels ignored: 0")
    assert result(r) == "red"


def test_swapping_red_and_blue_areas_reverses_the_result():
    a = png([RED] * 6 + [BLUE] * 3 + [GREY], width=5)
    b = png([BLUE] * 6 + [RED] * 3 + [GREY], width=5)
    ra, rb = vision.compare_red_blue(a), vision.compare_red_blue(b)
    assert (result(ra), result(rb)) == ("red", "blue")
    assert "red pixels: 6; blue pixels: 3" in ra.output and "red pixels: 3; blue pixels: 6" in rb.output


def test_tie():
    r = vision.compare_red_blue(png([RED] * 4 + [BLUE] * 4 + [GREEN] * 2))
    assert result(r) == "tie" and "red pixels: 4; blue pixels: 4" in r.output


def test_no_qualifying_pixels():
    r = vision.compare_red_blue(png([GREY] * 3 + [GREEN] * 2 + [(10, 10, 10, 0)]))
    assert result(r) == "none" and "no qualifying red or blue pixels" in r.output


def test_fully_transparent_red_does_not_change_the_winner():
    # 5 visible blue vs 3 visible red; 4 more red pixels are fully transparent.
    pixels = [BLUE] * 5 + [RED] * 3 + [(255, 0, 0, 0)] * 4
    r = vision.compare_red_blue(png(pixels, width=4))
    assert result(r) == "blue"  # counting the transparent red would make it 7 red vs 5 blue
    assert "red pixels: 3; blue pixels: 5" in r.output and "fully transparent pixels ignored: 4" in r.output


def test_partially_transparent_pixels_count_by_rgb():
    r = vision.compare_red_blue(png([(255, 0, 0, 1), (255, 0, 0, 128), BLUE]))
    assert "red pixels: 2; blue pixels: 1" in r.output and result(r) == "red"


@pytest.mark.parametrize("pixel, bucket", [
    ((200, 199, 0, 255), "red"),      # R strictly greatest
    ((200, 200, 0, 255), "other"),    # R ties G: neither
    ((0, 199, 200, 255), "blue"),
    ((100, 0, 100, 255), "other"),    # R ties B: neither
    ((0, 255, 0, 255), "other"),
])
def test_strict_channel_rule(pixel, bucket):
    red, blue, other, _ = vision.count_red_blue(png([pixel]))
    assert {"red": red, "blue": blue, "other": other}[bucket] == 1


def test_rgb_and_palette_pngs_supported():
    assert result(vision.compare_red_blue(png([(255, 0, 0)] * 2 + [(0, 0, 255)], mode="RGB"))) == "red"
    img = Image.new("P", (3, 1))
    img.putpalette([0, 0, 255, 255, 0, 0] + [0] * 762)
    img.putdata([0, 0, 1])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    assert result(vision.compare_red_blue(buf.getvalue())) == "blue"


def test_evidence_contains_no_image_data():
    data = png([RED] * 3)
    out = vision.compare_red_blue(data).output
    assert b64(data) not in out and "PNG" not in out


# ---- attachment validation ------------------------------------------------------------------------

def test_decode_valid_png_and_data_url():
    data = png([RED, BLUE])
    assert vision.decode_png(b64(data)) == data
    assert vision.decode_png("data:image/png;base64," + b64(data)) == data


@pytest.mark.parametrize("text, message", [
    ("not base64!!", "not valid base64"),
    ("", "empty"),
    (b64(b"GIF89a" + b"\x00" * 20), "only PNG"),
    ("data:image/jpeg;base64," + b64(b"\xff\xd8\xff"), "only PNG"),
    (b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30), "not a readable PNG"),
])
def test_decode_rejects_bad_attachments(text, message):
    with pytest.raises(vision.ImageError, match=message):
        vision.decode_png(text)


def test_decode_rejects_oversized_bytes(monkeypatch):
    monkeypatch.setattr(vision, "MAX_IMAGE_BYTES", 50)
    with pytest.raises(vision.ImageError, match=r"too large: \d+ bytes \(limit 50\)"):
        vision.decode_png(b64(png([RED] * 400, width=20)))


@pytest.mark.parametrize("width, height, limit", [(1100, 1, "MAX_SIDE"), (40, 40, "MAX_PIXELS")])
def test_decode_rejects_oversized_dimensions(monkeypatch, width, height, limit):
    monkeypatch.setattr(vision, limit, 1000)
    with pytest.raises(vision.ImageError, match=rf"too large: {width}x{height} pixels"):
        vision.decode_png(b64(png([RED] * (width * height), width=width)))


def test_oversized_base64_rejected_before_decoding():
    with pytest.raises(vision.ImageError, match="too large"):
        vision.decode_png("A" * (vision._MAX_B64_CHARS + 4))


def test_missing_image_handler_and_request_local_binding():
    assert vision.missing_image("q", []).status == "error"
    red, blue = vision.image_handler(png([RED] * 2)), vision.image_handler(png([BLUE] * 2))
    assert result(red("q", [])) == "red" and result(blue("q", [])) == "blue"
