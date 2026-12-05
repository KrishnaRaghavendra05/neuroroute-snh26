"""Offline vision tool: does red or blue cover more of a PNG?

    from neuroroute.tools.vision import compare_red_blue, decode_png
    png = decode_png(base64_text)            # validated bytes, or ImageError
    result = compare_red_blue(png)           # ToolResult with counts + result

Rule (exact, per pixel, after converting to 8-bit RGBA):
  * fully transparent (alpha == 0): ignored, counts toward nothing;
  * red:  R > G and R > B
  * blue: B > R and B > G
  * every other visible pixel (greys, greens, ties between channels) counts
    toward neither colour.
  Partially transparent pixels (alpha 1-255) are visible: they are classified
  by their RGB values like opaque pixels, and each counts as one whole pixel
  (alpha does not weight the count).
Result: "red" or "blue" (strictly more qualifying pixels), "tie" (equal and
non-zero), or "none" (no qualifying red or blue pixels).

Pure and request-local: the caller passes the bytes; nothing is cached or
logged, and the evidence text never contains image data.
"""
from __future__ import annotations

import base64
import binascii
import io

from PIL import Image, UnidentifiedImageError

from neuroroute.schemas import ToolResult

TOOL_NAME = "vision_red_blue"
MAX_IMAGE_BYTES = 1_000_000        # decoded PNG size
MAX_PIXELS = 1_000_000             # width x height
MAX_SIDE = 4096                    # either dimension
_MAX_B64_CHARS = (MAX_IMAGE_BYTES + 2) // 3 * 4
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageError(ValueError):
    """The attachment is malformed, too large, or not a supported PNG."""


def decode_png(data: str) -> bytes:
    """Validate a base64 PNG attachment and return its bytes. Raises ImageError.
    Accepts plain base64 or a data URL ("data:image/png;base64,...")."""
    text = data.strip()
    if text.startswith("data:"):
        header, sep, text = text.partition(",")
        if not sep or header.lower() != "data:image/png;base64":
            raise ImageError("unsupported attachment: only PNG images (data:image/png;base64,...) are accepted")
    if len(text) > _MAX_B64_CHARS:
        raise ImageError(f"image is too large: at most {MAX_IMAGE_BYTES:,} bytes of PNG data")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("image is not valid base64") from None
    if not raw:
        raise ImageError("image is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageError(f"image is too large: {len(raw):,} bytes (limit {MAX_IMAGE_BYTES:,})")
    if not raw.startswith(PNG_SIGNATURE):
        raise ImageError("unsupported image type: only PNG is accepted")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise ImageError("unsupported image type: only PNG is accepted")
            w, h = img.size  # read from the header, before decoding any pixels
            if w > MAX_SIDE or h > MAX_SIDE or w * h > MAX_PIXELS:
                raise ImageError(f"image is too large: {w}x{h} pixels (limit {MAX_PIXELS:,} pixels, "
                                 f"{MAX_SIDE} per side)")
            img.load()  # full decode: catches truncated or corrupt data
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ImageError("image is not a readable PNG") from None
    return raw


def count_red_blue(png_bytes: bytes) -> tuple[int, int, int, int]:
    """(red, blue, other visible, fully transparent) pixel counts."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
    red = blue = other = transparent = 0
    pixels = getattr(rgba, "get_flattened_data", None) or rgba.getdata  # Pillow 12 renamed getdata
    for r, g, b, a in pixels():
        if a == 0:
            transparent += 1
        elif r > g and r > b:
            red += 1
        elif b > r and b > g:
            blue += 1
        else:
            other += 1
    return red, blue, other, transparent


def compare_red_blue(png_bytes: bytes) -> ToolResult:
    """Measure which of red or blue covers more visible pixels (see module rule)."""
    try:
        red, blue, other, transparent = count_red_blue(png_bytes)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        return ToolResult(status="error", detail=f"could not read image: {type(e).__name__}")
    if red == blue == 0:
        result, summary = "none", "no qualifying red or blue pixels"
    elif red == blue:
        result, summary = "tie", f"red and blue cover the same number of pixels ({red})"
    elif red > blue:
        result, summary = "red", f"red covers more ({red} red vs {blue} blue pixels)"
    else:
        result, summary = "blue", f"blue covers more ({blue} blue vs {red} red pixels)"
    return ToolResult(status="ok", output=(
        f"red pixels: {red}; blue pixels: {blue}; other visible pixels: {other}; "
        f"fully transparent pixels ignored: {transparent}; result: {result} ({summary})"))


def missing_image(query: str, passages) -> ToolResult:
    """Default handler when a request needs the vision tool but attached no image."""
    return ToolResult(status="error", detail=(
        "missing image: the question asks about an attached image, but the request has no 'image' "
        "(send a base64 PNG in the 'image' field)"))


def image_handler(png_bytes: bytes):
    """Request-local tool handler bound to this request's validated PNG bytes."""
    def handle(query: str, passages) -> ToolResult:
        return compare_red_blue(png_bytes)
    return handle
