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

from neuroroute.schemas import MediaMeasurement, ToolResult

TOOL_NAME = "vision_red_blue"
MAX_IMAGE_BYTES = 1_000_000        # decoded PNG size
MAX_PIXELS = 1_000_000             # width x height
MAX_SIDE = 4096                    # either dimension
HISTOGRAM_COLOURS = 4096           # count_red_blue: use the colour histogram up to this many distinct colours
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
    """(red, blue, other visible, fully transparent) pixel counts. Pillow's C colour histogram (getcolors) gives
    each distinct RGBA value once with its pixel count, so the rule runs once per colour instead of per pixel
    (same rule, same counts) when the image has at most HISTOGRAM_COLOURS distinct colours."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
    # Few distinct colours (drawings, charts): Pillow's C histogram, one rule check per colour. Many (photos, noise):
    # one rule check per pixel. Both apply the same rule to every pixel exactly once.
    colours = rgba.getcolors(HISTOGRAM_COLOURS)
    if colours is None:
        pixels = getattr(rgba, "get_flattened_data", None) or rgba.getdata  # Pillow 12 renamed getdata
        colours = ((1, p) for p in pixels())
    red = blue = other = transparent = 0
    for n, (r, g, b, a) in colours:
        if a == 0:
            transparent += n
        elif r > g and r > b:
            red += n
        elif b > r and b > g:
            blue += n
        else:
            other += n
    return red, blue, other, transparent


def image_size(png_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png_bytes)) as img:
        return img.size


def result_of(red: int, blue: int) -> str:
    """The module rule's verdict for two qualifying-pixel counts."""
    return "none" if red == blue == 0 else "tie" if red == blue else "red" if red > blue else "blue"


def recount_red_blue(png_bytes: bytes) -> tuple[int, int, int]:
    """INDEPENDENT recount of (red, blue, fully transparent) with numpy array comparisons over every pixel, instead
    of count_red_blue's per-colour histogram. Used by neuroroute.deterministic to validate a measurement before
    any answer is released without a model."""
    import numpy as np
    with Image.open(io.BytesIO(png_bytes)) as img:
        px = np.asarray(img.convert("RGBA"), dtype=np.int16)
    r, g, b, a = px[..., 0], px[..., 1], px[..., 2], px[..., 3]
    visible = a > 0
    red = int(np.count_nonzero(visible & (r > g) & (r > b)))
    blue = int(np.count_nonzero(visible & (b > r) & (b > g)))
    return red, blue, int(np.count_nonzero(~visible))


def compare_red_blue(png_bytes: bytes) -> ToolResult:
    """Measure which of red or blue covers more visible pixels (see module rule)."""
    try:
        red, blue, other, transparent = count_red_blue(png_bytes)
        width, height = image_size(png_bytes)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        return ToolResult(status="error", detail=f"could not read image: {type(e).__name__}")
    result = result_of(red, blue)
    if result == "none":
        summary = "no qualifying red or blue pixels"
    elif result == "tie":
        summary = f"red and blue cover the same number of pixels ({red})"
    elif result == "red":
        summary = f"red covers more ({red} red vs {blue} blue pixels)"
    else:
        summary = f"blue covers more ({blue} blue vs {red} red pixels)"
    return ToolResult(status="ok", output=(
        f"red pixels: {red}; blue pixels: {blue}; other visible pixels: {other}; "
        f"fully transparent pixels ignored: {transparent}; result: {result} ({summary})"),
        measurement=MediaMeasurement(kind="image_red_blue", result=result, width=width, height=height, red=red,
                                     blue=blue, other=other, transparent=transparent))


def missing_image(query: str, passages) -> ToolResult:
    """Default handler when a request needs the vision tool but attached no image."""
    return ToolResult(status="error", detail=(
        "missing image: the question asks about an attached image, but the request has no 'image' "
        "(send a base64 PNG in the 'image' field)"))


def image_handler(png_bytes: bytes):
    """Request-local tool handler bound to this request's validated PNG bytes. `handle.recheck()` is the
    independent recount of the same bytes (deterministic completion validation); nothing is stored."""
    def handle(query: str, passages) -> ToolResult:
        return compare_red_blue(png_bytes)
    handle.recheck = lambda: recount_red_blue(png_bytes)
    return handle
