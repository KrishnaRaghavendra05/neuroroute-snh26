"""Synthetic PNG / WAV builders for the media tests, with EXPECTED results computed here, independently of
neuroroute (classification and energies are re-derived from the generated pixels / samples, not from the tools)."""
from __future__ import annotations

import base64
import io
import struct
import wave
import zlib

from PIL import Image


# ---- images ---------------------------------------------------------------------------------------------------

def classify(px: tuple) -> str:
    """The documented rule, written out independently: alpha 0 ignored; red if R is strictly the largest channel,
    blue if B is; anything else is other."""
    r, g, b, a = px if len(px) == 4 else (*px, 255)
    if a == 0:
        return "transparent"
    if r > g and r > b:
        return "red"
    if b > r and b > g:
        return "blue"
    return "other"


def expect_image(pixels: list[tuple]) -> dict:
    c = {"red": 0, "blue": 0, "other": 0, "transparent": 0}
    for p in pixels:
        c[classify(p)] += 1
    red, blue = c["red"], c["blue"]
    c["result"] = "none" if red == blue == 0 else "tie" if red == blue else "red" if red > blue else "blue"
    return c


def png_bytes(pixels: list[tuple], width: int | None = None, mode: str = "RGBA") -> bytes:
    width = width or len(pixels)
    height = len(pixels) // width
    assert width * height == len(pixels)
    img = Image.new("RGBA", (width, height))
    img.putdata([p if len(p) == 4 else (*p, 255) for p in pixels])
    if mode != "RGBA":
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def pad_png(raw: bytes, total: int) -> bytes:
    """Insert a valid tEXt chunk before IEND so the file is exactly `total` bytes (image unchanged)."""
    iend = raw.rindex(b"IEND") - 4
    room = total - len(raw) - 12
    assert room >= 2, "file already too large to pad"
    data = b"c\x00" + b"x" * (room - 2)
    chunk = struct.pack(">I", len(data)) + b"tEXt" + data + struct.pack(">I", zlib.crc32(b"tEXt" + data) & 0xFFFFFFFF)
    out = raw[:iend] + chunk + raw[iend:]
    assert len(out) == total
    return out


def b64(raw: bytes, kind: str = "image") -> str:
    mime = "image/png" if kind == "image" else "audio/wav"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


# ---- audio ----------------------------------------------------------------------------------------------------

def wav_bytes(samples: list[int], rate: int = 8000, channels: int = 1, width: int = 2, extra_chunk: bytes = b"") -> bytes:
    if width == 2 and channels == 1:
        data = struct.pack(f"<{len(samples)}h", *samples)
    else:
        data = bytes(len(samples) * width * channels)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(data)
    raw = buf.getvalue()
    if extra_chunk:  # an unknown chunk before 'data' (readers must skip it); RIFF size fixed up
        i = raw.index(b"data")
        raw = raw[:i] + extra_chunk + raw[i:]
        raw = raw[:4] + struct.pack("<I", len(raw) - 8) + raw[8:]
    return raw


def junk_chunk(size: int) -> bytes:
    return b"JUNK" + struct.pack("<I", size) + b"\x00" * size + (b"\x00" if size % 2 else b"")


def expect_audio(samples: list[int], rate: int = 8000) -> dict:
    n = len(samples)
    half = n // 2
    e1 = sum(x * x for x in samples[:half])
    e2 = sum(x * x for x in samples[n - half:])
    result = ("silent" if e1 == 0 else "equal") if e1 == e2 else "first" if e1 > e2 else "second"
    return {"frames": n, "half": half, "e1": e1, "e2": e2, "rate": rate, "result": result,
            "rms1": round((e1 / half) ** 0.5, 2), "rms2": round((e2 / half) ** 0.5, 2)}


def halves(first: int, second: int, n: int = 400, alternate: bool = True) -> list[int]:
    """n samples: the first n//2 at amplitude `first`, the rest at `second` (alternating sign when asked)."""
    h = n // 2
    sign = (lambda i: 1 if i % 2 else -1) if alternate else (lambda i: 1)
    out = [first * sign(i) for i in range(h)] + [second * sign(i) for i in range(n - h)]
    assert all(-32768 <= x <= 32767 for x in out), "outside the 16-bit sample range"
    return out
