"""Live Ask attachments: inspect an uploaded PNG or WAV before anything is sent. Pure Python: no Streamlit, no
network, no neuroroute imports (the limits mirror neuroroute.tools.vision / audio; a test keeps them equal).

    info = inspect("image", raw_bytes, "chart.png")   # Attachment: ok + readable error + properties
    body_field, data_url = payload(info, raw_bytes)    # ("image", "data:image/png;base64,...")

The backend validates again (POST /ask answers 422 with its own message); this check only lets the page
explain a problem before sending. Bytes are never stored here: the caller keeps them for one request only.
"""
from __future__ import annotations

import base64
import hashlib
import io
import struct
import wave
from dataclasses import dataclass, field

# Same limits as the backend (neuroroute/tools/vision.py, neuroroute/tools/audio.py).
MAX_IMAGE_BYTES = 1_000_000
MAX_PIXELS = 1_000_000
MAX_SIDE = 4096
MAX_AUDIO_BYTES = 2_000_000
MAX_FRAMES = 960_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

MODES = ("Text", "Image", "Audio")
KIND = {"Image": "image", "Audio": "audio"}
EXTENSIONS = {"image": ["png"], "audio": ["wav"]}

CAPABILITIES = {
    "Text": "Ask any question. NeuroRoute estimates its complexity, picks a route and shows every step it took.",
    "Image": ("Upload a PNG and ask whether red or blue covers more of it. The vision tool counts every pixel: red "
              "when red is its strongest channel, blue when blue is, everything else is 'other'; fully transparent "
              f"pixels are ignored. PNG only, up to {MAX_IMAGE_BYTES:,} bytes, {MAX_PIXELS:,} pixels and {MAX_SIDE:,} "
              "px per side. Other questions about the picture are answered by a model, which never sees the image."),
    "Audio": ("Upload a WAV and ask which half is louder. The audio tool splits the clip into two equal halves and "
              "compares their RMS amplitude, exactly. Mono 16-bit PCM WAV, 2 to "
              f"{MAX_FRAMES:,} frames, up to {MAX_AUDIO_BYTES:,} bytes. Use only recordings you own or are allowed "
              "to use; speech, tones and other non-musical audio. Other questions about the sound are answered by "
              "a model, which never hears it."),
}
SUGGESTIONS = {
    "Text": ["What is 2359 * 47?", "What is the chemical symbol for gold?",
             "How many integers from 1 to 100 inclusive are divisible by 7?", "Who painted the Mona Lisa?",
             "Which countries border Switzerland?"],
    "Image": ["Does red or blue cover more of this image?", "Which colour covers more area, red or blue?",
              "Does red or blue cover more of this image, and why?"],
    "Audio": ["Which half of this recording is louder?", "Is the first or second half of the recording louder?",
              "Which half of this recording is louder, and what could cause that?"],
}
PLACEHOLDER = {"Text": "e.g. What is the capital of Japan? Reply in one sentence.",
               "Image": "e.g. Does red or blue cover more of this image?",
               "Audio": "e.g. Which half of this recording is louder?"}


@dataclass(frozen=True)
class Attachment:
    kind: str                     # image | audio
    name: str
    size: int
    digest: str                   # sha256 of the bytes (identifies the file; never the content)
    ok: bool
    error: str = ""
    props: list[tuple[str, str]] = field(default_factory=list)

    @property
    def short(self) -> str:
        return self.digest[:12]

    def summary(self) -> dict:
        """What the page keeps with a result: no bytes."""
        return {"kind": self.kind, "name": self.name, "size": self.size, "digest": self.short,
                "props": list(self.props)}


def _size(n: int) -> str:
    return f"{n:,} bytes" if n < 10_000 else f"{n / 1000:,.1f} kB ({n:,} bytes)"


def inspect(kind: str, raw: bytes, name: str = "") -> Attachment:
    digest = hashlib.sha256(raw).hexdigest()
    base = dict(kind=kind, name=name or "attachment", size=len(raw), digest=digest)
    try:
        props = _png(raw) if kind == "image" else _wav(raw)
    except ValueError as e:
        return Attachment(ok=False, error=str(e), props=[("File size", _size(len(raw)))], **base)
    return Attachment(ok=True, props=[("File size", _size(len(raw)))] + props, **base)


def _png(raw: bytes) -> list[tuple[str, str]]:
    from PIL import Image, UnidentifiedImageError
    if not raw:
        raise ValueError("The file is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"The image is too large: {len(raw):,} bytes. The limit is {MAX_IMAGE_BYTES:,} bytes.")
    if not raw.startswith(PNG_SIGNATURE):
        raise ValueError("This is not a PNG file (its first bytes are not the PNG signature). Only PNG images are "
                         "supported.")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w > MAX_SIDE or h > MAX_SIDE or w * h > MAX_PIXELS:
                raise ValueError(f"The image is too large: {w:,} × {h:,} pixels. The limit is {MAX_PIXELS:,} pixels "
                                 f"and {MAX_SIDE:,} per side.")
            mode = img.mode
            alpha = ("yes (transparent pixels are ignored)" if (mode in ("RGBA", "LA", "PA") or "transparency" in img.info)
                     else "no (every pixel is visible)")
            img.load()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("The PNG could not be read: the file is damaged or incomplete.") from None
    return [("Dimensions", f"{w:,} × {h:,} px ({w * h:,} pixels)"), ("Colour mode", mode),
            ("Alpha channel", alpha)]


def _wav(raw: bytes) -> list[tuple[str, str]]:
    if not raw:
        raise ValueError("The file is empty.")
    if len(raw) > MAX_AUDIO_BYTES:
        raise ValueError(f"The recording is too large: {len(raw):,} bytes. The limit is {MAX_AUDIO_BYTES:,} bytes.")
    if not (raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"):
        raise ValueError("This is not a WAV file (no RIFF/WAVE header). Only WAV recordings are supported.")
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            ch, width, rate, n, comp = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes(), w.getcomptype()
            data = w.readframes(n)
    except (wave.Error, EOFError, OSError, ValueError, struct.error):
        raise ValueError("The WAV could not be read. Only uncompressed PCM WAV is supported.") from None
    if comp != "NONE":
        raise ValueError("The WAV is compressed. Only uncompressed PCM WAV is supported.")
    if ch != 1:
        raise ValueError(f"The recording has {ch} channels. Only mono recordings are supported.")
    if width != 2:
        raise ValueError(f"The recording uses {8 * width}-bit samples. Only 16-bit samples are supported.")
    if n > MAX_FRAMES:
        raise ValueError(f"The recording is too long: {n:,} frames. The limit is {MAX_FRAMES:,} frames.")
    if len(data) != 2 * n:
        raise ValueError(f"The recording is truncated: its header declares {n:,} frames but only "
                         f"{len(data) // 2:,} are present.")
    if n < 2:
        raise ValueError(f"The recording is too short: {n} frame(s). At least 2 are needed.")
    return [("Sample rate", f"{rate:,} Hz"), ("Channels", "1 (mono)"), ("Bit depth", "16-bit PCM"),
            ("Frames", f"{n:,}"), ("Duration", f"{n / rate:.3f} s" if rate else "unknown")]


def payload(info: Attachment, raw: bytes) -> tuple[str, str]:
    """(POST /ask field, data URL) for a valid attachment."""
    if not info.ok:
        raise ValueError("invalid attachment")
    mime = "image/png" if info.kind == "image" else "audio/wav"
    return info.kind, f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def preview_png(raw: bytes, target: int = 240) -> bytes:
    """A display copy of a small image, enlarged with nearest-neighbour so single pixels stay visible."""
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGBA")
        w, h = img.size
        k = max(1, min(target // max(w, h, 1), 64))
        if k > 1:
            img = img.resize((w * k, h * k), Image.NEAREST)
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()
