"""Offline audio tool: which half of a recording is louder? (standard library only)

    from neuroroute.tools.audio import compare_half_levels, decode_wav
    wav = decode_wav(base64_text)            # validated bytes, or AudioError
    result = compare_half_levels(wav)        # ToolResult with RMS levels + result

Supported format (anything else is rejected): an uncompressed RIFF/WAVE file,
PCM, mono, signed 16-bit little-endian samples, with at least two frames and
all declared sample data present.

"Louder" means higher RMS amplitude, in raw sample units (0..32768):
  * the recording is split into two equal-length windows of n // 2 frames;
    when the frame count is odd the single middle frame is omitted;
  * each window's energy is the exact integer sum of squared samples, and the
    two sums are compared before any rounding (so equal energies tie exactly);
  * reported RMS = sqrt(sum of squares / frames per half), rounded to 2 places.
Result: "first" or "second" (strictly more energy), "equal" (same non-zero
energy), or "silent" (both windows all zero). Averaging the waveform itself is
NOT used: alternating +/- samples average to 0 but are loud.

Pure and request-local: the caller passes the bytes; nothing is cached or
logged, and the evidence text never contains audio data.
"""
from __future__ import annotations

import base64
import binascii
import io
import math
import sys
import wave
from array import array

from neuroroute.schemas import ToolResult

TOOL_NAME = "audio_half_levels"
MAX_AUDIO_BYTES = 2_000_000        # decoded WAV size
MAX_FRAMES = 960_000               # e.g. 20 s at 48 kHz
_MAX_B64_CHARS = (MAX_AUDIO_BYTES + 2) // 3 * 4
ANSWER_CONVENTION = ("Answer format: one line 'Louder half: first', 'second', 'equal' or 'silent', "
                     "optionally followed by the RMS values in parentheses, and no other text.")


class AudioError(ValueError):
    """The attachment is malformed, too large, or not a supported WAV."""


def _read(wav_bytes: bytes) -> array:
    """Mono 16-bit PCM samples as a signed array. Raises AudioError."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            if w.getcomptype() != "NONE":
                raise AudioError("unsupported audio: only uncompressed PCM WAV is accepted")
            if w.getnchannels() != 1:
                raise AudioError(f"unsupported audio: only mono is accepted (got {w.getnchannels()} channels)")
            if w.getsampwidth() != 2:
                raise AudioError(f"unsupported audio: only 16-bit samples are accepted "
                                 f"(got {8 * w.getsampwidth()}-bit)")
            n = w.getnframes()
            if n > MAX_FRAMES:
                raise AudioError(f"audio is too long: {n:,} frames (limit {MAX_FRAMES:,})")
            data = w.readframes(n)
    except AudioError:
        raise
    except (wave.Error, EOFError, OSError, ValueError):
        raise AudioError("audio is not a readable WAV (RIFF/WAVE PCM) file") from None
    if len(data) != 2 * n:
        raise AudioError(f"audio is truncated: header declares {n:,} frames but only "
                         f"{len(data) // 2:,} are present")
    if n < 2:
        raise AudioError(f"audio is too short: {n} frame(s), at least 2 are needed")
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder == "big":
        samples.byteswap()  # WAV samples are little-endian
    return samples


def decode_wav(data: str) -> bytes:
    """Validate a base64 WAV attachment and return its bytes. Raises AudioError.
    Accepts plain base64 or a data URL ("data:audio/wav;base64,...")."""
    text = data.strip()
    if text.startswith("data:"):
        header, sep, text = text.partition(",")
        if not sep or header.lower() not in ("data:audio/wav;base64", "data:audio/x-wav;base64",
                                             "data:audio/wave;base64"):
            raise AudioError("unsupported attachment: only WAV audio (data:audio/wav;base64,...) is accepted")
    if len(text) > _MAX_B64_CHARS:
        raise AudioError(f"audio is too large: at most {MAX_AUDIO_BYTES:,} bytes of WAV data")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise AudioError("audio is not valid base64") from None
    if not raw:
        raise AudioError("audio is empty")
    if len(raw) > MAX_AUDIO_BYTES:
        raise AudioError(f"audio is too large: {len(raw):,} bytes (limit {MAX_AUDIO_BYTES:,})")
    if not (raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"):
        raise AudioError("unsupported audio type: only WAV (RIFF/WAVE) is accepted")
    _read(raw)  # format, declared vs available samples, length limits
    return raw


def half_energies(wav_bytes: bytes) -> tuple[int, int, int, bool]:
    """(frames per half, first-half sum of squares, second-half sum of squares, middle omitted)."""
    s = _read(wav_bytes)
    n = len(s)
    half = n // 2
    first = sum(x * x for x in s[:half])
    second = sum(x * x for x in s[n - half:])
    return half, first, second, n % 2 == 1


def compare_half_levels(wav_bytes: bytes) -> ToolResult:
    """Measure which half of the recording has higher RMS amplitude (see module rule)."""
    try:
        half, e1, e2, middle = half_energies(wav_bytes)
    except AudioError as e:
        return ToolResult(status="error", detail=str(e))
    rms1, rms2 = math.sqrt(e1 / half), math.sqrt(e2 / half)
    if e1 == e2 == 0:
        result, summary = "silent", "both halves are silent"
    elif e1 == e2:
        result, summary = "equal", "both halves have the same energy"
    elif e1 > e2:
        result, summary = "first", "the first half is louder"
    else:
        result, summary = "second", "the second half is louder"
    return ToolResult(status="ok", output=(
        f"frames per half: {half} (middle frame omitted: {'yes' if middle else 'no'}); "
        f"first-half RMS: {rms1:.2f}; second-half RMS: {rms2:.2f} (16-bit sample units); "
        f"result: {result} ({summary}). {ANSWER_CONVENTION}"))


def missing_audio(query: str, passages) -> ToolResult:
    """Default handler when a request needs the audio tool but attached no audio."""
    return ToolResult(status="error", detail=(
        "missing audio: the question asks about an attached recording, but the request has no 'audio' "
        "(send a base64 WAV in the 'audio' field)"))


def audio_handler(wav_bytes: bytes):
    """Request-local tool handler bound to this request's validated WAV bytes."""
    def handle(query: str, passages) -> ToolResult:
        return compare_half_levels(wav_bytes)
    return handle
