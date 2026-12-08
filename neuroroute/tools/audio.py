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

from neuroroute.schemas import MediaMeasurement, ToolResult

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
    return _read_with_rate(wav_bytes)[0]


def _read_with_rate(wav_bytes: bytes) -> tuple[array, int]:
    """(_read's samples, the declared sample rate). Raises AudioError."""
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
            rate = w.getframerate()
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
    return samples, rate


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


def _energy(samples) -> int:
    """Exact integer sum of squared samples."""
    return sum(x * x for x in samples)


def half_energies(wav_bytes: bytes) -> tuple[int, int, int, bool]:
    """(frames per half, first-half sum of squares, second-half sum of squares, middle omitted)."""
    s = _read(wav_bytes)
    n = len(s)
    half = n // 2
    return half, _energy(s[:half]), _energy(s[n - half:]), n % 2 == 1


def result_of(first_energy: int, second_energy: int) -> str:
    """The module rule's verdict for two exact half energies."""
    if first_energy == second_energy:
        return "silent" if first_energy == 0 else "equal"
    return "first" if first_energy > second_energy else "second"


def recount_half_energies(wav_bytes: bytes) -> tuple[int, int, int, int]:
    """INDEPENDENT recount of (sample rate, frames, first-half energy, second-half energy): the RIFF chunks
    are walked with struct (not the wave module), the 'fmt ' chunk is checked for mono 16-bit PCM and the
    'data' samples are read as a numpy int64 vector and squared there. Used by neuroroute.deterministic to validate a measurement before
    any answer is released without a model. Raises AudioError on anything it cannot read."""
    import struct
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise AudioError("recheck: not a RIFF/WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(wav_bytes):
        cid, size = wav_bytes[pos:pos + 4], struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        body = wav_bytes[pos + 8:pos + 8 + size]
        if cid == b"fmt " and fmt is None:
            fmt = body
        elif cid == b"data" and data is None:
            data = body
        pos += 8 + size + (size & 1)  # chunks are word-aligned
    if fmt is None or data is None or len(fmt) < 16:
        raise AudioError("recheck: missing fmt or data chunk")
    tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE and len(fmt) >= 26:   # WAVE_FORMAT_EXTENSIBLE: the sub-format's first two bytes
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if tag != 1 or channels != 1 or bits != 16:
        raise AudioError("recheck: not mono 16-bit PCM")
    import numpy as np
    values = np.frombuffer(data[:len(data) - len(data) % 2], dtype="<i2").astype(np.int64)  # |sum| < 2**49
    n, half = len(values), len(values) // 2
    first = int(np.dot(values[:half], values[:half]))
    second = int(np.dot(values[n - half:], values[n - half:]))
    return rate, n, first, second


def compare_half_levels(wav_bytes: bytes) -> ToolResult:
    """Measure which half of the recording has higher RMS amplitude (see module rule)."""
    try:
        samples, rate = _read_with_rate(wav_bytes)
    except AudioError as e:
        return ToolResult(status="error", detail=str(e))
    n = len(samples)
    half, middle = n // 2, n % 2 == 1
    e1, e2 = _energy(samples[:half]), _energy(samples[n - half:])
    rms1, rms2 = math.sqrt(e1 / half), math.sqrt(e2 / half)
    result = result_of(e1, e2)
    summary = {"silent": "both halves are silent", "equal": "both halves have the same energy",
               "first": "the first half is louder", "second": "the second half is louder"}[result]
    return ToolResult(status="ok", output=(
        f"frames per half: {half} (middle frame omitted: {'yes' if middle else 'no'}); "
        f"first-half RMS: {rms1:.2f}; second-half RMS: {rms2:.2f} (16-bit sample units); "
        f"result: {result} ({summary}). {ANSWER_CONVENTION}"),
        measurement=MediaMeasurement(kind="audio_half_rms", result=result, sample_rate=rate, frames=len(samples),
                                     frames_per_half=half, middle_omitted=middle, first_energy=e1, second_energy=e2,
                                     first_rms=round(rms1, 2), second_rms=round(rms2, 2)))


def missing_audio(query: str, passages) -> ToolResult:
    """Default handler when a request needs the audio tool but attached no audio."""
    return ToolResult(status="error", detail=(
        "missing audio: the question asks about an attached recording, but the request has no 'audio' "
        "(send a base64 WAV in the 'audio' field)"))


def audio_handler(wav_bytes: bytes):
    """Request-local tool handler bound to this request's validated WAV bytes."""
    def handle(query: str, passages) -> ToolResult:
        return compare_half_levels(wav_bytes)
    handle.recheck = lambda: recount_half_energies(wav_bytes)  # independent recount; nothing is stored
    return handle
