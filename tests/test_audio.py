"""Offline audio tool: half-level RMS comparison on small in-memory WAVs."""
import base64
import io
import struct
import wave

import pytest

from neuroroute.tools import audio


def wav(samples: list[int], *, channels=1, width=2, rate=8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        if width == 2:
            w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            w.writeframes(bytes(s & 0xFF for s in samples))
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def result(r):
    return r.output.split("result: ", 1)[1].split(" ", 1)[0]


QUIET, LOUD = [100, -100] * 4, [3000, -3000] * 4  # alternating signs: the waveform averages to 0


# ---- the measurement rule ------------------------------------------------------------------------

def test_second_half_louder_with_exact_rms():
    r = audio.compare_half_levels(wav(QUIET + LOUD))
    assert r.status == "ok"
    assert "frames per half: 8 (middle frame omitted: no)" in r.output
    assert "first-half RMS: 100.00; second-half RMS: 3000.00" in r.output
    assert result(r) == "second"


def test_swapping_halves_reverses_the_result():
    a, b = audio.compare_half_levels(wav(QUIET + LOUD)), audio.compare_half_levels(wav(LOUD + QUIET))
    assert (result(a), result(b)) == ("second", "first")


def test_alternating_signs_are_loud_even_though_the_average_is_zero():
    loud_alternating, quiet_constant = [2000, -2000] * 4, [500] * 8
    assert sum(loud_alternating) == 0 < sum(quiet_constant)  # averaging the waveform would pick the wrong half
    assert result(audio.compare_half_levels(wav(loud_alternating + quiet_constant))) == "first"


def test_equal_energy_with_opposite_signs():
    r = audio.compare_half_levels(wav([700, 700, -700, 700] + [-700, -700, 700, -700]))
    assert result(r) == "equal" and "first-half RMS: 700.00; second-half RMS: 700.00" in r.output


def test_compared_before_rounding():
    # Both halves display RMS 1000.00, but the second has one sample of 1001:
    # sums of squares 10,000,000,000 vs 10,000,002,001, so the second is louder.
    r = audio.compare_half_levels(wav([1000] * 10_000 + [1000] * 9_999 + [1001]))
    assert "first-half RMS: 1000.00; second-half RMS: 1000.00" in r.output
    assert result(r) == "second"


def test_silence():
    r = audio.compare_half_levels(wav([0] * 10))
    assert result(r) == "silent" and "first-half RMS: 0.00; second-half RMS: 0.00" in r.output


def test_odd_length_omits_the_large_middle_sample():
    samples = [200, -200, 200] + [32767] + [-300, 300, -300]  # 7 frames; middle would dominate either half
    r = audio.compare_half_levels(wav(samples))
    assert "frames per half: 3 (middle frame omitted: yes)" in r.output
    assert "first-half RMS: 200.00; second-half RMS: 300.00" in r.output and result(r) == "second"


def test_two_frames_minimum():
    assert result(audio.compare_half_levels(wav([5, -9]))) == "second"
    r = audio.compare_half_levels(wav([5]))
    assert r.status == "error" and "at least 2" in r.detail


def test_extreme_samples_do_not_overflow():
    r = audio.compare_half_levels(wav([-32768] * 4 + [32767] * 4))
    assert result(r) == "first" and "first-half RMS: 32768.00" in r.output


def test_evidence_has_answer_convention_and_no_audio_data():
    data = wav(QUIET + LOUD)
    out = audio.compare_half_levels(data).output
    assert "Louder half: first', 'second', 'equal' or 'silent'" in out
    assert b64(data)[:20] not in out and "RIFF" not in out


# ---- attachment validation --------------------------------------------------------------------------

def test_decode_valid_wav_and_data_url():
    data = wav(QUIET + LOUD)
    assert audio.decode_wav(b64(data)) == data
    assert audio.decode_wav("data:audio/wav;base64," + b64(data)) == data


def truncated() -> bytes:
    data = wav(QUIET + LOUD)
    return data[:-6]  # header still declares 16 frames


@pytest.mark.parametrize("text, message", [
    ("%%%", "not valid base64"),
    ("", "empty"),
    (b64(b"\x89PNG\r\n\x1a\n" + b"\0" * 20), "only WAV"),
    ("data:audio/mpeg;base64," + b64(b"ID3"), "only WAV"),
    (b64(truncated()), "truncated: header declares 16 frames but only 13 are present"),
    (b64(wav([0])), "too short: 1 frame"),
    (b64(wav([1, 2, 3, 4], channels=2)), "only mono"),
    (b64(wav([1, 2, 3, 4], width=1)), "only 16-bit"),
    (b64(b"RIFF\x24\x00\x00\x00WAVEjunk"), "not a readable WAV"),
], ids=["bad-base64", "empty", "png", "mp3-url", "truncated", "one-frame", "stereo", "8-bit", "garbage"])
def test_decode_rejects_bad_attachments(text, message):
    with pytest.raises(audio.AudioError, match=message):
        audio.decode_wav(text)


def test_decode_rejects_compressed_format():
    data = bytearray(wav(QUIET + LOUD))
    fmt = data.index(b"fmt ") + 8
    data[fmt:fmt + 2] = struct.pack("<H", 3)  # IEEE float, not PCM
    with pytest.raises(audio.AudioError):
        audio.decode_wav(b64(bytes(data)))


def test_decode_rejects_oversized(monkeypatch):
    with pytest.raises(audio.AudioError, match="too large"):
        audio.decode_wav("A" * (audio._MAX_B64_CHARS + 4))
    monkeypatch.setattr(audio, "MAX_AUDIO_BYTES", 40)
    with pytest.raises(audio.AudioError, match=r"too large: \d+ bytes \(limit 40\)"):
        audio.decode_wav(b64(wav(QUIET + LOUD)))
    monkeypatch.setattr(audio, "MAX_AUDIO_BYTES", 2_000_000)
    monkeypatch.setattr(audio, "MAX_FRAMES", 10)
    with pytest.raises(audio.AudioError, match="too long: 16 frames"):
        audio.decode_wav(b64(wav(QUIET + LOUD)))


def test_missing_audio_handler_and_request_local_binding():
    assert audio.missing_audio("q", []).status == "error"
    a, b = audio.audio_handler(wav(LOUD + QUIET)), audio.audio_handler(wav(QUIET + LOUD))
    assert (result(a("q", [])), result(b("q", []))) == ("first", "second")
