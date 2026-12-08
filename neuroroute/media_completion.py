"""Deterministic zero-model-call completion for the offline media tools (Reliable profile only).

    done, why = complete_media(trace, tool, result, rerun, recheck)   # DeterministicCompletion | None, reason

Used by neuroroute.deterministic.complete when completion_policy is "deterministic" and the plan's only tool is
vision_red_blue or audio_half_levels. Before this, a measured media result was always restated by a model.

Released without a model only when ALL of these hold (each failure falls back to the planned model path, with
the reason recorded in trace.completion_note):
  * the generic eligibility in neuroroute.deterministic passed (no verify step, no retrieval, low risk, no
    long-form or detailed answer, no explanation request, one part, no other tool);
  * the question is one supported measurement question: every word comes from that tool's question vocabulary
    (no numbers, thresholds, extra subjects or other colours), it names what it compares and asks for the
    larger one ("Does red or blue cover more of this image?", "Which half of this recording is louder?");
  * the tool step ran ok and carries a structured measurement whose numbers are internally consistent, and its
    verdict equals the verdict in the evidence text;
  * re-running the tool on the same bytes gives the identical result (determinism);
  * an INDEPENDENT recount of the same bytes (vision: numpy comparisons over every pixel; audio: its own RIFF
    chunk walk and numpy energies) gives
    the same counts / energies;
  * the released sentence restates the measured verdict and numbers.
No model output is ever used: the answer is built only from the measurement.
"""
from __future__ import annotations

import math
import re

from neuroroute.schemas import DeterministicCompletion, MediaMeasurement, ToolResult, Trace

VISION_TOOL, AUDIO_TOOL = "vision_red_blue", "audio_half_levels"
MEDIA_TOOLS = (VISION_TOOL, AUDIO_TOOL)
DETAIL = {VISION_TOOL: "red vs blue coverage", AUDIO_TOOL: "louder half"}

# ---- supported questions ------------------------------------------------------------------------------------
# A closed vocabulary per tool: a word outside it (a number, a threshold, "less", "not", "green", "car", "why")
# means the question asks something the measurement alone does not settle, so a model answers it instead.
_IMAGE_WORDS = frozenset("""
    does do is are which what colour color colours colors red blue or cover covers covered covering more most
    of in on this the that my attached image picture photo png area pixels pixel has have larger bigger greater
    take takes up than appears appear dominant dominate dominates majority there one
""".split())
_IMAGE_NEED = (frozenset({"red"}), frozenset({"blue"}),
               frozenset({"more", "most", "larger", "bigger", "greater", "dominant", "dominate", "dominates", "majority"}))
_AUDIO_WORDS = frozenset("""
    which half halves of the two this that my attached recording audio clip sound wav track file is has have
    louder loudest higher greater more energy volume loudness rms amplitude level first second or does do in
    one part
""".split())
_AUDIO_NEED = (frozenset({"half", "halves"}), frozenset({"louder", "loudest", "higher", "greater", "more"}))
RE_WORD = re.compile(r"[a-z]+|\d+|[^\sa-z\d]", re.I)
_ALLOWED_PUNCT = frozenset("?.,!'’")


def unsupported_wording(query: str, tool: str) -> str | None:
    """None when the question is one supported measurement question for `tool`; otherwise why not."""
    vocab, need = (_IMAGE_WORDS, _IMAGE_NEED) if tool == VISION_TOOL else (_AUDIO_WORDS, _AUDIO_NEED)
    tokens = [t.lower() for t in RE_WORD.findall(query)]
    words = [t for t in tokens if t.isalpha()]
    for t in tokens:
        if t.isdigit():
            return f"the question contains a number ('{t}'), which the measurement alone does not settle"
        if not t.isalpha() and t not in _ALLOWED_PUNCT:
            return f"the question contains '{t}', which the measurement alone does not settle"
    extra = [w for w in words if w not in vocab]
    if extra:
        return f"the question asks about more than the measurement ('{extra[0]}')"
    for group in need:
        if not group & set(words):
            return f"the question does not ask the supported comparison (needs one of: {', '.join(sorted(group))})"
    return None


# ---- answers ------------------------------------------------------------------------------------------------

def _n(v: int, noun: str) -> str:
    return f"{v:,} {noun}{'' if v == 1 else 's'}"


def _rms(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def answer_for(m: MediaMeasurement) -> str:
    """The released sentence, built only from the measurement."""
    if m.kind == "image_red_blue":
        if m.result == "red":
            return f"Red covers more of the image, with {_n(m.red, 'red pixel')} compared with {_n(m.blue, 'blue pixel')}."
        if m.result == "blue":
            return f"Blue covers more of the image, with {_n(m.blue, 'blue pixel')} compared with {_n(m.red, 'red pixel')}."
        if m.result == "tie":
            return f"Red and blue cover the same number of pixels: {_n(m.red, 'pixel')} each."
        return (f"Neither: the image has no red or blue pixels ({_n(m.other, 'other visible pixel')}; "
                f"{_n(m.transparent, 'fully transparent pixel')} ignored).")
    if m.result in ("first", "second"):
        loud, quiet = (m.first_rms, m.second_rms) if m.result == "first" else (m.second_rms, m.first_rms)
        other = "second" if m.result == "first" else "first"
        return (f"The {m.result} half is louder. Its RMS amplitude is {_rms(loud)} compared with {_rms(quiet)} "
                f"in the {other} half.")
    if m.result == "equal":
        return f"Both halves are equally loud. Each has an RMS amplitude of {_rms(m.first_rms)}."
    return "The recording is silent. Both halves have an RMS amplitude of 0."


# ---- validation ---------------------------------------------------------------------------------------------

def _image_result(red: int, blue: int) -> str:
    return "none" if red == blue == 0 else "tie" if red == blue else "red" if red > blue else "blue"


def _audio_result(e1: int, e2: int) -> str:
    return ("silent" if e1 == 0 else "equal") if e1 == e2 else "first" if e1 > e2 else "second"


def consistency(m: MediaMeasurement, output: str) -> tuple[bool, str]:
    """The measurement's numbers agree with each other and with the evidence text's verdict."""
    from neuroroute.confidence import audio_result, vision_result
    if m.kind == "image_red_blue":
        counts = (m.width, m.height, m.red, m.blue, m.other, m.transparent)
        if any(not isinstance(v, int) or v < 0 for v in counts):
            return False, "the pixel counts are incomplete or negative"
        if m.width * m.height != m.red + m.blue + m.other + m.transparent:
            return False, (f"the pixel counts ({m.red + m.blue + m.other + m.transparent}) do not add up to "
                           f"{m.width}x{m.height}")
        if m.result != _image_result(m.red, m.blue):
            return False, f"the verdict '{m.result}' does not follow from {m.red} red vs {m.blue} blue"
        if vision_result(output) != m.result:
            return False, "the evidence text and the measurement disagree"
        return True, (f"{m.red} red + {m.blue} blue + {m.other} other + {m.transparent} transparent = "
                      f"{m.width}x{m.height} pixels, and the verdict follows from the counts")
    vals = (m.sample_rate, m.frames, m.frames_per_half, m.first_energy, m.second_energy)
    if any(not isinstance(v, int) or v < 0 for v in vals) or m.first_rms is None or m.second_rms is None:
        return False, "the audio measurement is incomplete or negative"
    if m.frames < 2 or m.sample_rate <= 0 or m.frames_per_half != m.frames // 2 or m.middle_omitted != (m.frames % 2 == 1):
        return False, "the half windows do not match the frame count"
    for e, rms, which in ((m.first_energy, m.first_rms, "first"), (m.second_energy, m.second_rms, "second")):
        if abs(round(math.sqrt(e / m.frames_per_half), 2) - rms) > 1e-9:
            return False, f"the {which}-half RMS does not match its energy"
    if m.result != _audio_result(m.first_energy, m.second_energy):
        return False, f"the verdict '{m.result}' does not follow from the two energies"
    if audio_result(output) != m.result:
        return False, "the evidence text and the measurement disagree"
    return True, (f"two windows of {m.frames_per_half} frames from {m.frames} frames at {m.sample_rate} Hz; each RMS "
                  f"matches its exact energy, and the verdict follows from the energies")


def independent(m: MediaMeasurement, recount) -> tuple[bool, str]:
    """Compare with the independent recount of the same bytes (the tool handler's `recheck`)."""
    try:
        got = recount()
    except Exception as e:  # noqa: BLE001 - any failure means "not independently confirmed"
        return False, f"the independent recount failed ({type(e).__name__})"
    if m.kind == "image_red_blue":
        red, blue, transparent = got
        same = (red, blue, transparent) == (m.red, m.blue, m.transparent)
        return same, (f"an independent per-pixel recount (numpy) gave {red} red, {blue} blue, {transparent} "
                      f"transparent" + ("" if same else " (MISMATCH)"))
    rate, frames, e1, e2 = got
    same = (rate, frames, e1, e2) == (m.sample_rate, m.frames, m.first_energy, m.second_energy)
    return same, (f"an independent RIFF parse (numpy energies) gave {frames} frames at {rate} Hz and the same half energies"
                  if same else "an independent RIFF parse gave different frames, rate or energies (MISMATCH)")


def restates(answer: str, m: MediaMeasurement) -> tuple[bool, str]:
    """The released sentence states the measured verdict (read back with the confidence checker's own reader for
    images) and carries the measured numbers."""
    if m.kind == "image_red_blue":
        from neuroroute.confidence import draft_colour
        said, _ = draft_colour(answer)
        nums = {int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", answer)}
        want = {m.red, m.blue} if m.result in ("red", "blue", "tie") else {m.other, m.transparent}
        ok = said == m.result and want <= nums
    else:
        low = answer.lower()
        phrase = {"first": "the first half is louder", "second": "the second half is louder",
                  "equal": "equally loud", "silent": "is silent"}[m.result]
        nums = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", answer)}
        ok = phrase in low and {m.first_rms, m.second_rms} <= nums
    return ok, "the released sentence states the measured verdict and numbers" + ("" if ok else " (it does NOT)")


def complete_media(trace: Trace, tool: str, r: ToolResult, rerun, recount) -> tuple[DeterministicCompletion | None, str]:
    """(completion, reason) for a plan whose only tool is a media tool that ran ok."""
    if why := unsupported_wording(trace.query, tool):
        return None, why
    m = r.measurement
    if m is None:
        return None, "the media tool returned no structured measurement"
    if (m.kind == "image_red_blue") != (tool == VISION_TOOL):
        return None, "the measurement does not belong to the tool that ran"
    checks: list[tuple[bool, str]] = [consistency(m, r.output)]
    again = rerun(tool)
    same = again.status == r.status and again.output == r.output and again.measurement == m
    checks.append((same, "re-running the tool on the same attachment gave the identical result"
                         + ("" if same else " (it did NOT)")))
    if recount is None:
        return None, "no independent recount is available for this attachment"
    checks.append(independent(m, recount))
    answer = answer_for(m)
    checks.append(restates(answer, m))
    bad = [c for ok, c in checks if not ok]
    if bad:
        return None, f"validation did not pass: {bad[0]}"
    return (DeterministicCompletion(source=tool, detail=DETAIL[tool], answer=answer, evidence=r.output.split(" Answer format:")[0],
                                    validation=[c for _, c in checks], measurement=m),
            f"completed from the {DETAIL[tool]} measurement with no model call")
