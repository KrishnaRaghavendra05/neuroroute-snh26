"""Structured media measurement -> display rows and proportional bars. Pure Python: no Streamlit, no network,
no neuroroute imports.

    view = measurement_view(step["measurement"])     # None when the dict is not a usable measurement
    html = measurement_html(view)                    # escaped HTML for the answer view

Every number comes from the measurement the vision or audio tool recorded on its trace step
(neuroroute.schemas.MediaMeasurement); nothing is read from model prose. A measurement whose counts do not
add up is shown as inconsistent, never "fixed".
"""
from __future__ import annotations

import html
import math

IMAGE, AUDIO = "image_red_blue", "audio_half_rms"
TOOL_OF = {IMAGE: "vision_red_blue", AUDIO: "audio_half_levels"}


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _pct(n: int, d: int) -> str:
    return f"{n / d * 100:.1f}%" if d else "n/a"


def _rms(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def find_measurement(trace: dict) -> tuple[dict | None, dict | None]:
    """(measurement, tool step) from the last ok vision/audio tool step of a serialized trace."""
    for s in reversed(trace.get("steps") or []):
        if not isinstance(s, dict):
            continue
        st = s.get("step") or {}
        m = s.get("measurement")
        if st.get("kind") == "tool" and s.get("status") == "ok" and isinstance(m, dict):
            return m, s
    return None, None


def measurement_view(m) -> dict | None:
    if not isinstance(m, dict):
        return None
    if m.get("kind") == IMAGE:
        return _image(m)
    if m.get("kind") == AUDIO:
        return _audio(m)
    return None


def _image(m: dict) -> dict | None:
    keys = ("width", "height", "red", "blue", "other", "transparent")
    if not all(_int(m.get(k)) for k in keys):
        return None
    w, h, red, blue, other, clear = (m[k] for k in keys)
    visible = red + blue + other
    consistent = w * h == visible + clear
    result = m.get("result")
    verdict = {"red": f"Red covers more ({_plural(red, 'red pixel')} vs {_plural(blue, 'blue pixel')})",
               "blue": f"Blue covers more ({_plural(blue, 'blue pixel')} vs {_plural(red, 'red pixel')})",
               "tie": f"Tie: red and blue cover {_plural(red, 'pixel')} each",
               "none": "No qualifying red or blue pixels"}.get(result, "verdict not recorded")
    denom = f"of {_plural(visible, 'visible pixel')} (fully transparent pixels excluded)"
    rows = [("Image", f"{w:,} × {h:,} = {_plural(w * h, 'pixel')}"),
            ("Red pixels", f"{red:,} · {_pct(red, visible)} {denom}"),
            ("Blue pixels", f"{blue:,} · {_pct(blue, visible)} {denom}"),
            ("Other visible pixels", f"{other:,} · {_pct(other, visible)} {denom}"),
            ("Transparent pixels ignored", f"{clear:,} (alpha 0; not counted toward any colour)"),
            ("Result", verdict)]
    if not consistent:
        rows.append(("Consistency", f"INCONSISTENT: the counts add up to {visible + clear:,}, not {w * h:,}"))
    bars = [{"label": "Red", "value": red, "share": red / visible if visible else 0.0, "cls": "red",
             "text": f"{red:,} · {_pct(red, visible)}"},
            {"label": "Blue", "value": blue, "share": blue / visible if visible else 0.0, "cls": "blue",
             "text": f"{blue:,} · {_pct(blue, visible)}"},
            {"label": "Other", "value": other, "share": other / visible if visible else 0.0, "cls": "other",
             "text": f"{other:,} · {_pct(other, visible)}"}]
    return {"kind": IMAGE, "tool": TOOL_OF[IMAGE], "title": "Pixel measurement", "result": result,
            "verdict": verdict, "rows": rows, "bars": bars, "consistent": consistent,
            "scale_note": f"Bar length = share {denom}. Rule: red if R > G and R > B; blue if B > R and B > G; "
                          f"every other visible pixel counts toward neither."}


def _audio(m: dict) -> dict | None:
    if not all(_int(m.get(k)) for k in ("sample_rate", "frames", "frames_per_half")) or \
            not all(_num(m.get(k)) for k in ("first_rms", "second_rms")) or m["sample_rate"] == 0:
        return None
    rate, frames, half = m["sample_rate"], m["frames"], m["frames_per_half"]
    r1, r2 = float(m["first_rms"]), float(m["second_rms"])
    result = m.get("result")
    consistent = half == frames // 2
    verdict = {"first": "The first half is louder", "second": "The second half is louder",
               "equal": "Both halves are equally loud", "silent": "Silence: both halves are all zero"}.get(
        result, "verdict not recorded")
    loud, quiet = max(r1, r2), min(r1, r2)
    if result == "silent":
        compare = "no energy in either half"
    elif result == "equal":
        compare = "identical energy in both halves"
    elif quiet == 0:
        compare = f"the {'second' if r1 == 0 else 'first'} half is silent"
    else:
        compare = f"the louder half's RMS is {loud / quiet:,.2f}× the quieter half's"
    rows = [("Sample rate", f"{rate:,} Hz"),
            ("Frames", f"{frames:,} ({frames / rate:.3f} s)"),
            ("Window per half", f"{half:,} frames" + (" (odd length: the middle frame is omitted)"
                                                      if m.get("middle_omitted") else "")),
            ("First-half RMS", f"{_rms(r1)} (16-bit sample units)"),
            ("Second-half RMS", f"{_rms(r2)} (16-bit sample units)"),
            ("Comparison", compare), ("Result", verdict)]
    if not consistent:
        rows.append(("Consistency", f"INCONSISTENT: {half:,} frames per half does not match {frames:,} frames"))
    top = loud or 1.0
    bars = [{"label": "First half", "value": r1, "share": r1 / top, "cls": "loud" if r1 == loud and r1 > 0 else "quiet",
             "text": f"RMS {_rms(r1)}"},
            {"label": "Second half", "value": r2, "share": r2 / top, "cls": "loud" if r2 == loud and r2 > 0 else "quiet",
             "text": f"RMS {_rms(r2)}"}]
    return {"kind": AUDIO, "tool": TOOL_OF[AUDIO], "title": "Loudness measurement", "result": result,
            "verdict": verdict, "rows": rows, "bars": bars, "consistent": consistent,
            "scale_note": "Bar length = RMS relative to the louder half. RMS = √(sum of squared samples ÷ frames "
                          "per half), compared on exact integer energies."}


COLOURS = {"red": "#FF5A5F", "blue": "#5AB0FF", "other": "#8B8794", "loud": "#FF408C", "quiet": "#A98BFF"}


def measurement_html(view: dict, *, source: str = "") -> str:
    """The measurement card: proportional bars + the rows. Every value is escaped text."""
    e = html.escape
    bars = "".join(
        f'<div class="nr-mb"><span class="nr-mb-l">{e(b["label"])}</span>'
        f'<span class="nr-mb-t" role="img" aria-label="{e(b["label"])}: {e(b["text"])}">'
        f'<i style="width:{max(0.0, min(1.0, b["share"])) * 100:.1f}%;background:{COLOURS.get(b["cls"], "#ccc")}"></i></span>'
        f'<span class="nr-mb-v">{e(b["text"])}</span></div>' for b in view["bars"])
    rows = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in view["rows"])
    src = f'<p class="nr-meas-src">{e(source)}</p>' if source else ""
    warn = "" if view["consistent"] else ' nr-meas-bad'
    return (f'<div class="nr-meas{warn}"><p class="nr-meas-k">{e(view["title"])} · {e(view["tool"])}</p>'
            f'<p class="nr-meas-v">{e(view["verdict"])}</p><div class="nr-mbars">{bars}</div>'
            f'<p class="nr-meas-n">{e(view["scale_note"])}</p><dl class="nr-meas-rows">{rows}</dl>{src}</div>')
