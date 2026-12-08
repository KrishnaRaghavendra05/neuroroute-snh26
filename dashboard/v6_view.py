"""HTML for the Reliability study page. Every figure arrives computed (v6_data / progression_data); this module
only formats and escapes. No Streamlit calls, so it is testable on its own."""
from __future__ import annotations

from theme import esc


def fmt_int(v) -> str:
    return f"{v:,}"


def fmt_ms(v) -> str:
    return f"{v:,.0f} ms"


def fmt_usd(v) -> str:
    return f"${v:.5f}"


def fmt_pct(v: float) -> str:
    return f"{v:+.1f}%".replace("-", "−")


def study_head(n: str, title: str, summary: str, chips: list[str]) -> str:
    return (f'<div class="nr-study"><div class="nr-study-n" aria-hidden="true">{esc(n)}</div><div>'
            f'<h2 class="nr-study-t">{esc(title)}</h2><p class="nr-study-s">{esc(summary)}</p>'
            f'<div class="nr-chips">{"".join(f"<span class=nr-chip>{esc(c)}</span>" for c in chips)}</div></div></div>')


def legend(arms: list[tuple[str, str]]) -> str:
    return '<div class="nr-legend2">' + "".join(f'<span><i class="{esc(k)}"></i>{esc(lbl)}</span>' for k, lbl in arms) + "</div>"


def row(label: str, note: str, bars: list[tuple[str, str, float, str]], scale: float, delta: str, tone: str) -> str:
    """bars: (arm key, arm label, value, shown text). Bars share one linear scale per row."""
    out = []
    for key, lbl, v, shown in bars:
        w = 0 if not scale else max(0.0, min(100.0, 100 * v / scale))
        out.append(f'<div class="nr-bar"><span>{esc(lbl)}</span><div class="nr-track" role="presentation">'
                   f'<div class="nr-fill {esc(key)}" style="width:{w:.1f}%"></div></div><b>{esc(shown)}</b></div>')
    return (f'<div class="nr-cmp-row"><div class="nr-cmp-k">{esc(label)}' + (f"<small>{esc(note)}</small>" if note else "")
            + f'</div><div class="nr-bars">{"".join(out)}</div><span class="nr-delta {esc(tone)}">{esc(delta)}</span></div>')


def table(head: list[str], rows: list[list]) -> str:
    return ('<div class="nr-scroll"><table class="nr-dtab"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody></table></div>")


# ---- study 2: optimized vs reliable -------------------------------------------------------------------------

ARMS2 = [("optimized", "Optimized"), ("reliable", "Reliable")]


def study2_rows(s) -> str:
    o, r = s.arms["optimized"], s.arms["reliable"]

    def frac(key, label, note):
        a, b = o[key], r[key]
        diff = b["n"] - a["n"]
        delta = ("same" if diff == 0 else f"{diff:+d} for Reliable".replace("-", "−"))
        tone = "same" if diff == 0 else "better" if diff > 0 else "worse"
        return row(label, note, [("optimized", "Optimized", a["n"], f"{a['n']}/{a['d']}"),
                                 ("reliable", "Reliable", b["n"], f"{b['n']}/{b['d']}")], a["d"], delta, tone)

    def amount(key, label, note, fmt, lower_better=True, pct=None):
        a, b = o[key], r[key]
        change = pct if pct is not None else (100 * (b - a) / a if a else None)
        if b == a:
            delta, tone = "same", "same"
        elif a == 0:
            delta, tone = f"{fmt(b)} vs none", "better" if not lower_better else "worse"
        else:
            delta = f"{fmt_pct(change)} for Reliable"
            tone = "better" if (b < a) == lower_better else "worse"
        return row(label, note, [("optimized", "Optimized", a, fmt(a)), ("reliable", "Reliable", b, fmt(b))],
                   max(a, b), delta, tone)

    zero = row("Answers with no model call", f"of {s.n}; a further {r['local_clarifications']} clarification questions "
               "were also handled without a model call", [("optimized", "Optimized", o["zero_call"], str(o["zero_call"])),
                                                          ("reliable", "Reliable", r["zero_call"], str(r["zero_call"]))],
               s.n, f"{r['zero_call'] - o['zero_call']:+d} for Reliable", "better" if r["zero_call"] > o["zero_call"] else "same")
    parts = [
        frac("correct_auto", "Correct outcomes · automated", f"frozen grader, all {s.n} questions"),
        frac("correct_reviewed", "Correct outcomes · developer-assisted review", "not independent human grading"),
        frac("factual_auto", "Correct factual answers · automated", f"the {o['factual_auto']['d']} answerable questions"),
        zero,
        amount("calls", "Model calls", "every answer, retry and check call", fmt_int),
        amount("output_tokens", "Output tokens", "provider-reported; reasoning is part of this count", fmt_int,
               pct=s.changes["output_tokens_pct"]),
        amount("cost_usd", "Known cost", "measured in the run; complete for both arms", fmt_usd, pct=s.changes["cost_pct"]),
        amount("median_ms", "Median latency", "per question; most reliable answers need no model call", fmt_ms),
        amount("p95_ms", "95th-percentile latency", "nearest rank; the slowest questions", fmt_ms),
    ]
    return legend(ARMS2) + '<div class="nr-cmp" role="table" aria-label="Optimized compared with Reliable">' + "".join(parts) + "</div>"


def significance(s, auto: dict | None, review: dict | None) -> str:
    def line(p, name):
        if not p:
            return f"{name}: not in the packaged evidence."
        ci = p["newcombe95_pp"].strip("[]").replace(",", " to")
        return (f"{name}: Reliable {p['reliable']} vs Optimized {p['optimized']}, difference {float(p['difference_pp_reliable_minus_optimized']):+.1f} pp "
                f"(95% interval {ci} pp), exact McNemar p = {float(p['mcnemar_exact_p']):.2f}, "
                f"{p['discordant_pairs']} discordant pairs.")
    return ('<div class="nr-sig"><p class="nr-sig-h">Not statistically significant</p>'
            f'<p>{esc(line(auto, "Automated"))}<br>{esc(line(review, "Developer-assisted review"))} '
            "Every interval includes zero: the correctness difference could be chance.</p></div>")


def limitations(s, extra_withheld: list[str]) -> str:
    o, r = s.arms["optimized"], s.arms["reliable"]
    clar = next((d for d in s.domains if d["domain"] == "clarification"), None)
    items = [
        f"<b>Small sample.</b> {s.n} questions, one live run. Treat every difference as indicative.",
        "<b>Not significant.</b> No correctness difference reaches significance (see above).",
        (f"<b>{clar['questions']} clarification questions were handled locally.</b> A deterministic gate asked for "
         f"clarification with no model call; Optimized released an answer to all {clar['questions']}. These account for "
         "Reliable's gains in correct outcomes." if clar else ""),
        (f"<b>The median is shaped by deterministic completion.</b> {r['zero_call']} answers and "
         f"{r['local_clarifications']} clarifications took a few milliseconds without a model; it does not mean the "
         "models ran faster."),
        (f"<b>p95 latency is higher for Reliable</b> ({fmt_ms(r['p95_ms'])} vs {fmt_ms(o['p95_ms'])}): the independent "
         "cross-check adds a second model call on unsupported factual questions."),
        (f"<b>One fewer correct factual answer</b> ({r['factual_auto']['n']}/{r['factual_auto']['d']} vs "
         f"{o['factual_auto']['n']}/{o['factual_auto']['d']})"
         + (f": {', '.join(extra_withheld)}, a correct draft withheld after an inconclusive cross-check." if extra_withheld else ".")),
        ("<b>A grader false negative in both arms</b>"
         + (f" ({', '.join(s.grader_misses)})" if s.grader_misses else "")
         + ': "van Gogh" was written with a narrow no-break space (U+202F), which the frozen pattern does not match. '
         "The automated scores are left unchanged."),
        ("<b>The review is developer-assisted, not independent.</b> The developer's AI assistant reviewed a blinded "
         "sheet after having seen run output, so it is neither independent nor truly blind."),
        ("<b>Two separate studies.</b> Study 1 and Study 2 use different questions, policies and baselines. Optimized is "
         "a NeuroRoute profile, not the always-large baseline, and no figure here combines the two."),
    ]
    # the items are fixed text plus formatted numbers and IDs from the packaged evidence (escaped below)
    safe = [esc(i).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>") for i in items if i]
    return '<div class="nr-lim"><h3>Limitations</h3><ul>' + "".join(f"<li>{i}</li>" for i in safe) + "</ul></div>"


def domain_table(s) -> str:
    rows = []
    for d in s.domains:
        o, r = d["optimized"], d["reliable"]
        rows.append([d["domain"], d["questions"], f"{o['correct']} / {o['calls']}", f"{r['correct']} / {r['calls']}",
                     r["zero_call"], f"{fmt_ms(o['median_ms'])} / {fmt_ms(r['median_ms'])}"])
    return table(["Question type", "Questions", "Optimized correct / calls", "Reliable correct / calls",
                  "Reliable with no model call", "Median latency (opt / rel)"], rows)


# ---- study 1: adaptive vs always-large ----------------------------------------------------------------------

ARMS1 = [("adaptive", "Adaptive"), ("always_large", "Always-large")]


def study1_rows(a: dict, b: dict) -> str:
    def pair(label, note, ka, kb, scale, shown, delta, tone):
        return row(label, note, [("adaptive", "Adaptive", ka, shown(ka)), ("always_large", "Always-large", kb, shown(kb))],
                   scale, delta, tone)
    n = a["questions"]
    dc = a["correct"] - b["correct"]
    parts = [pair("Correct answers", f"rescored with the current scorer, {n} questions", a["correct"], b["correct"], n,
                  lambda v: f"{v}/{n}", "same" if dc == 0 else f"{dc:+d} for Adaptive".replace("-", "−"),
                  "same" if dc == 0 else "better" if dc > 0 else "worse"),
             pair("Wrong answers released", "lower is better", a["wrong_releases"], b["wrong_releases"], n, str,
                  f"{a['wrong_releases'] - b['wrong_releases']:+d} for Adaptive".replace("-", "−"),
                  "better" if a["wrong_releases"] < b["wrong_releases"] else "worse" if a["wrong_releases"] > b["wrong_releases"] else "same"),
             pair("Model calls", "", a["model_calls"], b["model_calls"], max(a["model_calls"], b["model_calls"]), fmt_int,
                  f"{a['model_calls'] - b['model_calls']:+d} for Adaptive".replace("-", "−"),
                  "better" if a["model_calls"] < b["model_calls"] else "worse")]
    if a["cost_complete"] and b["cost_complete"]:
        ch = 100 * (a["cost_usd"] - b["cost_usd"]) / b["cost_usd"]
        parts.append(pair("Estimated cost", "complete for both arms", a["cost_usd"], b["cost_usd"],
                          max(a["cost_usd"], b["cost_usd"]), fmt_usd, f"{fmt_pct(ch)} for Adaptive",
                          "better" if ch < 0 else "worse"))
    if a["latency_ms_median"] is not None and b["latency_ms_median"] is not None:
        la, lb = a["latency_ms_median"], b["latency_ms_median"]
        parts.append(pair("Median latency", "", la, lb, max(la, lb), fmt_ms, f"{fmt_pct(100 * (la - lb) / lb)} for Adaptive",
                          "better" if la < lb else "worse"))
    return legend(ARMS1) + '<div class="nr-cmp" role="table" aria-label="Adaptive compared with always-large">' + "".join(parts) + "</div>"
