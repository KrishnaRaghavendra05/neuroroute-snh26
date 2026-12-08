"""HTML building blocks for the saved-evidence views (home strip, Policy progression).

Pure functions: every number comes from progression_data (arm_metrics, compare, attempts) and every string
that reaches the markup is escaped with theme.esc. No Streamlit calls, no file or network access.
"""
from __future__ import annotations

import progression_data as pdata
from theme import esc


def usd(v) -> str:
    return f"${v:.8f}" if isinstance(v, (int, float)) else "unavailable"


def ms(v) -> str:
    return f"{v:,.1f}" if isinstance(v, (int, float)) else "unavailable"


def cost_text(m: dict) -> str:
    return usd(m["cost_usd"]) if m["cost_complete"] else f"incomplete (known-cost subtotal {usd(m['known_cost_usd'])})"


def steps_html(runs, metrics, n: int) -> str:
    """One card per policy, in run order, with the change in correct answers from the previous policy."""
    cards, prev = [], None
    for i, (r, m) in enumerate(zip(runs, metrics), 1):
        a = m["adaptive"]
        if prev is None:
            delta = '<span class="nr-step-delta nr-flat">baseline policy</span>'
        else:
            d = a["correct"] - prev
            cls, sym = ("nr-up", "▲") if d > 0 else ("nr-down", "▼") if d < 0 else ("nr-flat", "=")
            delta = f'<span class="nr-step-delta {cls}">{sym} {d:+d} vs policy {i - 1}</span>' if d else \
                f'<span class="nr-step-delta nr-flat">= same as policy {i - 1}</span>'
        final = i == len(runs)
        cards.append(
            f'<div class="nr-step{" is-final" if final else ""}">'
            f'<div class="nr-step-n">Policy {i}{" · " if final else ""}{"<span class=nr-tag>final</span>" if final else ""}</div>'
            f'<div class="nr-step-name">{esc(r.label)}</div>'
            f'<div class="nr-step-score">{a["correct"]}<small>/{n} correct</small>{delta}</div>'
            f'<div class="nr-step-meta"><b>{a["wrong_releases"]}</b> wrong releases · <b>{a["withheld"]}</b> withheld · '
            f'<b>{a["model_calls"]}</b> model calls<br>est. cost <b>{esc(cost_text(a))}</b> · '
            f'median <b>{esc(ms(a["latency_ms_median"]))} ms</b></div></div>')
        prev = a["correct"]
    return f'<div class="nr-steps" role="list" aria-label="Correct answers by policy">{"".join(cards)}</div>'


def verdict_items(a: dict, b: dict, n: int) -> list[tuple[str, str, str, str]]:
    """(css class, heading, value, detail) for accuracy, estimated cost and median latency, adaptive vs always-large.
    Each carries a word and a symbol, never colour alone."""
    c = pdata.compare(a, b)
    d = c["correct_diff"]
    acc = ("good" if d > 0 else "bad" if d < 0 else "", "Accuracy",
           f"{a['correct']}/{n} vs {b['correct']}/{n}",
           f"▲ {d:+d} correct: better" if d > 0 else f"▼ {d:+d} correct: worse" if d < 0 else "= tied")
    if c["cost_comparable"] and c["saving_fraction"] is not None:
        f = c["saving_fraction"]
        cost = ("good" if f > 0 else "tradeoff" if f < 0 else "", "Estimated cost",
                f"{abs(f):.1%} lower" if f > 0 else f"{abs(f):.1%} higher" if f < 0 else "same",
                f"{'✓ cheaper' if f > 0 else '⚠ dearer: trade-off' if f < 0 else '= same'} · "
                f"{usd(a['cost_usd'])} vs {usd(b['cost_usd'])}")
    else:
        cost = ("", "Estimated cost", "not comparable",
                "a total is incomplete, so no saving is claimed; see the table")
    if c["latency_diff_ms"] is not None and c["latency_ratio"] is not None:
        r = c["latency_ratio"] - 1
        lat = ("tradeoff" if r > 0 else "good", "Median latency",
               f"{abs(r):.1%} {'slower' if r > 0 else 'faster'}",
               f"{'⚠ slower: trade-off' if r > 0 else '✓ faster'} · {ms(a['latency_ms_median'])} vs "
               f"{ms(b['latency_ms_median'])} ms")
    else:
        lat = ("", "Median latency", "unavailable", "no latency measured")
    return [acc, cost, lat]


def verdicts_html(a: dict, b: dict, n: int) -> str:
    out = []
    for i, (cls, k, v, s) in enumerate(verdict_items(a, b, n)):
        out.append(f'<div class="nr-verdict {cls}{" primary" if i == 0 else ""}"><div class="nr-verdict-k">{esc(k)}</div>'
                   f'<div class="nr-verdict-v">{esc(v)}</div><div class="nr-verdict-s">{esc(s)}</div></div>')
    return f'<div class="nr-verdicts" aria-label="Adaptive compared with always-large">{"".join(out)}</div>'


def versus_html(run, index: int) -> str:
    large_models = sorted({m for p in run.pairs.values() for m in (p["always_large"].get("models") or [])})
    return (f'<div class="nr-versus">'
            f'<div class="nr-side is-adaptive"><div class="nr-side-k">Selected · adaptive NeuroRoute</div>'
            f'<div class="nr-side-v">{index}. {esc(run.label)}</div></div>'
            f'<div class="nr-vs" aria-hidden="true">vs</div>'
            f'<div class="nr-side"><div class="nr-side-k">Always-large · same live run</div>'
            f'<div class="nr-side-v">{esc(", ".join(large_models) or "large tier")} · run {esc(run.run_id)}</div></div>'
            f'</div>')


def _finish(f) -> tuple[str, str]:
    if f == "length":
        return "cut", "✂ cut off at cap"
    if f == "stop":
        return "ok", "✓ finished"
    return "", f"finish {f}" if f else "finish not recorded"


def sequence_html(rec: dict) -> str:
    """The recorded model calls as chips. A same-model retry (dashed, ↻) and an escalation to another tier (solid,
    ⇧) look and read differently."""
    steps = pdata.attempts(rec)
    if not steps:
        return '<div class="nr-seq"><span class="nr-hop other">no model call recorded</span></div>'
    parts = []
    for s in steps:
        if s["attempt"] > 1:
            kind = s["kind"]
            why = " · after a cutoff" if "after a cutoff" in kind else \
                " · draft not accepted" if "not accepted" in kind else ""
            if kind.startswith("same-model retry"):
                parts.append(f'<span class="nr-hop retry">↻ same model, larger cap{esc(why)}</span>')
            elif kind.startswith("escalation"):
                parts.append(f'<span class="nr-hop escalate">⇧ {esc(kind.split(",")[0])}{esc(why)}</span>')
            else:
                parts.append(f'<span class="nr-hop other">{esc(kind)}</span>')
        cls, fin = _finish(s["finish"])
        tier = s["tier"] or "tier unavailable"
        cap = f"cap {s['cap']}" if s["cap"] is not None else "cap unavailable"
        parts.append(f'<div class="nr-call"><div class="nr-call-t">{esc(tier)} · {esc(cap)}</div>'
                     f'<div class="nr-call-m">{esc(s["model"] or "model unavailable")}</div>'
                     f'<div class="nr-call-f {cls}">{esc(fin)}</div></div>')
    return f'<div class="nr-seq" aria-label="Model calls in order">{"".join(parts)}</div>'


def home_strip_html(prog) -> str:
    runs, n = prog.runs, len(prog.ids)
    metrics = [{arm: pdata.arm_metrics(r, arm) for arm in ("adaptive", "always_large")} for r in runs]
    final_a, final_b = metrics[-1]["adaptive"], metrics[-1]["always_large"]
    return ('<h2 class="nr-section-title">Saved live evidence</h2>'
            f'<p class="nr-sub">Three adaptive routing policies, each a separate live run on the same {n} preregistered '
            'development questions, rescored with the current scorer. Read from disk: no API key, server or model call.</p>'
            + steps_html(runs, metrics, n)
            + '<p class="nr-sub" style="margin-top:18px">Final policy against always-large from its own run:</p>'
            + verdicts_html(final_a, final_b, n)
            + '<p style="margin:16px 0 6px"><a class="nr-link-more" href="Policy_progression" target="_self">'
              'Open Policy progression for every figure and the model calls behind them →</a></p>')
