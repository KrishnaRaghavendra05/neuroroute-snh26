"""Policy progression: how successive adaptive policies compare with always-large,
from saved live benchmark runs. Read only: no API key, no server, no inference.

Reads the experiment folders named in progression_data.DEFAULT_EXPERIMENTS from
NEUROROUTE_EXPERIMENTS_DIR if set, else the neuroroute_eval_logs folder next to the
repo if present, else the copies packaged in demo_data/policy_progression. Correctness is rescored in memory with the current scorer; every other
figure is the saved run's own measurement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_data as bd  # noqa: E402
import progression_data as pdata  # noqa: E402
import progression_view as pv  # noqa: E402
import theme  # noqa: E402

ARM_LABEL = {"adaptive": "Adaptive NeuroRoute", "always_large": "Always-large (matched tools)"}
VERDICT = {"correct": "✅ Correct", "incorrect": "❌ Incorrect", "ambiguous": "⚠️ Ambiguous (scored incorrect)",
           "unanswered": "⛔ Unanswered (scored incorrect)"}
FEATURED = {  # what each example demonstrates; the evidence shown below it comes from the saved records
    "dev-sequences-1": "Accuracy: a cut-off reply recovered by a same-model retry",
    "dev-budget-1": "Cost: the price-based drafter switches Qwen for GPT-OSS-120B",
    "dev-dorm-fees-2": "Escalation: a rejected small-model draft moves up a tier",
}


def ms(v) -> str:
    return f"{v:,.1f}" if isinstance(v, (int, float)) else "unavailable"


def usd(v) -> str:
    """Fixed 8 decimals so sub-cent amounts line up across runs."""
    return f"${v:.8f}" if isinstance(v, (int, float)) else "unavailable"


def cost_cell(m: dict) -> str:
    if m["cost_complete"]:
        return usd(m["cost_usd"])
    return f"incomplete (known-cost subtotal {usd(m['known_cost_usd'])}; {'; '.join(m['cost_gaps'])})"


def row_cost(rec: dict) -> str:
    if bd.cost_incomplete(rec) or not isinstance(rec.get("cost_usd"), (int, float)):
        why = "; ".join(bd.cost_gaps(rec)) or "unknown charges"
        return f"incomplete (known-cost subtotal {usd(rec.get('priced_cost_usd'))}; {why})"
    return usd(rec["cost_usd"])


def path(rec: dict) -> str:
    steps = pdata.attempts(rec)
    return " → ".join([f"{steps[0]['tier']} {steps[0]['cap']}"] + [
        f"{'retry' if s['kind'].startswith('same-model') else s['tier']} {s['cap']}" for s in steps[1:]]
    ) if steps else "no model call"


def short(run, i: int) -> str:
    return f"{i}. {run.label}"




def body() -> None:
    """The pages/3_Policy_progression.py page body (shared by that URL and the redesigned pages)."""

    source_root, source_kind = pdata.experiments_source()
    try:
        prog = pdata.load_progression(source_root)
    except pdata.ProgressionError as e:
        st.error(f"Cannot compare the saved runs: {e}")
        st.caption(f"Runs read from {pdata.SOURCE_LABELS[source_kind]}: `{source_root}` "
                   f"(set `{pdata.EXPERIMENTS_ENV}` to use another folder).")
        st.stop()

    n = len(prog.ids)
    runs = prog.runs
    metrics = [{arm: pdata.arm_metrics(r, arm) for arm in bd.ARMS} for r in runs]
    sample = f"{n} preregistered development questions" + (", one per family" if prog.one_per_family else "")
    order = ("adaptive ran first, then always-large, for every question"
             if all(r.adaptive_first for r in runs) else "the adaptive/always-large order differs between questions")
    st.info(f"**Sample:** {sample}. Each policy is a **separate live execution** of the same questions; within "
            f"each run {order}. Each policy is compared with the always-large arm from **its own run**.")

    # ---- the progression (first screen) ------------------------------------------------------------------
    st.subheader("Adaptive NeuroRoute, policy by policy")
    st.html(pv.steps_html(runs, metrics, n))
    st.caption("Exact figures for each policy (adaptive arm):")
    table = pd.DataFrame([{
        "Policy": short(r, i),
        f"Correct (of {n})": str(m["adaptive"]["correct"]),
        "Wrong releases": str(m["adaptive"]["wrong_releases"]),
        "Withheld": str(m["adaptive"]["withheld"]),
        "Model calls": str(m["adaptive"]["model_calls"]),
        "Est. total cost (USD)": cost_cell(m["adaptive"]),
        "Median latency (ms)": ms(m["adaptive"]["latency_ms_median"]),
    } for i, (r, m) in enumerate(zip(runs, metrics), 1)]).set_index("Policy")
    st.table(table)


    def tradeoff(m: dict) -> dict:
        a, b = m["adaptive"], m["always_large"]
        c = pdata.compare(a, b)
        acc = f"{a['correct']} vs {b['correct']}" + (f" ({c['correct_diff']:+d})" if c["correct_diff"] else " (tied)")
        if c["cost_comparable"] and c["saving_fraction"] is not None:
            f = c["saving_fraction"]
            cost = (f"{usd(a['cost_usd'])} vs {usd(b['cost_usd'])} ("
                    + (f"{f:.1%} cheaper" if f > 0 else f"{-f:.1%} dearer" if f < 0 else "same") + ")")
        else:
            cost = f"not comparable: {cost_cell(a)} vs {cost_cell(b)}"
        lat = "unavailable" if c["latency_diff_ms"] is None else (
            f"{ms(a['latency_ms_median'])} vs {ms(b['latency_ms_median'])} ms ({c['latency_ratio'] - 1:+.1%})")
        return {f"Correct vs always-large (of {n})": acc, "Est. cost vs always-large": cost,
                "Median latency vs always-large": lat,
                "Always-large wrong releases": str(b["wrong_releases"])}


    st.markdown("**Trade-off against always-large from the same run**")
    st.table(pd.DataFrame([{"Policy": short(r, i), **tradeoff(m)} for i, (r, m) in enumerate(zip(runs, metrics), 1)])
             .set_index("Policy"))
    st.caption("Saved live runs, read from disk; no API key or server is needed. Correct = rescored with the current "
               "scorer (one scoring basis for all runs). Calls, cost and latency are the measurements each run saved. "
               f"Runs read from {pdata.SOURCE_LABELS[source_kind]}.")

    notes = []
    for i, (r, m) in enumerate(zip(runs, metrics), 1):
        for arm in bd.ARMS:
            ch = [c for c in pdata.rescore_changes(r) if c[1] == arm]
            if ch:
                notes.append(f"run {i} ({r.label}), {ARM_LABEL[arm]}: recorded **{m[arm]['recorded_correct']}/{n}**, "
                             f"rescored **{m[arm]['correct']}/{n}** — "
                             + ", ".join(f"{row} recorded `{old}`, now `{new}`" for row, _, old, new in ch))
    if notes:
        st.warning("**Recorded vs rescored.** " + "; ".join(notes) + ". The saved files are unchanged; every run is "
                   "counted with the current scorer so the policies share one scoring basis.")

    for i, r in enumerate(runs, 1):
        st.markdown(f"**{i}. {r.label}** — {r.description} Run `{r.run_id}`, code {r.revision}.")

    # ---- one policy vs always-large from the same run -----------------------------------------------------
    st.header("Compare a policy with always-large from the same run")
    labels = [short(r, i) for i, r in enumerate(runs, 1)]
    pick = st.radio("Policy", labels, index=len(labels) - 1, horizontal=True, key="pp_policy")
    k = labels.index(pick)
    run, a, b = runs[k], metrics[k]["adaptive"], metrics[k]["always_large"]
    cmp = pdata.compare(a, b)
    st.html(pv.versus_html(run, k + 1))
    with st.container(key="pp_tiles"):
        d = st.columns([1.25, 1, 1])
        diff = cmp["correct_diff"]
        d[0].metric(f"Correct (adaptive, of {n})", f"{a['correct']}",
                    (f"{diff:+d} vs always-large ({b['correct']})" if diff else f"tied with always-large ({b['correct']})"),
                    delta_color="normal" if diff else "off")
        if cmp["cost_comparable"] and cmp["saving_fraction"] is not None:
            f = cmp["saving_fraction"]
            d[1].metric("Estimated cost (adaptive)", usd(a["cost_usd"]),
                        f"{-f:+.1%} vs always-large ({usd(b['cost_usd'])}): "
                        + ("cheaper" if f > 0 else "dearer" if f < 0 else "same"), delta_color="inverse")
        else:
            d[1].metric("Estimated cost (adaptive)", "not comparable")
            d[1].caption(f"Adaptive {cost_cell(a)}; always-large {cost_cell(b)}. A saving is only stated when both "
                         "totals are complete; a known-cost subtotal is not a saving.")
        if cmp["latency_diff_ms"] is not None:
            d[2].metric("Median latency (adaptive)", f"{ms(a['latency_ms_median'])} ms",
                        f"{cmp['latency_diff_ms']:+,.1f} ms ({cmp['latency_ratio'] - 1:+.1%}) vs always-large "
                        f"({ms(b['latency_ms_median'])} ms): {'slower' if cmp['latency_diff_ms'] > 0 else 'faster'}",
                        delta_color="inverse")
    st.html(pv.verdicts_html(a, b, n))
    st.caption(f"Run `{run.run_id}` (code {run.revision}), {n} questions, both arms from this one execution.")
    st.table(pd.DataFrame({
        ARM_LABEL["adaptive"]: [bd.fmt_rate(a["correct"], n), bd.fmt_rate(a["recorded_correct"], n), str(a["wrong_releases"]), str(a["withheld"]),
                                str(a["model_calls"]), cost_cell(a), ms(a["latency_ms_median"])],
        ARM_LABEL["always_large"]: [bd.fmt_rate(b["correct"], n), bd.fmt_rate(b["recorded_correct"], n),
                                    str(b["wrong_releases"]), str(b["withheld"]),
                                    str(b["model_calls"]), cost_cell(b), ms(b["latency_ms_median"])],
    }, index=["Correct (rescored)", "Correct (verdicts recorded by the run)", "Wrong releases", "Withheld", "Model calls", "Estimated total cost (USD)",
              "Median latency (ms)"]))
    pc = pdata.paired(run)
    st.caption(f"Paired on the same questions: both right {pc['both_correct']}, only adaptive {pc['adaptive_only']}, "
               f"only always-large {pc['baseline_only']}, both missed {pc['neither']}.")

    # ---- question drill-down ---------------------------------------------------------------------------------
    st.header("Question drill-down")
    st.caption("Adaptive attempts under every policy, and the always-large outcome from the policy selected above.")
    featured = [i for i in FEATURED if i in prog.ids]


    def _choose(row_id: str) -> None:
        st.session_state["pp_question"] = row_id


    if featured:
        st.markdown("**Examples to start with:**")
        chosen = st.session_state.get("pp_question")
        for col, row_id in zip(st.columns(len(featured)), featured):
            on = row_id == chosen
            kind, what = FEATURED[row_id].split(": ", 1)
            with col, st.container(border=True, key=f"pp_ex_{row_id}_{'on' if on else 'off'}"):
                st.html(f'<div class="nr-ex-k">{theme.esc(kind)}{" · showing" if on else ""}</div>'
                        f'<div class="nr-ex-id">{theme.esc(row_id)}</div><div class="nr-ex-d">{theme.esc(what)}</div>')
                st.button(f"Showing {row_id}" if on else f"Show {row_id}", key=f"pp_feat_{row_id}", on_click=_choose,
                          args=(row_id,), type="primary" if on else "secondary", use_container_width=True)
    row_id = st.selectbox("Question ID", prog.ids, key="pp_question",
                          format_func=lambda i: f"★ {i} — {FEATURED[i]}" if i in FEATURED else i)
    row = prog.questions[row_id]
    st.markdown(f"**Question:** {row['question']}")
    key = f"{row['answer']}" + (f" {row['unit']}" if row.get("unit") else "")
    st.caption(f"Evaluation key: {key} · difficulty {row.get('difficulty', '?')} · family {pdata.family(row_id)}")
    st.caption("Not in these saved records, so not shown: the text of a rejected intermediate draft, the confidence "
               "check's reasons, and per-attempt cost or latency. Cost and latency below are measured per question "
               "(the whole row), not per attempt.")


    def render(run, rec: dict, heading: str) -> None:
        st.markdown(f"**{heading}**")
        st.caption(f"Run `{run.run_id}`")
        st.html(pv.sequence_html(rec))
        lines = []
        for at in pdata.attempts(rec):
            show = lambda v: "unavailable" if v is None else v  # noqa: E731
            lines.append(f"{at['attempt']}. **{at['kind']}** — `{show(at['model'])}` ({show(at['tier'])}), "
                         f"cap {show(at['cap'])}, finish `{show(at['finish'])}`")
        st.markdown("\n".join(lines) if lines else "_No model call recorded._")
        note = pdata.drafter_note(run, rec)
        if note:
            st.caption(f"Drafter reason: {note}")
        if rec.get("released") and (rec.get("answer") or "").strip():
            st.markdown("**Released answer:**")
            st.code(rec["answer"], language=None, wrap_lines=True)
        else:
            why = rec.get("error") or rec.get("stop_reason") or "no reason recorded"
            st.warning(f"**Withheld** (`{rec.get('stop_code') or 'none'}`): {why}")
        rs, recorded = rec["rescore"], rec.get("score", {})
        st.markdown(f"**Scorer verdict:** {VERDICT.get(rs['status'], rs['status'])}"
                    + (f" (extracted `{rs['extracted']}`)" if rs.get("extracted") else ""))
        if recorded.get("status") != rs["status"]:
            st.caption(f"Recorded verdict in this run: `{recorded.get('status')}` ({recorded.get('reason', '')}). "
                       f"Current scorer: {rs['reason']}")
        else:
            st.caption(f"Scorer reason: {rs['reason']}")
        st.markdown(f"- **Row cost:** {row_cost(rec)}\n- **Row latency:** {ms(rec.get('latency_ms'))} ms\n"
                    f"- **Model calls:** {rec.get('model_calls')} (escalations counter {rec.get('escalations')})")


    summary_rows = [(f"Adaptive · {i}. {r.label}", r.pairs[row_id]["adaptive"]) for i, r in enumerate(runs, 1)]
    summary_rows.append((f"Always-large · run {k + 1}", run.pairs[row_id]["always_large"]))
    st.table(pd.DataFrame([{
        "Arm and policy": name,
        "Calls (tier cap → …)": path(rec),
        "Outcome": "released" if rec.get("released") else f"withheld ({rec.get('stop_code') or 'none'})",
        "Verdict (rescored)": rec["rescore"]["status"],
        "Row cost (USD)": row_cost(rec),
        "Row latency (ms)": ms(rec.get("latency_ms")),
    } for name, rec in summary_rows]).set_index("Arm and policy"))
    st.caption("On a narrow screen the policies below stack one above another.")

    cols = st.columns(len(runs))
    for i, (col, r) in enumerate(zip(cols, runs), 1):
        with col:
            render(r, r.pairs[row_id]["adaptive"], f"Adaptive · {i}. {r.label}")
    st.divider()
    left, _ = st.columns([1, 1])
    with left:
        render(run, run.pairs[row_id]["always_large"], f"Always-large · same run as {k + 1}. {run.label}")
