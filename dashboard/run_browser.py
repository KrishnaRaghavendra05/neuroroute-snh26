"""NeuroRoute dashboard home: the opening hero, the saved live evidence, and the
read-only benchmark browser comparing adaptive NeuroRoute with the always-large
baseline from a saved run. No API key, no server, no inference.

    py -m streamlit run dashboard/app.py

The evidence strip reads the packaged policy runs through progression_data (the
same loader as the Policy progression page). The browser reads
runs/<run_id>/summary.json and results.jsonl (written by scripts/benchmark.py);
set NEUROROUTE_RUNS_DIR to read runs from elsewhere. A fresh checkout has no
runs yet, and the page still opens on the hero and the packaged evidence.
"""
from __future__ import annotations

import os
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



def body() -> None:
    """The app.py page body (shared by that URL and the redesigned pages)."""
    theme.section("Benchmark runs on this machine",
                  "Runs written by scripts/benchmark.py into runs/ (or NEUROROUTE_RUNS_DIR). A fresh checkout has none yet.")
    runs_dir = Path(os.environ.get("NEUROROUTE_RUNS_DIR") or bd.RUNS_DIR)
    runs = bd.list_runs(runs_dir)
    if not runs:
        st.warning(f"No saved benchmark runs in `{runs_dir}`. Create an offline sample from the repo root:")
        st.code(bd.SAMPLE_COMMAND, language="powershell")
        st.stop()

    run_dir = st.selectbox("Saved run (newest first)", runs, format_func=lambda p: p.name, key="run")
    try:
        summary, pairs = bd.load_run(run_dir)  # reads only the selected run
    except bd.RunError as e:
        st.error(f"Cannot show this run: {e}")
        st.stop()

    # ---- run overview ---------------------------------------------------------------------------------
    st.header(f"Run {summary['run_id']}")
    if summary.get("fixture"):
        st.warning("**Offline fixture** — model replies, token counts and costs are scripted fixture data, "
                   "and latency measures local code execution only (no network or model).")
    c = st.columns(4)
    c[0].metric("Mode", summary.get("mode", "?"))
    c[1].metric("Split", summary.get("split", "?"))
    c[2].metric("Questions", len(pairs))
    c[3].metric("Code revision", str(summary.get("code_revision", "unknown"))[:7])
    if summary.get("code_dirty") is True:
        c[3].caption("recorded with uncommitted changes")

    # ---- arms side by side (saved summary) -------------------------------------------------------------
    st.subheader("Adaptive vs always-large on the same questions")
    arms = summary["arms"]


    def _ms(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "unavailable"


    table = pd.DataFrame({
        ARM_LABEL[a]: [
            bd.fmt_rate(arms[a].get("correct"), arms[a].get("questions")),
            bd.fmt_rate(arms[a].get("answered"), arms[a].get("questions")),
            _ms(arms[a].get("latency_ms_median")),
            bd.fmt_arm_cost(arms[a]),
            str(arms[a].get("model_calls")),
            str(arms[a].get("escalations")),
        ] for a in bd.ARMS
    }, index=["Correct (of all questions)", "Answered (of all questions)", "Median latency (ms)",
              "Estimated total cost (USD)", "Model calls", "Escalations"])
    st.table(table)
    incomplete = [a for a in bd.ARMS if bd.cost_incomplete(arms[a])]
    if incomplete:
        why = " ".join(f"{ARM_LABEL[a]}: {'; '.join(bd.cost_gaps(arms[a])) or 'unknown charges'}." for a in incomplete)
        st.warning(f"**Cost comparison unavailable.** Some calls have unknown cost. {why} \"Unpriced\" means the model "
                   "has no configured rates. \"Usage unavailable\" means the provider did not supply all token counts "
                   "needed to estimate this call's cost (partial usage, or none, as after a timeout). The known-cost "
                   "subtotal leaves those calls out: a lower subtotal is not a saving.")

    paired = summary["paired"]  # load_run() guarantees all four recorded counts
    st.caption("Paired correctness: how many questions each arm got right")
    st.bar_chart(pd.DataFrame({"questions": [paired[b] for b in bd.PAIRED]},
                              index=["Both right", "Only adaptive", "Only always-large", "Both missed"]))

    # ---- one question, both arms ------------------------------------------------------------------------
    st.subheader("Question detail")
    texts = bd.question_texts(summary)
    row_id = st.selectbox("Question ID", list(pairs), key="question")
    if row_id in texts:
        st.markdown(f"**Question:** {texts[row_id]}")
    else:
        st.caption("Question text unavailable: the dataset file no longer matches this run's recorded version.")

    for col, arm in zip(st.columns(2), bd.ARMS):
        rec = pairs[row_id][arm]
        score = rec.get("score", {})
        with col:
            st.markdown(f"### {ARM_LABEL[arm]}")
            st.markdown(f"**Released:** {'Yes' if rec.get('released') else 'No'} &nbsp;·&nbsp; "
                        f"**Status:** `{rec.get('status')}`")
            if rec.get("released") and rec.get("answer") is not None:
                st.code(rec["answer"], language=None)
            else:
                st.info("No answer released")
            st.markdown(f"**Scorer verdict:** {VERDICT.get(score.get('status'), score.get('status'))}")
            st.caption(f"Scorer reason: {score.get('reason', '')}")
            tiers = " → ".join(rec.get("tiers") or []) or "none"
            stop = rec.get("stop_code") or "none"
            why = rec.get("error") or rec.get("stop_reason")
            st.markdown(
                f"- **Model tiers called:** {tiers}\n"
                f"- **Model calls:** {rec.get('model_calls')} &nbsp; **Escalations:** {rec.get('escalations')}\n"
                f"- **Stop code:** `{stop}`" + (f" — {why}" if why else "") + "\n"
                f"- **Latency:** {_ms(rec.get('latency_ms'))} ms\n"
                f"- **Tokens:** {rec.get('input_tokens')} in / {rec.get('output_tokens')} out "
                f"({rec.get('output_tokens_charged')} charged to the budget)\n"
                f"- **Estimated cost:** {bd.fmt_arm_cost(rec)}")
