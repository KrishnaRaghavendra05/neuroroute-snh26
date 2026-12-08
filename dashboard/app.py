"""NeuroRoute home: the neural-route hero, three verified highlights and the ways in (Playground, Performance,
the guided demo). No API key, no server, no inference.

    py -m streamlit run dashboard/app.py

The highlights are computed when the page opens from the packaged 31-question Reliability study evidence
(demo_data/benchmark_v6, verified against its sha256 manifest by v6_data); nothing here is typed in by hand.
The saved-run browser that used to live here is the Benchmark run viewer (pages/Benchmark_runs.py), linked
from Performance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theme  # noqa: E402
import v6_data  # noqa: E402

st.set_page_config(page_title="NeuroRoute", layout="wide")
theme.hero()


@st.cache_data(show_spinner=False)
def highlights() -> dict:
    """Reliable vs Optimized, 31 questions: correct outcomes, output tokens saved, answers with no model call."""
    s = v6_data.load()
    o, r = s.arms["optimized"], s.arms["reliable"]
    return {"correct": r["correct_auto"]["n"], "of": r["correct_auto"]["d"],
            "fewer_tokens": 1 - r["output_tokens"] / o["output_tokens"], "zero_call": r["zero_call"],
            "o_tokens": o["output_tokens"], "r_tokens": r["output_tokens"], "o_correct": o["correct_auto"]["n"],
            "wrong_o": o["incorrect_releases"]["n"], "wrong_r": r["incorrect_releases"]["n"]}


try:
    h = highlights()
except v6_data.V6Error as e:  # unverified evidence: no figure is shown
    st.caption(f"Performance highlights unavailable: the packaged evidence could not be verified ({e}).")
else:
    st.html(
        '<section aria-label="Highlights"><div class="nr-hl">'
        f'<div class="nr-hl-i"><div class="nr-hl-v">{h["correct"]}<em>/</em>{h["of"]}</div>'
        f'<p class="nr-hl-k">correct outcomes with the Reliable profile (Optimized: {h["o_correct"]}/{h["of"]})</p></div>'
        f'<div class="nr-hl-i"><div class="nr-hl-v">{round(100 * h["fewer_tokens"])}<em>%</em></div>'
        f'<p class="nr-hl-k">fewer output tokens ({h["r_tokens"]:,} vs {h["o_tokens"]:,})</p></div>'
        f'<div class="nr-hl-i"><div class="nr-hl-v">{h["zero_call"]}</div>'
        '<p class="nr-hl-k">answers delivered without any model call</p></div>'
        '</div>'
        f'<p class="nr-hl-foot">From the recorded 31-question Reliability study: Reliable vs Optimized NeuroRoute profiles, '
        f'one paired live run, automated grading (wrong releases {h["wrong_r"]} vs {h["wrong_o"]}). A development study, '
        'not a general accuracy claim. <a class="nr-link2" href="Performance?section=reliability" target="_self">'
        'See the evidence →</a></p></section>')
