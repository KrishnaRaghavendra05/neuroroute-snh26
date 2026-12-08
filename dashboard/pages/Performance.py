"""Performance: the recorded evidence, three sections that are never combined.

- Adaptive vs Fixed (lead): the 18-question development run, adaptive NeuroRoute vs always-large.
- Reliability study: the 31-question Optimized vs Reliable profile run (packaged, sha256-verified evidence).
- Policy progression: the three adaptive policies run against always-large on the same 18 questions.

The saved benchmark runs on this machine open in the Benchmark run viewer (pages/Benchmark_runs.py). Read only:
no API key, no server, no inference, nothing is re-run or rescored. ?section=adaptive|reliability|policy picks
the section (old Policy progression and Reliability study URLs still open their own pages).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import policy_section  # noqa: E402
import reliability_section as rs  # noqa: E402
import theme  # noqa: E402

SECTIONS = {"adaptive": "Adaptive vs Fixed", "reliability": "Reliability study", "policy": "Policy progression"}

st.set_page_config(page_title="Performance · NeuroRoute", layout="wide")
theme.page_header("performance", "Performance",
                  lead="What the recorded runs show, trade-offs included. Each study is reported on its own, with its "
                       "own questions and denominators; these are small development experiments, not a general "
                       "accuracy claim.")

wanted = st.query_params.get("section")
if "perf_section" not in st.session_state:
    st.session_state["perf_section"] = wanted if wanted in SECTIONS else "adaptive"
section = st.segmented_control("Section", list(SECTIONS), key="perf_section", format_func=SECTIONS.get,
                               label_visibility="collapsed") or "adaptive"


def adaptive() -> None:
    try:
        s1 = rs.study1()
    except Exception as e:  # noqa: BLE001  (any loader problem is shown, never hidden)
        st.info(f"The 18-question comparison is unavailable here: {e}")
        return
    a, b, q = s1["adaptive"], s1["always_large"], s1["adaptive"]["questions"]
    parts = [f"<b>{a['correct']}/{q}</b> correct vs {b['correct']}/{q}",
             f"<b>{a['wrong_releases']}</b> wrong answers released vs {b['wrong_releases']}"]
    if a["cost_complete"] and b["cost_complete"]:
        ch = 100 * (a["cost_usd"] - b["cost_usd"]) / b["cost_usd"]
        parts.append(f"<b>{abs(ch):.1f}% {'lower' if ch < 0 else 'higher'}</b> estimated cost")
    if a["latency_ms_median"] and b["latency_ms_median"]:
        dl = 100 * (a["latency_ms_median"] - b["latency_ms_median"]) / b["latency_ms_median"]
        parts.append(f"<b>{abs(dl):.1f}% {'higher' if dl > 0 else 'lower'}</b> median latency"
                     + (" (the trade-off: checks take time)" if dl > 0 else ""))
    st.html('<p class="nr-perf-lead">Adaptive NeuroRoute against sending every question to the large model, with the '
            f"same tools, on {q} development questions: " + " · ".join(parts) + ".</p>")
    rs.study1_block()


if section == "adaptive":
    adaptive()
elif section == "reliability":
    s, traces = rs.load()
    rs.study2_block(s)
    with st.expander("Five recorded pathways from this run", expanded=False):
        rs.traces_block(traces)
else:
    policy_section.body()

st.html('<p class="nr-sectnav">Saved benchmark runs on this machine, question by question: '
        '<a class="nr-link2" href="Benchmark_runs" target="_self">Benchmark run viewer →</a></p>')
