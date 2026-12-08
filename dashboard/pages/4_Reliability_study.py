"""Reliability study: two separate recorded live studies, never combined.

Study 1 (adaptive vs always-large, 18 development questions) is read with the same loader as Policy progression.
Study 2 (Optimized vs Reliable profile, 31 knowledge questions) is read from the minimum public evidence packaged
in demo_data/benchmark_v6, verified against its manifest; every figure is computed from the per-question table
and reconciled with the run's metrics.json. The five recorded traces open in the pathway view.

Read only: no API key, no server, no inference, nothing is re-run or rescored.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reliability_section as rs  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Reliability study · NeuroRoute", layout="wide")
theme.page_header("reliability", "Reliability study", kicker="Recorded live benchmarks · two separate studies",
                  lead="What the Reliable profile changes, measured on real model calls. The two studies use different "
                       "questions and baselines, so their numbers are shown apart and never combined.")


s, traces = rs.load()
rs.study1_block()
rs.study2_block(s)
rs.traces_block(traces)
