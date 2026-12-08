"""Benchmark run viewer: the read-only browser of benchmark runs written by scripts/benchmark.py (runs/ or
NEUROROUTE_RUNS_DIR), adaptive NeuroRoute vs always-large per question. Linked from Performance. No API key,
no server, no inference.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_browser  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Benchmark run viewer · NeuroRoute", layout="wide")
theme.page_header("runs", "Benchmark run viewer", kicker="Performance · saved runs on this machine",
                  lead="Every question of a saved benchmark run, adaptive NeuroRoute beside always-large.")

run_browser.body()
