"""Explore a route: eleven offline pathway scenarios, each run through the real NeuroRoute pipeline with
scripted model replies, drawn with the same pathway renderer as Live Ask.

No API key, server or network: selecting a scenario runs estimation, planning, tools, confidence checks,
retry/escalation and the budget locally in milliseconds (dashboard/scenarios.py). Model replies, token counts
and costs are scripted FIXTURE data. The result is cached per scenario, so reruns and graph interactions never
run anything again.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import explore_section  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Explore a route · NeuroRoute", layout="wide")
theme.page_header("explore", "Explore a route", kicker="Offline fixture replay · real routing code",
                  lead="Twelve pathways NeuroRoute can take, from a single small-model answer to a withheld draft. "
                       "Pick one and replay what ran, step by step.")

explore_section.body()
