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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import policy_section  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Policy progression · NeuroRoute", layout="wide")
theme.page_header("policy", "Policy progression", kicker="Saved live runs · no API key, server or model calls",
                  lead="Each adaptive routing policy against the always-large baseline from its own live run, on the "
                       "same preregistered development questions.")

policy_section.body()
