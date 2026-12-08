"""Playground: the main interactive experience.

Two clearly separated modes:
- "Ask NeuroRoute" sends your question (text, PNG or WAV) to a running NeuroRoute API: the same code as the
  Live Ask page (live_ask.body), one POST per press, never retried, never sent on a rerun.
- "Offline demo" replays real routing on scripted provider replies: no backend, no API key, no network
  (explore_section.body, the same code as the Explore a route page).

A one-line backend status (GET /health on the local API, at most every 15 s) tells you whether the backend is
running; whether it holds a Groq key is never visible here (the key stays in the backend).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import explore_section  # noqa: E402
import live_ask  # noqa: E402
import live_client  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Playground · NeuroRoute", layout="wide")
theme.inject()
st.html(theme.nav_html("playground") + '<header class="nr-welcome"><h1>What would you like to ask?</h1>'
        "<p>Ask anything, or attach an image or a recording. NeuroRoute picks the cheapest route it can trust, and "
        "shows you every step it took.</p></header>")

MODES = {"live": "Ask NeuroRoute", "demo": "Offline demo · no backend"}
wanted = st.query_params.get("mode")
if "pg_mode" not in st.session_state:
    st.session_state["pg_mode"] = wanted if wanted in MODES else "live"
mode = st.segmented_control("Playground mode", list(MODES), key="pg_mode", format_func=MODES.get,
                            label_visibility="collapsed") or "live"


@st.cache_data(ttl=15, show_spinner=False)
def backend_up(url: str) -> bool:
    return live_client.health(url)


if mode == "demo":
    st.html('<p class="nr-status up"><i></i>Runs entirely in this browser session: real NeuroRoute routing, '
            "scripted provider replies, no backend or API key.</p>")
    explore_section.body()
else:
    up = backend_up(live_client.api_url())
    st.html(f'<p class="nr-status {"up" if up else "down"}"><i></i>'
            + ("Backend connected. Calculations, measurements and reference facts are answered locally with no API "
               "key; other questions make real, billed model calls with the backend's Groq key."
               if up else "Backend not running. Start it with <code>py scripts/launch.py api --profile scoped_checked"
                          "</code>, or switch to the Offline demo.") + "</p>")
    live_ask.body(intro=False)
