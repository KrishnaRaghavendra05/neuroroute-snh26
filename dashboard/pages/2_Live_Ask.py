"""Live Ask: send one question (optionally with a PNG or WAV) to a running NeuroRoute API (POST /ask) and
show what it did. The backend owns routing, the Groq key and inference; this page only sends the question and
renders the returned trace.

Nothing is sent when the page opens, while typing, when a file is chosen, or on any rerun: exactly one POST per
press of "Ask NeuroRoute" with a nonblank question (and, in Image/Audio mode, a valid attachment), never retried.
The "Answer length" selector sits inside the same form, so changing it sends nothing. The result is stored with
the question, length and attachment summary that produced it (never the attachment bytes). Every press clears it
first, so a failed or blank submission never shows the previous answer; plain reruns keep it. Switching the
input mode, or changing, replacing or removing the attachment, clears it too: an answer is never shown next to a
file it was not computed from.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import live_ask  # noqa: E402
import theme  # noqa: E402

st.set_page_config(page_title="Live Ask · NeuroRoute", layout="wide")
theme.page_header("live", "Live Ask", kicker="Your question · real backend",
                  lead="Ask NeuroRoute a question of your own, with an image or a recording if you like, and see "
                       "the compute path it chose.")

live_ask.body()
