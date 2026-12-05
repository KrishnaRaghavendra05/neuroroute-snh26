"""Live Ask: send one typed question to a running NeuroRoute API (POST /ask) and
show what it did. The backend owns routing, the Groq key and inference; this page
only sends the question and renders the returned trace.

Nothing is sent when the page opens, while typing, or on any rerun: exactly one
POST per press of "Ask NeuroRoute" with a nonblank question, never retried. The
"Answer length" selector sits inside the same form, so changing it sends nothing; the
press sends the question and the selected length together. The result is stored
with the question and length that produced it. Every press clears it first,
so a failed or blank submission never shows the previous answer; plain reruns
keep it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import live_client  # noqa: E402
import live_view  # noqa: E402

st.set_page_config(page_title="Live Ask", layout="wide")
st.title("Live Ask")
st.caption(f"Sends your question to the NeuroRoute API at `{live_client.api_url()}`. With a Groq key configured "
           "there, pressing **Ask NeuroRoute** makes real, billed model calls; nothing is sent until you press it.")

LENGTH_LABELS = {"Brief": "brief", "Auto": "auto", "Detailed": "detailed"}

with st.form("ask_form"):  # typing or changing the selector does not rerun the page until submit
    question = st.text_area("Your question", key="question", height=100,
                            placeholder="e.g. What is the capital of Japan? Reply in one sentence.")
    length_label = st.radio(
        "Answer length", list(LENGTH_LABELS), index=1, horizontal=True, key="answer_length",
        help="Brief: a short answer (128-token cap). Auto: NeuroRoute decides: short for lookups and "
             "calculations, at least 512 tokens when the question asks for an explanation or a story. "
             "Detailed: up to 2,048 tokens per attempt. Longer answers can cost more; the model tier "
             "and tools do not change.")
    submitted = st.form_submit_button("Ask NeuroRoute", type="primary")

if submitted:
    st.session_state["live_result"] = None  # every explicit submission, blank included, drops the old result
    if not question.strip():
        st.warning("Type a question first. Nothing was sent.")
        st.stop()
    answer_length = LENGTH_LABELS[length_label]
    with st.spinner("Asking NeuroRoute… (the backend is routing and calling models)"):
        outcome = live_client.ask(question, answer_length)
    st.session_state["live_result"] = {"question": question, "answer_length": answer_length, "outcome": outcome}

result = st.session_state.get("live_result")
if result is None:
    st.info("Type a question and press **Ask NeuroRoute**. Nothing is sent until you do.")
    st.stop()

live_view.render(result["question"], result["outcome"], result.get("answer_length"))
