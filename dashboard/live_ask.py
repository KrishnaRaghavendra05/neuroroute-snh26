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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_client  # noqa: E402
import live_view  # noqa: E402
import media_input as mi  # noqa: E402
import theme  # noqa: E402



def body(intro: bool = True) -> None:
    """The pages/2_Live_Ask.py page body (shared by that URL and the redesigned pages). The Playground passes
    intro=False: its own one-line backend status says the same thing."""
    if intro:
        st.caption(f"Sends one request to the NeuroRoute API at `{live_client.api_url()}` when you press **Ask "
                   "NeuroRoute**. Arithmetic, counting, element and unit facts, image and audio measurements and "
                   "clarifications are completed locally with no model call and work without an API key (the backend "
                   "must be running); other questions make real, billed model calls with the backend's Groq key.")

    LENGTH_LABELS = {"Brief": "brief", "Auto": "auto", "Detailed": "detailed"}

    mode = st.segmented_control("Input", list(mi.MODES), default="Text", key="input_mode",
                                help="Text: a question only. Image: a PNG plus a question about it. Audio: a WAV plus a "
                                     "question about it.") or "Text"
    st.html(f'<p class="nr-cap">{theme.esc(mi.CAPABILITIES[mode])}</p>')

    # ---- attachment (outside the form: choosing, replacing or removing a file reruns the page at once) ----------
    info = raw = None
    if mode in mi.KIND:
        kind = mi.KIND[mode]
        gen = st.session_state.setdefault(f"upload_gen_{kind}", 0)
        up = st.file_uploader(f"{'PNG image' if kind == 'image' else 'WAV recording'} (drag and drop, or browse)",
                              type=mi.EXTENSIONS[kind], key=f"upload_{kind}_{gen}",
                              help="The file stays in this browser session and is sent only with the question you submit.")
        if up is not None:
            raw = up.getvalue()
            info = mi.inspect(kind, raw, up.name)
            left, right = st.columns([2, 3], gap="medium")
            with left:
                if info.ok and kind == "image":
                    st.image(mi.preview_png(raw), caption="Preview (small images enlarged, pixels kept sharp)")
                elif info.ok:
                    st.audio(raw, format="audio/wav")
                else:
                    st.error(f"**Cannot use this file.** {info.error}")
            with right:
                rows = "".join(f"<dt>{theme.esc(k)}</dt><dd>{theme.esc(v)}</dd>" for k, v in
                               [("File", info.name), *info.props, ("Fingerprint", f"sha256 {info.short}…")])
                st.html(f'<div class="nr-att {"ok" if info.ok else "bad"}"><p class="nr-att-k">'
                        f'{"Attachment ready" if info.ok else "Attachment rejected"}</p><dl>{rows}</dl></div>')
                if st.button("Remove attachment", key=f"remove_{kind}", icon=":material/close:"):
                    st.session_state[f"upload_gen_{kind}"] = gen + 1   # a fresh, empty uploader
                    st.session_state["live_cleared"] = st.session_state.get("live_result") is not None
                    st.session_state["live_result"] = None
                    st.rerun()


    def _suggest(key: str) -> None:
        pick = st.session_state.get(key)
        if pick:
            st.session_state["question"] = pick
        st.session_state[key] = None


    st.pills("Suggested questions", mi.SUGGESTIONS[mode], key=f"suggest_{mode}", on_change=_suggest,
             args=(f"suggest_{mode}",), help="Fills in the question; nothing is sent until you press Ask NeuroRoute.")

    # ---- stale results: an answer belongs to the mode and the exact file that produced it ----------------------
    signature = (mode, info.digest if info is not None else None)
    prev = st.session_state.get("live_result")
    if prev is not None and prev.get("signature", ("Text", None)) != signature:
        st.session_state["live_result"] = None
        st.session_state["live_cleared"] = True   # kept until the next submission: a replacement may take two reruns
    cleared_note = st.empty()   # filled after the form: a submission in this same run makes the note obsolete

    with st.form("ask_form"):  # typing or changing the selector does not rerun the page until submit
        question = st.text_area("Your question", key="question", height=130, placeholder=mi.PLACEHOLDER[mode])
        length_label = st.radio(
            "Answer length", list(LENGTH_LABELS), index=1, horizontal=True, key="answer_length",
            help="Brief: a short answer (128-token cap). Auto: NeuroRoute decides: short for lookups and "
                 "calculations, at least 512 tokens when the question asks for an explanation or a story. "
                 "Detailed: up to 2,048 tokens per attempt. Longer answers can cost more; the model tier "
                 "and tools do not change.")
        submitted = st.form_submit_button("Ask NeuroRoute", type="primary")

    if submitted:
        st.session_state["live_result"] = None  # every explicit submission, blank included, drops the old result
        st.session_state["live_cleared"] = False
        if not question.strip():
            st.warning("Type a question first. Nothing was sent.")
            st.stop()
        fields = {}
        if mode in mi.KIND:
            if info is None:
                st.warning(f"Attach a {'PNG image' if mode == 'Image' else 'WAV recording'} first, or switch to Text. "
                           "Nothing was sent.")
                st.stop()
            if not info.ok:
                st.warning(f"The attachment cannot be used: {info.error} Nothing was sent.")
                st.stop()
            field, data_url = mi.payload(info, raw)
            fields[field] = data_url
        answer_length = LENGTH_LABELS[length_label]
        waiting = st.empty()  # honest loading state: /ask is synchronous, so there is no progress to stream
        waiting.html('<div class="nr-loading" role="status"><i></i><span><b>Waiting for the NeuroRoute API.</b> '
                     "The backend is estimating, routing and running tools or models now. /ask answers once, when it "
                     "finishes: the pathway appears then, as a replay of the returned trace, not as live progress.</span>"
                     "</div>")
        with st.spinner("Asking NeuroRoute…"):
            outcome = live_client.ask(question, answer_length, **fields)
        del fields  # the request is done: no copy of the attachment is kept
        waiting.empty()
        st.session_state["live_result"] = {"question": question, "answer_length": answer_length, "outcome": outcome,
                                           "signature": signature,
                                           "attachment": info.summary() if info is not None else None}

    result = st.session_state.get("live_result")
    if result is None and st.session_state.get("live_cleared"):
        cleared_note.caption("The input changed, so the previous answer and pathway were cleared.")
    if result is None:
        st.info("Type a question and press **Ask NeuroRoute**. Nothing is sent until you do.")
        st.stop()

    live_view.render(result["question"], result["outcome"], result.get("answer_length"), result.get("attachment"))
