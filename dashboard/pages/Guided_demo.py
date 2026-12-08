"""Guided demo: five offline steps through the real NeuroRoute pipeline, one pathway each.

Every step runs estimation, planning, tools, confidence checks, escalation and the budget with the real engine
on scripted FIXTURE model replies (dashboard/scenarios.py): no API key, no backend, no network. Results are
cached per step, so Previous/Next and graph interactions never run anything again.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pathway_graph as pg  # noqa: E402
import pathway_view as pv  # noqa: E402
import scenarios  # noqa: E402
import theme  # noqa: E402

STEPS = [  # scenario key, step title, the one-sentence explanation
    ("direct", "A simple question, a small model",
     "An easy fact goes to the smallest model; the confidence check accepts its answer, so one cheap call is enough."),
    ("arithmetic", "A calculation with zero model calls",
     "The calculator computes the product and a deterministic check confirms it, so the planned model call is "
     "skipped: no tokens, no cost."),
    ("vision", "An image, measured rather than guessed",
     "NeuroRoute counts the image's pixels itself, then one model call restates the measured counts."),
    ("escalation", "Escalating when a draft looks wrong",
     "The small model's draft disagrees with the calculator, so the check rejects it and a stronger model answers "
     "instead."),
    ("withhold", "Withholding an unreliable answer",
     "An independent model contradicts the draft and no source can settle it, so NeuroRoute gives no answer rather "
     "than a possibly wrong one."),
]

st.set_page_config(page_title="Guided demo · NeuroRoute", layout="wide")
theme.inject()
st.html(theme.nav_html("tour"))


@st.cache_data(show_spinner=False, max_entries=16)
def step_trace(key: str) -> dict:
    return scenarios.run(scenarios.SCENARIOS[key])


n = len(STEPS)
i = min(max(int(st.session_state.get("tour_i", 0)), 0), n - 1)
key, title, why = STEPS[i]
sc = scenarios.SCENARIOS[key]

bar = "".join(f'<span class="{"on" if j <= i else ""}"></span>' for j in range(n))
st.html(f'<div class="nr-tourbar" role="progressbar" aria-valuemin="1" aria-valuemax="{n}" aria-valuenow="{i + 1}" '
        f'aria-label="Guided demo progress">{bar}</div>'
        f'<p class="nr-tour-k">Guided demo · step {i + 1} of {n} · offline, simulated model replies</p>'
        f'<h1 class="nr-tour-t">{theme.esc(title)}</h1>'
        f'<p class="nr-scn-q"><b>Question</b>&nbsp; {theme.esc(sc.question)}'
        + (f' <span class="nr-scn-p">· attached image: {sc.image[0]} red and {sc.image[1]} blue pixels (generated)</span>'
           if sc.image else "") + "</p>")

trace = step_trace(key)
graph = pg.build(trace, provenance="offline_fixture", title=sc.title)
st.html(pv.outcome_html(trace, graph))
st.html(f'<p class="nr-tour-why">{theme.esc(why)}</p>')
prev_c, next_c, exit_c = st.columns([1, 1.2, 3], vertical_alignment="center")
with prev_c:
    if st.button("← Previous", key="tour_prev", disabled=i == 0, use_container_width=True):
        st.session_state["tour_i"] = i - 1
        st.rerun()
with next_c:
    if i < n - 1:
        if st.button("Next →", key="tour_next", type="primary", use_container_width=True):
            st.session_state["tour_i"] = i + 1
            st.rerun()
    else:
        st.html('<a class="nr-cta nr-cta-sm" href="Playground" target="_self"><span class="nr-cta-label">Try it yourself'
                '</span><span class="nr-cta-arrow" aria-hidden="true">→</span></a>')
with exit_c:
    st.html('<a class="nr-quiet" href="./" target="_self">Exit demo</a>')

st.html(pv.metrics_html(graph))
pv.pathway(graph, key=f"tour_path_{key}")

st.html('<p class="nr-prov offline_fixture"><span>Simulated model replies</span>Each step runs the real NeuroRoute '
        "code (estimation, routing, tools, confidence checks, escalation, budget) on scripted fixture replies; token "
        "counts and costs are fixture data. No API key, backend or network is used.</p>")
