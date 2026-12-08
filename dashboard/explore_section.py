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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pathway_graph as pg  # noqa: E402
import pathway_view as pv  # noqa: E402
import scenarios  # noqa: E402
import theme  # noqa: E402



def body() -> None:
    """The pages/1_Explore_a_route.py page body (shared by that URL and the redesigned pages)."""
    st.html('<p class="nr-prov offline_fixture"><span>Offline fixture replay</span>Model replies, token counts and costs '
            "are scripted fixture data; estimation, routing, tools, confidence checks, retries, escalation and the budget "
            "run the real NeuroRoute code. Times measure local code only (no network, no model).</p>")


    @st.cache_data(show_spinner=False, max_entries=32)
    def scenario_trace(key: str) -> dict:
        return scenarios.run(scenarios.SCENARIOS[key])


    keys = list(scenarios.SCENARIOS)
    picked = st.pills("Scenario", keys, default=keys[0], key="scenario", selection_mode="single",
                      format_func=lambda k: f"{keys.index(k) + 1}. {scenarios.SCENARIOS[k].title}")
    key = picked or keys[0]
    sc = scenarios.SCENARIOS[key]
    attach = (f" · attached image: {sc.image[0]} red and {sc.image[1]} blue pixels (generated)" if sc.image else
              f" · attached recording: quiet first half, loud second half (generated)" if sc.audio else "")
    st.html(f'<div class="nr-scn"><p class="nr-scn-t">{theme.esc(sc.title)}</p><p class="nr-scn-b">{theme.esc(sc.blurb)}</p>'
            f'<p class="nr-scn-q"><b>Question</b>&nbsp; {theme.esc(sc.question)}</p>'
            f'<p class="nr-scn-p">Policies: {theme.esc(sc.profile)} profile settings{theme.esc(attach)}</p></div>')

    trace = scenario_trace(key)
    graph = pg.build(trace, provenance="offline_fixture", title=sc.title)

    st.html(pv.outcome_html(trace, graph))
    pv.metrics(graph)
    st.html('<h2 class="nr-h2">Computational pathway</h2>')
    pv.pathway(graph, key=f"explore_path_{key}")
    st.html('<h2 class="nr-h2">Evidence and confidence</h2>')
    pv.evidence(graph, key=f"explore_ev_{key}")
    with st.expander("Technical details: the full trace (JSON)", expanded=False):
        st.caption("The serialized trace exactly as the offline pipeline returned it (the same shape POST /ask returns). "
                   "Fixture data: scripted model text, token counts and costs.")
        st.json(trace, expanded=False)
