"""How It Works: the six stages of a request, then real pathways for seven kinds of question.

Each example runs the real NeuroRoute pipeline offline on scripted FIXTURE model replies (dashboard/scenarios.py)
and is drawn with the same pathway renderer as the Playground: no API key, backend or network.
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

STAGES = [
    ("Input", "Your question, plus an optional image or recording."),
    ("Complexity estimate", "A fast local estimate of how hard the question is and what it needs: no model call."),
    ("Route plan", "Picks the smallest model, the tools and the checks that question warrants, with a token budget."),
    ("Execution", "Runs tools first (calculator, handbook, references, pixel and audio measurement), then any model."),
    ("Confidence check", "Scores the draft against tool results, sources and, when planned, an independent model."),
    ("Release, escalate or stop", "Releases a trusted answer, retries or escalates to a stronger model, or withholds."),
]
EXAMPLES = [  # scenario key, short label
    ("direct", "Easy fact"), ("arithmetic", "Calculator"), ("handbook", "Retrieval"), ("vision", "Image"),
    ("audio", "Audio"), ("crosscheck", "Independent check"), ("escalation", "Escalation"),
]

st.set_page_config(page_title="How It Works · NeuroRoute", layout="wide")
theme.page_header("how", "How NeuroRoute works",
                  lead="Every request gets its own plan: as little computation as the question needs, and as much "
                       "checking as the answer needs.")

st.html('<ol class="nr-flow" aria-label="The six stages of a request">' + "".join(
    f'<li class="nr-flow-s"><p class="nr-flow-t">{theme.esc(t)}</p><p class="nr-flow-d">{theme.esc(d)}</p></li>'
    for t, d in STAGES) + "</ol>")


@st.cache_data(show_spinner=False, max_entries=16)
def example_trace(key: str) -> dict:
    return scenarios.run(scenarios.SCENARIOS[key])


st.html('<h2 class="nr-h2">See it on real questions</h2>'
        '<p class="nr-prov offline_fixture"><span>Simulated model replies</span>The real NeuroRoute code runs each '
        "example offline; model replies, token counts and costs are scripted fixture data.</p>")
labels = dict(EXAMPLES)
key = st.pills("Example", list(labels), default="direct", key="how_example", selection_mode="single",
               format_func=labels.get, label_visibility="collapsed") or "direct"
sc = scenarios.SCENARIOS[key]
st.html(f'<div class="nr-scn"><p class="nr-scn-t">{theme.esc(sc.title)}</p><p class="nr-scn-b">{theme.esc(sc.blurb)}</p>'
        f'<p class="nr-scn-q"><b>Question</b>&nbsp; {theme.esc(sc.question)}</p></div>')
trace = example_trace(key)
graph = pg.build(trace, provenance="offline_fixture", title=sc.title)
st.html(pv.outcome_html(trace, graph))
st.html(pv.metrics_html(graph))
pv.pathway(graph, key=f"how_path_{key}")

st.html('<h2 class="nr-h2">The details</h2>')
with st.expander("How a model is chosen", expanded=False):
    st.markdown("Three tiers: **small** (`openai/gpt-oss-20b`), **medium** (`qwen/qwen3.8-27b`) and **large** "
                "(`openai/gpt-oss-120b`). The plan starts at the smallest tier the estimate allows. When the work can "
                "be finished by a tool (arithmetic, counting, element and unit facts, image and audio measurements) "
                "the model call is skipped entirely. A rejected draft moves to a stronger tier only if the budget "
                "allows it.")
with st.expander("Token budgets", expanded=False):
    st.markdown("Each request has an output-token budget and a model-call limit. The answer-length setting sets "
                "the cap per answer call: **Brief** 128 tokens, **Auto** 512, **Detailed** 2,048. Reasoning tokens "
                "count against the cap, so a reply cut off by its cap can be retried once on the same model with a "
                "larger cap: a retry, not an escalation. Nothing runs past the request budget.")
with st.expander("Confidence and verification", expanded=False):
    st.markdown("A draft is scored against what can be checked: calculator and measurement results, handbook "
                "passages, trusted references and, when planned, an independent model that answers without seeing "
                "the draft. Agreement between two models is reported as agreement, not proof. A score below the "
                "threshold rejects the draft.")
with st.expander("Cost tracking", expanded=False):
    st.markdown("Every model call records its input, output and reasoning tokens, and the cost is computed from the "
                "published per-token rates of that model. Answers completed locally cost nothing and are shown with "
                "0 model calls. When usage is missing, the cost is marked unavailable rather than guessed.")
with st.expander("When NeuroRoute stops", expanded=False):
    st.markdown("It stops as soon as an answer passes its check. Otherwise it retries or escalates while the budget "
                "and call limit allow. If no draft can be trusted, it **withholds** the answer and records why, "
                "rather than releasing something possibly wrong. Ambiguous questions get a clarification request "
                "instead of a guess.")
