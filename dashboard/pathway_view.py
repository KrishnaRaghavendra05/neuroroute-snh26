"""Streamlit side of the pathway renderer: mounts the offline SVG/JS component (assets/pathway) and draws the
compact metric strip. The component receives the graph as JSON data, separate from its code, inserts every
string as text, and never sends a value back, so clicking, replaying, zooming or panning it never reruns the
page and never reaches the API.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import streamlit as st

from theme import esc

ASSETS = Path(__file__).resolve().parent / "assets" / "pathway"
COMPONENT_NAME = "neuroroute_pathway"


def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


@st.cache_resource(show_spinner=False)
def _component(js_mtime: int, css_mtime: int):
    """Registered once per asset version (a changed asset file registers the new code)."""
    return st.components.v2.component(COMPONENT_NAME, html='<div class="nrp-root"></div>', css=_asset("pathway.css"),
                                      js=_asset("pathway.js"))


def component():
    return _component((ASSETS / "pathway.js").stat().st_mtime_ns, (ASSETS / "pathway.css").stat().st_mtime_ns)


def graph_uid(graph: dict) -> str:
    """Stable id of a graph's content: the renderer auto-replays a given graph at most once per browser tab."""
    return hashlib.sha256(json.dumps(graph, sort_keys=True, default=str).encode()).hexdigest()[:16]


def pathway(graph: dict, key: str, autoplay: bool = True) -> None:
    component()(data={"view": "pathway", "graph": graph, "uid": graph_uid(graph), "autoplay": autoplay}, key=key)


def evidence(graph: dict, key: str) -> None:
    component()(data={"view": "evidence", "graph": graph}, key=key)


def _strip(rows, label: str) -> str:
    cells = "".join(
        f'<div class="nr-m"><span class="nr-m-k">{esc(k)}</span><span class="nr-m-v">{esc(v)}</span>'
        f'<span class="nr-m-n">{esc(n)}</span></div>' for k, v, n in rows)
    return f'<div class="nr-mstrip" role="list" aria-label="{esc(label)}">{cells}</div>'


def metrics_html(graph: dict) -> str:
    """The compact metric strip. Every value comes from the graph (itself from the trace); missing values say so."""
    return _strip(graph.get("metrics") or [], "Request metrics")


PRIMARY_METRICS = ("Model calls (used / allowed)", "Estimated cost")  # plus the time row, whose label varies


def split_metrics(graph: dict) -> tuple[list, list]:
    """(primary, detailed): response time, model calls and estimated cost first; every other row, unchanged and
    in its original order, second. Nothing is dropped or recomputed."""
    rows = graph.get("metrics") or []
    primary = [r for i, r in enumerate(rows) if i == 0 or r[0] in PRIMARY_METRICS]
    return primary, [r for r in rows if r not in primary]


def metrics(graph: dict) -> None:
    """Progressive disclosure: the three primary metrics, then the rest in a collapsed "Detailed metrics"."""
    primary, detail = split_metrics(graph)
    st.html(f'<div class="nr-mprimary">{_strip(primary, "Primary request metrics")}</div>')
    if detail:
        with st.expander("Detailed metrics", expanded=False):
            st.html(f'<div class="nr-mdetail">{_strip(detail, "Detailed request metrics")}</div>')


def provenance_html(graph: dict, extra: str = "") -> str:
    return (f'<p class="nr-prov {esc(graph.get("provenance"))}"><span>{esc(graph.get("provenance_label"))}</span>'
            + (f" {esc(extra)}" if extra else "") + "</p>")


OUTCOME_HEAD = {"released_answer": ("released", "Answer released"), "clarification": ("clarification", "Clarification needed"),
                "withheld_answer": ("withheld", "Answer withheld"), "budget_stop": ("withheld", "Stopped by the budget"),
                "execution_failure": ("failed", "No answer released")}


def outcome_html(trace: dict, graph: dict) -> str:
    """The outcome first: the released answer, the clarification question, or why nothing was released. A
    withheld draft is never shown here as an answer (the evidence panel keeps it collapsed and labelled)."""
    term = (graph.get("terminal") or {}).get("type") or "execution_failure"
    cls, head = OUTCOME_HEAD.get(term, OUTCOME_HEAD["execution_failure"])
    ev = graph.get("evidence") or {}
    if term == "released_answer":
        body = trace.get("answer") or ""
        sub = ev.get("label_text") or ""
        if ev.get("completion"):  # only with evidence of a deterministic completion (pathway_graph.completion_evidence)
            sub += " · answered without a model call (0 tokens, $0)"
        elif any(n.get("type") == "execution_unavailable" for n in graph.get("nodes") or []):
            sub = ("Execution details unavailable: the response recorded no steps, so how this answer was produced "
                   "cannot be shown")
    elif term == "clarification":
        c = trace.get("clarification") or {}
        body = c.get("question") or "unavailable"
        sub = c.get("reason") or trace.get("stop_reason") or ""
    else:
        body = trace.get("stop_reason") or {"budget_stop": "A needed model call was blocked by the request budget."}.get(
            term, "No answer was released.")
        sub = f"status {trace.get('status') or 'unavailable'} · stop code {trace.get('stop_code') or 'none'}" + (
            " · a draft existed but was held back (see the evidence panel)" if trace.get("draft") else "")
    return (f'<div class="nr-outcome {cls}" role="status"><p class="nr-outcome-k">{esc(head)}</p>'
            f'<p class="nr-outcome-v">{esc(body)}</p>' + (f'<p class="nr-outcome-s">{esc(sub)}</p>' if sub else "")
            + "</div>")
