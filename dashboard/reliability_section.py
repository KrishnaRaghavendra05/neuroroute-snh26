"""Reliability study: two separate recorded live studies, never combined.

Study 1 (adaptive vs always-large, 18 development questions) is read with the same loader as Policy progression.
Study 2 (Optimized vs Reliable profile, 31 knowledge questions) is read from the minimum public evidence packaged
in demo_data/benchmark_v6, verified against its manifest; every figure is computed from the per-question table
and reconciled with the run's metrics.json. The five recorded traces open in the pathway view.

Read only: no API key, no server, no inference, nothing is re-run or rescored.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pathway_graph as pg  # noqa: E402
import pathway_view as pv  # noqa: E402
import theme  # noqa: E402
import v6_data  # noqa: E402
import v6_view as vv  # noqa: E402


@st.cache_data(show_spinner=False)
def study2():
    return v6_data.load()


@st.cache_data(show_spinner=False)
def recorded():
    return v6_data.traces()


@st.cache_data(show_spinner=False)
def study1():
    import progression_data as pdata  # noqa: PLC0415 (also validates and rescores; only needed here)
    prog = pdata.load_progression()
    run = prog.runs[-1]
    return {"experiment": run.experiment, "truncation": run.truncation_policy, "drafter": run.drafter_policy,
            "adaptive": pdata.arm_metrics(run, "adaptive"), "always_large": pdata.arm_metrics(run, "always_large"),
            "runs": len(prog.runs)}



def load():
    """The verified v6 evidence and its recorded traces; on a verification failure the error is shown and the
    script stops (no figure is shown from unverified evidence)."""
    try:
        s = study2()
        traces = recorded()
    except v6_data.V6Error as e:
        st.error(f"The packaged v6 evidence could not be verified, so no figure is shown: {e}")
        st.stop()

    st.html(f'<p class="nr-prov recorded_live"><span>Recorded live execution</span>Run {theme.esc(s.run_id[:12])}… · '
            f"{len(s.manifest['files'])} packaged public files, each verified against its sha256 · figures computed from "
            "the per-question table" + (" and reconciled with the run's own metrics.json" if not s.reconciles else "") + "</p>")
    if s.reconciles:
        st.warning("Some computed figures differ from the run's metrics.json: " + "; ".join(s.reconciles))

    return s, traces


def study1_block() -> None:
    # ---- study 1 --------------------------------------------------------------------------------------------------
    st.html(vv.study_head("01", "Adaptive routing vs always-large",
                          "Does routing each question to the cheapest adequate model hold up against sending everything to "
                          "the large model with the same tools? From the last run of the policy progression.",
                          ["18 development questions", "live run", "adaptive vs always-large (matched tools)"]))
    try:
        s1 = study1()
    except Exception as e:  # noqa: BLE001  (any loader problem is shown, never hidden)
        st.info(f"Study 1 is unavailable here: {e}")
    else:
        st.html(vv.study1_rows(s1["adaptive"], s1["always_large"]))
        st.html(f'<p class="nr-prov">Experiment {theme.esc(s1["experiment"])} · truncation policy '
                f'{theme.esc(s1["truncation"])} · drafter policy {theme.esc(s1["drafter"])} · '
                '<a class="nr-link2" href="Performance?section=policy" target="_self">All three runs on Policy progression →</a></p>')



def study2_block(s) -> None:
    # ---- study 2 --------------------------------------------------------------------------------------------------
    st.html(vv.study_head("02", "Optimized vs Reliable profile",
                          "The same questions, the same models, run once with each profile. Reliable adds trusted references, "
                          "deterministic completion, a clarification gate and an independent cross-check on unsupported facts.",
                          [f"{s.n} knowledge questions", "one paired live run", "Optimized vs Reliable (both NeuroRoute)"]))
    st.html(vv.study2_rows(s))
    st.html(vv.significance(s, v6_data.paired_row(s, "automated: correct outcome"),
                            v6_data.paired_row(s, "developer-assisted review: correct outcome")))
    extra_withheld = [r["id"] for r in s.rows if r["domain"] in v6_data.ANSWERABLE
                      and r["optimized_outcome"] == "correct" and r["reliable_outcome"] == "withheld"]
    st.html(vv.limitations(s, extra_withheld))
    st.html('<h2 class="nr-h2">By question type</h2>')
    st.html(vv.domain_table(s))



def traces_block(traces) -> None:
    # ---- recorded traces ------------------------------------------------------------------------------------------
    st.html('<h2 class="nr-h2">Five recorded pathways</h2>'
            '<p class="nr-prov">Each is a saved record from the run above, replayed through the same pathway view as '
            "Live Ask. The packaged records are compact: per-step timings and the checks of earlier drafts are not "
            "included, and are marked as such.</p>")
    labels = {d["id"]: f"{i + 1}. {d['pathway']}" for i, d in enumerate(traces)}
    tid = st.pills("Recorded pathway", list(labels), default=traces[0]["id"], key="v6_trace", selection_mode="single",
                   format_func=lambda k: labels[k]) or traces[0]["id"]
    arm = st.segmented_control("Profile", list(v6_data.ARMS), default="reliable", key="v6_arm",
                               format_func=lambda a: v6_data.ARM_LABEL[a]) or "reliable"
    d = next(x for x in traces if x["id"] == tid)
    c = d[arm]
    grade = str(c.get("outcome_frozen_grading") or "not recorded").replace("_", " ")
    st.html(f'<div class="nr-scn"><p class="nr-scn-t">{theme.esc(d["pathway"])}</p>'
            f'<p class="nr-scn-q"><b>Question</b>&nbsp; {theme.esc(d["question"])}</p>'
            f'<p class="nr-scn-p">Grading reference: {theme.esc(d.get("reference"))} · {theme.esc(v6_data.ARM_LABEL[arm])} '
            f"profile · frozen automated grade: {theme.esc(grade)} · question {theme.esc(d['id'])}</p></div>")
    trace = pg.from_compact(c, d["question"])
    graph = pg.build(trace, provenance="recorded_live", title=d["pathway"])
    st.html(pv.outcome_html(trace, graph))
    st.html(pv.metrics_html(graph))
    st.html('<h2 class="nr-h2">Computational pathway</h2>')
    pv.pathway(graph, key=f"v6_path_{tid}_{arm}")
    st.html('<h2 class="nr-h2">Evidence and confidence</h2>')
    pv.evidence(graph, key=f"v6_ev_{tid}_{arm}")
