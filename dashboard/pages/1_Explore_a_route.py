"""Explore a route: run one demo question offline and see what NeuroRoute
planned, what actually happened, and why it stopped.

Inference runs only when "Run example" is clicked. The result is stored with
the question that produced it, so changing the selection never relabels it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import demo  # noqa: E402

UNAVAILABLE = "unavailable"
STEP_NAMES = {"retrieval": "Retrieve handbook passage", "tool": "Run tool", "model": "Model answer",
              "verify": "Verify draft"}
STOP_TEXT = {
    "accepted": "The confidence check accepted the latest draft, so it was released.",
    "no_stronger_model": "The latest draft was rejected and no stronger model was left, so the answer was withheld.",
    "budget_exhausted": "A needed model call was blocked by the request budget, so the answer was withheld.",
    "step_failed": "A step failed, so the answer was withheld.",
    "check_failed": "The confidence check itself failed, so the answer was withheld.",
    "verification_unavailable": "Verification was required but no distinct verifier model exists.",
    "answer_withheld": "The confidence check withheld the draft.",
}


def show(v, fmt="{}"):
    return UNAVAILABLE if v is None else fmt.format(v)


def target(step) -> str:
    """Tier for model/verify steps, tool name for tools, the corpus for retrieval."""
    return step.tier or step.tool or ("local corpus" if step.kind == "retrieval" else UNAVAILABLE)


st.set_page_config(page_title="Explore a route", layout="wide")
st.title("Explore a route")
st.warning("**Offline fixture** — model replies are scripted (no live model), so token counts and the "
           "estimated costs are fixture data. Estimation, routing, retrieval, the calculator, the confidence "
           "check, escalation and the budget run the real NeuroRoute code (the same steps as POST /ask).")

by_label = {e.label: e for e in demo.EXAMPLES}
example = by_label[st.selectbox("Demo question", list(by_label), key="example")]
st.markdown(f"**Question:** {example.question}")

if st.button("Run example", type="primary"):
    st.session_state["demo_result"] = {"question": example.question, "trace": demo.run_demo(example.question)}

result = st.session_state.get("demo_result")
if not result or result["question"] != example.question:
    st.info("Press **Run example** to route this question. Nothing runs until you do.")
    st.stop()

t = result["trace"]

# ---- outcome ----------------------------------------------------------------------------------------
st.header("Outcome")
if t.status == "complete":
    st.success(f"**Released answer:** {t.answer}")
else:
    st.error(f"**No answer released** (status `{t.status}`)" + (f": {t.draft!r} was held back" if t.draft else ""))
st.markdown(f"**Why it stopped:** `{show(t.stop_code)}` — {STOP_TEXT.get(t.stop_code, show(t.stop_reason))}")
if t.stop_reason:
    st.caption(f"Recorded stop reason: {t.stop_reason}")

# ---- the plan -----------------------------------------------------------------------------------------
st.header("1. What NeuroRoute planned")
est = t.estimate
if est is not None:
    st.markdown(f"**Estimate:** level `{show(est.level)}`, difficulty {show(est.difficulty)}, risk {show(est.risk)}")
    for reason in est.reasons or [UNAVAILABLE]:
        st.markdown(f"- {reason}")
else:
    st.markdown("**Estimate:** unavailable")
planned = [f"{STEP_NAMES[s.kind]} ({target(s)})" for s in t.plan.steps] if t.plan else []
st.markdown("**Planned steps:** " + (" → ".join(planned) if planned else UNAVAILABLE))

# ---- what happened ---------------------------------------------------------------------------------------
st.header("2. What actually happened")
final_model = next((s for s in reversed(t.steps) if s.step.kind == "model" and s.status == "ok"), None)
rows = []
for i, s in enumerate(t.steps, 1):
    if s.step.kind == "retrieval":
        detail = f"source {s.source}" if s.source else (s.error or "")
    elif s.step.kind == "tool":
        detail = s.output or s.error or ""
    elif s.step.kind == "model":
        if s.status != "ok":
            role = "call did not produce a draft"
        elif s.assessment is not None and s.assessment.decision != "accept":
            role = "rejected draft"
        elif s is final_model and t.status == "complete":
            role = "released answer"
        else:
            role = "draft"
        detail = f"{role}: {s.output}" if s.output else (s.error or role)
    else:
        detail = f"verdict {s.verdict}" if s.verdict else (s.error or "")
    rows.append({"#": i, "step": STEP_NAMES[s.step.kind], "tier or tool": target(s.step),
                 "attempt": "" if s.attempt is None else str(s.attempt), "status": s.status,
                 "latency (ms)": f"{s.latency_ms:.3f}", "detail": detail})
st.table(pd.DataFrame(rows).set_index("#"))

attempts = [s for s in t.steps if s.step.kind == "model" and s.assessment is not None]
if attempts:
    st.subheader("Confidence check on each draft")
    for s in attempts:
        a = s.assessment
        verdict = "accepted" if a.decision == "accept" else ("rejected, escalate" if a.decision == "escalate" else a.decision)
        st.markdown(f"**Attempt {s.attempt}: {s.step.tier} model `{show(s.model)}`** → **{verdict}** "
                    f"(heuristic score {a.score} vs threshold {a.threshold})")
        if s.trigger:
            st.markdown(f"- *Why this call happened:* {s.trigger}")
        st.markdown(f"- Draft: `{s.output}`")
        for reason in a.reasons:
            st.markdown(f"- Check: {reason}")

# ---- cost and budget ----------------------------------------------------------------------------------
st.header("3. Cost and budget")
b = t.budget
c = st.columns(4)
c[0].metric("Model calls (used / allowed)",
            f"{b.model_calls_used} / {b.limits.max_model_calls}" if b else UNAVAILABLE)
c[1].metric("Output tokens charged / allowed",
            f"{b.output_tokens_charged} / {b.limits.max_output_tokens}" if b else UNAVAILABLE)
c[2].metric("Escalations", t.escalations)
if t.total_cost_usd is None:  # some call's cost is unknown: the total is unknown, never $0
    c[3].metric("Estimated cost (fixture)", "incomplete")
    gaps = ([f"unpriced: {', '.join(t.unpriced_models)}"] if t.unpriced_models else []) + (
        [f"usage unavailable: {', '.join(t.usage_unavailable_models)}"] if t.usage_unavailable_models else [])
    c[3].caption(f"Known-cost subtotal ${t.priced_cost_usd:.8f}".rstrip("0").rstrip(".") + "; " + "; ".join(gaps))
else:
    c[3].metric("Estimated cost (fixture)", f"${t.total_cost_usd:.8f}".rstrip("0").rstrip(".")
                if t.total_cost_usd else "$0")
