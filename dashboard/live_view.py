"""Rendering for the Live Ask page (Streamlit). Reads the serialized trace exactly
as POST /ask returned it (JSON); never calls the API itself.

Latency: "Request time" is the client's end-to-end measurement (network, server
and all steps). trace.total_latency_ms is only the sum of recorded step times.
Cost: an estimate from the backend's configured rates. A null total means some
call's cost is unknown; the page then shows "Estimate incomplete", the
known-cost subtotal and why (missing rates or missing usage), never $0.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

UNAVAILABLE = "unavailable"
STEP_NAMES = {"retrieval": "Retrieve passage", "tool": "Run tool", "model": "Model answer", "verify": "Verify draft"}
STOP_TEXT = {
    "accepted": "The confidence check accepted the latest draft, so it was released.",
    "no_stronger_model": "The latest draft was rejected and no stronger model was left, so the answer was withheld.",
    "budget_exhausted": "A needed model call was blocked by the request budget, so the answer was withheld.",
    "step_failed": "A step failed, so the answer was withheld.",
    "check_failed": "The confidence check itself failed, so the answer was withheld.",
    "verification_unavailable": "Verification was required but no distinct verifier model exists.",
    "answer_withheld": "The confidence check withheld the draft.",
}


def fmt_usd(v) -> str:
    """Numeric estimate; 0 shows as $0 (a known zero)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return UNAVAILABLE
    return f"${v:.8f}".rstrip("0").rstrip(".") if v else "$0"


def fmt_ms(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return UNAVAILABLE
    return f"{v:.1f} ms" if v < 10 else f"{v:,.0f} ms"


def target(step: dict) -> str:
    """Tier for model/verify steps, tool name for tools, the corpus for retrieval."""
    s = step.get("step") or {}
    if s.get("kind") == "retrieval":
        return f"{s['args']['collection']} references" if (s.get("args") or {}).get("collection") else "local corpus"
    return s.get("tier") or s.get("tool") or UNAVAILABLE


def cost_view(t: dict) -> tuple[str, str | None]:
    """(headline, caption) for the trace's cost estimate."""
    total = t.get("total_cost_usd")
    if total is not None:
        return fmt_usd(total), "Estimate from the backend's configured per-token rates, not a bill."
    gaps = []
    if t.get("unpriced_models"):
        gaps.append(f"missing rates: {', '.join(t['unpriced_models'])} (no configured price)")
    if t.get("usage_unavailable_models"):
        gaps.append(f"missing usage: {', '.join(t['usage_unavailable_models'])} (the provider did not supply all "
                    "token counts needed to estimate the cost)")
    return "Estimate incomplete", (f"Known-cost subtotal {fmt_usd(t.get('priced_cost_usd'))}; "
                                   + ("; ".join(gaps) or "some call's cost is unknown") + ".")


def step_rows(t: dict) -> list[dict]:
    steps = t.get("steps") or []
    released = t.get("status") == "complete"
    final = next((s for s in reversed(steps) if (s.get("step") or {}).get("kind") == "model"
                  and s.get("status") == "ok"), None)
    rows = []
    for i, s in enumerate(steps, 1):
        kind = (s.get("step") or {}).get("kind")
        out, err = s.get("output") or "", s.get("error")
        if kind == "retrieval":
            urls = s.get("source_urls") or []
            detail = (f"source {s['source']}" + (f" ({'; '.join(urls)})" if urls else "")
                      if s.get("source") else (err or out))
        elif kind == "tool":
            detail = out or err or ""
        elif kind == "model":
            a = s.get("assessment") or {}
            if s.get("status") != "ok":
                role = "call did not produce a draft"
            elif a.get("decision") and a["decision"] != "accept":
                role = "rejected draft (not released)"
            elif s is final and released:
                role = "released answer"
            else:
                role = "draft (not released)"
            detail = f"{role}: {out}" if out else (f"{role}: {err}" if err else role)
        else:
            detail = f"verdict {s['verdict']}" if s.get("verdict") else (err or "")
        name = STEP_NAMES.get(kind, kind or UNAVAILABLE)
        if (s.get("step") or {}).get("args", {}).get("collection"):
            name = "Look up reference"
        elif kind == "verify" and (s.get("step") or {}).get("args", {}).get("against") == "reference":
            name = "Verify against reference"
        rows.append({"#": i, "step": name, "tier or tool": target(s),
                     "model": s.get("model") or "", "attempt": "" if s.get("attempt") is None else str(s["attempt"]),
                     "status": s.get("status") or UNAVAILABLE, "step time": fmt_ms(s.get("latency_ms")),
                     "detail": detail})
    return rows


def length_view(sent: str | None, t: dict | None) -> str:
    """The submitted answer length and, from the returned plan, what the backend actually applied."""
    head = f"**Answer length:** {sent.capitalize() if sent else UNAVAILABLE}"
    if t is None:
        return head + " (requested; no plan came back)"
    plan = t.get("plan") or {}
    b = plan.get("budget") or {}
    applied = plan.get("answer_length")
    parts = []
    if applied and applied != sent:
        parts.append(f"the backend applied `{applied}`")
    if "max_tokens_per_call" in b:
        parts.append(f"answer cap {b['max_tokens_per_call']:,} tokens per attempt")
    if "max_output_tokens" in b:
        calls = f" across up to {b['max_model_calls']} calls" if "max_model_calls" in b else ""
        parts.append(f"request budget {b['max_output_tokens']:,} output tokens{calls}")
    if b.get("max_tokens_per_verify_call") is not None:
        parts.append(f"verifier cap {b['max_tokens_per_verify_call']:,}")
    return head + (" · " + " · ".join(parts) if parts else " · budget unavailable")


def render(question: str, outcome, answer_length: str | None = None) -> None:
    st.markdown(f"**Question:** {question}")
    st.markdown(length_view(answer_length, outcome.trace))
    if outcome.trace is None:
        st.error(outcome.message)
        st.caption("No answer is shown for this submission because the request did not return a usable trace.")
        return
    t = outcome.trace

    # ---- outcome first --------------------------------------------------------------------------
    status, stop_code = t.get("status"), t.get("stop_code")
    if status == "complete":
        st.success(f"**Answer:** {t.get('answer')}")
    else:
        st.error(f"**No answer released.** Terminal status `{status or UNAVAILABLE}`"
                 + (f", stop code `{stop_code}`" if stop_code else "") + ".")
        reason = t.get("stop_reason") or STOP_TEXT.get(stop_code)
        st.markdown(f"**Why:** {reason or UNAVAILABLE}")
        if t.get("draft"):
            st.markdown("**Withheld draft (not released):**")
            st.code(t["draft"], language=None)

    b = t.get("budget") or {}
    limits = b.get("limits") or {}
    headline, cost_note = cost_view(t)
    c = st.columns(4)
    c[0].metric("Request time (client, end to end)", fmt_ms(outcome.elapsed_ms))
    c[1].metric("Model calls (used / allowed)",
                f"{b['model_calls_used']} / {limits['max_model_calls']}"
                if "model_calls_used" in b and "max_model_calls" in limits else UNAVAILABLE)
    c[2].metric("Escalations", str(t.get("escalations", UNAVAILABLE)))
    c[3].metric("Estimated cost", headline)
    if cost_note:
        c[3].caption(cost_note)

    # ---- confidence ----------------------------------------------------------------------------------
    a = t.get("assessment")
    st.subheader("Confidence check")
    if a:
        st.markdown(f"**Decision:** `{a.get('decision')}` (heuristic score {a.get('score')} vs threshold "
                    f"{a.get('threshold')}; an evidence score, not a probability)")
        for r in a.get("reasons") or []:
            st.markdown(f"- {r}")
    else:
        st.markdown("No confidence decision was recorded (no draft reached the check).")

    # ---- what actually ran --------------------------------------------------------------------------
    st.subheader("Steps that actually ran")
    rows = step_rows(t)
    if rows:
        st.table(pd.DataFrame(rows).set_index("#"))
    else:
        st.markdown("No steps were recorded.")
    st.caption(f"Sum of step times (trace.total_latency_ms): {fmt_ms(t.get('total_latency_ms'))}. "
               "This excludes network and server overhead, so it is not the request time above.")
    if b:
        st.caption(f"Output tokens charged / allowed: {b.get('output_tokens_charged', UNAVAILABLE)} / "
                   f"{limits.get('max_output_tokens', UNAVAILABLE)} (budget accounting, separate from cost)")
