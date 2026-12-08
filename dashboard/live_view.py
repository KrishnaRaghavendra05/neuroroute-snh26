"""Rendering for the Live Ask page (Streamlit). Reads the serialized trace exactly
as POST /ask returned it (JSON); never calls the API itself.

Latency: "Request time" is the client's end-to-end measurement (network, server
and all steps). trace.total_latency_ms is only the sum of recorded step times.
Cost: an estimate from the backend's configured rates. A null total means some
call's cost is unknown; the page then shows "Estimate incomplete", the
known-cost subtotal and why (missing rates or missing usage), never $0.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

import media_view
import pathway_graph as pg
import pathway_view as pv
from theme import esc

UNAVAILABLE = "unavailable"
_MD_SPECIAL = str.maketrans({c: "\\" + c for c in "\\`*_[]<>!#|~$"})


def md(v) -> str:
    """Free text (a question, a model answer, a recorded reason) made inert for st.markdown: links, images, HTML,
    emphasis and LaTeX are escaped, so the text shows literally and a model answer can never make the browser
    fetch anything."""
    return ("" if v is None else str(v)).translate(_MD_SPECIAL)
STEP_NAMES = {"retrieval": "Retrieve passage", "tool": "Run tool", "model": "Model answer", "verify": "Verify draft"}
STOP_TEXT = {
    "accepted": "The confidence check accepted the latest draft, so it was released.",
    "no_stronger_model": "The latest draft was rejected and no stronger model was left, so the answer was withheld.",
    "budget_exhausted": "A needed model call was blocked by the request budget, so the answer was withheld.",
    "step_failed": "A step failed, so the answer was withheld.",
    "check_failed": "The confidence check itself failed, so the answer was withheld.",
    "verification_unavailable": "Verification was required but no distinct verifier model exists.",
    "answer_withheld": "The confidence check withheld the draft.",
    "needs_clarification": "The question cannot be answered as written, so a clarification was requested instead.",
}


# What backs the answer (ConfidenceAssessment.evidence), in plain words.
EVIDENCE_TEXT = {
    "tool_evidence": "Supported by tool evidence: a deterministic calculator, pixel or audio result matches the answer",
    "retrieved_evidence": "Supported by retrieved evidence: the answer cites the source it was given, or a reference "
                          "check supports it",
    "model_cross_check": "Cross-checked by another model: a second model agreed (agreement, not proof)",
    "partial_evidence": "Partly supported: a trusted record or tool backs some parts of the question; the other parts "
                        "are open-ended or were cross-checked by another model (agreement, not proof)",
    "unverified_model_knowledge": "Unverified model knowledge: nothing checked this answer",
    "insufficient_information": "Insufficient information: the draft was not accepted",
}
# Stop codes where a draft existed but was held back (shown as a warning, not as a failure).
WITHHELD_CODES = {"answer_withheld", "no_stronger_model", "verification_unavailable", "check_failed"}


_CODE_SPAN = re.compile(r"(`[^`\n]+`)")


def md_keep_code(v) -> str:
    """md(), except that complete `code spans` stay as code (code spans render literally, so they are inert)."""
    return "".join(p if _CODE_SPAN.fullmatch(p) else md(p) for p in _CODE_SPAN.split("" if v is None else str(v)))


def inert_table(rows: list[dict], index: str):
    """st.table renders Markdown in its cells, so every text cell (model output included) is escaped first: a
    draft can never render a link or image, or make the browser fetch anything."""
    df = pd.DataFrame([{k: md_keep_code(v) if isinstance(v, str) else v for k, v in r.items()} for r in rows])
    return df.set_index(index)


def evidence_view(t: dict) -> str:
    a = t.get("assessment") or {}
    if a.get("evidence"):
        return EVIDENCE_TEXT.get(a["evidence"], a["evidence"])
    if t.get("status") != "complete":
        return "No answer was released, so no evidence label applies"
    if not pg.execution_recorded(t) and not a:  # nothing at all recorded about how the answer was produced
        return f"{UNAVAILABLE}: the response recorded no execution steps"
    return f"{NOT_RECORDED} (older trace)"


def call_counts(t: dict) -> dict[str, int]:
    """Calls that actually ran, by kind. A same-model retry is never counted as a tier escalation, and a
    verifier call is never counted as an answer attempt."""
    labels = [r["call"] for r in executed_calls(t)]
    return {"model calls": len(labels),
            "same-model retries": sum(lb.startswith("same-model") for lb in labels),
            "tier escalations": sum(lb.startswith("escalation") for lb in labels),
            "verification calls": sum(lb in ("verification", "independent check") for lb in labels)}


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
    if not pg.execution_recorded(t) and t.get("priced_cost_usd") is None:
        return UNAVAILABLE, "Cost unavailable: the response recorded no execution steps."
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


def _limits(t: dict) -> dict:
    """The enforced allocation: the request ledger's limits, else the plan's budget (same values on /ask)."""
    return ((t.get("budget") or {}).get("limits") or (t.get("plan") or {}).get("budget") or {})


def length_view(sent: str | None, t: dict | None) -> str:
    """The submitted answer length and, from the returned trace, what the backend actually applied."""
    head = f"**Answer length:** {sent.capitalize() if sent else UNAVAILABLE}"
    if t is None:
        return head + " (requested; no plan came back)"
    plan = t.get("plan") or {}
    b = _limits(t)
    applied = plan.get("answer_length")
    parts = []
    if applied and applied != sent:
        parts.append(f"the backend applied `{applied}`")
    first = b.get("max_tokens_first_call")
    if first is not None and "max_tokens_per_call" in b:  # adaptive first-call allocation applied
        parts.append(f"first answer call {first:,} tokens")
        parts.append(f"later answer calls {b['max_tokens_per_call']:,} tokens each")
    elif "max_tokens_per_call" in b:
        parts.append(f"answer cap {b['max_tokens_per_call']:,} tokens per attempt")
    if "max_output_tokens" in b:
        calls = f" across up to {b['max_model_calls']} calls" if "max_model_calls" in b else ""
        parts.append(f"request budget {b['max_output_tokens']:,} output tokens{calls}")
    if b.get("max_tokens_per_verify_call") is not None:
        parts.append(f"verifier cap {b['max_tokens_per_verify_call']:,}")
    return head + (" · " + " · ".join(parts) if parts else " · budget unavailable")


# ---- token budget: allocation vs what actually ran ------------------------------------------------------

TIER_RANK = {"small": 0, "medium": 1, "large": 2}
NOT_RECORDED = "not recorded"
WORKLOAD_TEXT = {"direct": "direct", "multi_step": "multi-step", "complex": "complex", "not_applied": "not applied"}


def _n(v) -> str:
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else NOT_RECORDED


def _executed(s: dict) -> bool:
    """A model or verifier call that reached the provider. A step blocked by the budget, skipped, or pending
    never ran, so its cap is never shown as sent."""
    if (s.get("step") or {}).get("kind") not in ("model", "verify"):
        return False
    if s.get("status") == "ok":
        return True
    return s.get("status") == "failed" and bool(s.get("model") or s.get("max_tokens") is not None)


def call_label(s: dict, prev: dict | None) -> str:
    """first answer call | same-model retry (larger cap) | same-model regeneration | escalation A → B |
    verification. A same-model retry is never called an escalation."""
    st_ = s.get("step") or {}
    if st_.get("kind") == "verify":
        return "independent check" if (st_.get("args") or {}).get("against") == INDEPENDENT else "verification"
    if not s.get("attempt"):
        return "first answer call"
    tier, before = st_.get("tier"), ((prev or {}).get("step") or {}).get("tier")
    if "truncation_retry=same_model_larger_cap" in (s.get("trigger") or ""):
        return "same-model retry (larger cap)"
    if tier and before and tier == before:
        return "same-model regeneration"
    if tier and before and TIER_RANK.get(tier, -1) > TIER_RANK.get(before, -1):
        return f"escalation {before} → {tier}"
    return "regeneration"


def executed_calls(t: dict) -> list[dict]:
    """One row per model/verifier call that actually ran, with the cap sent and the tokens reported."""
    rows, prev_model = [], None
    for s in t.get("steps") or []:
        if not _executed(s):
            continue
        label = call_label(s, prev_model)
        if (s.get("step") or {}).get("kind") == "model":
            prev_model = s
        finish = s.get("finish_reason")
        rows.append({"#": len(rows) + 1, "call": label, "tier": (s.get("step") or {}).get("tier") or UNAVAILABLE,
                     "model": s.get("model") or UNAVAILABLE, "cap sent": _n(s.get("max_tokens")),
                     # a count listed in usage_missing is a stored placeholder 0, not a reported value
                     "tokens reported": ("not reported" if "output_tokens" in (s.get("usage_missing") or [])
                                         else _n(s.get("output_tokens")) if "output_tokens" in s else NOT_RECORDED),
                     "finish": ("length (cut off)" if finish == "length" else finish) if finish else NOT_RECORDED,
                     "status": s.get("status")})
    return rows


def not_executed(t: dict) -> list[str]:
    """Planned or follow-up model/verifier calls that did not run, and why."""
    out = []
    for s in t.get("steps") or []:
        kind = (s.get("step") or {}).get("kind")
        if kind in ("model", "verify") and not _executed(s):
            what = "verifier call" if kind == "verify" else f"model call (attempt {s.get('attempt', '?')})"
            why = {"budget_exhausted": "blocked by the request budget", "skipped": "skipped",
                   "pending": "pending"}.get(s.get("status"), s.get("status") or UNAVAILABLE)
            out.append(f"{what} not executed: {why}" + (f" ({s['error']})" if s.get("error") else ""))
    return out


def budget_rows(sent: str | None, t: dict) -> list[dict]:
    """The request's token budget, every value read from the returned trace."""
    plan, ledger = t.get("plan") or {}, t.get("budget") or {}
    b, fc = _limits(t), plan.get("first_call") or {}
    applied = plan.get("answer_length")
    cap, total, calls = b.get("max_tokens_per_call"), b.get("max_output_tokens"), b.get("max_model_calls")
    rows = [("Requested answer length", sent.capitalize() if sent else UNAVAILABLE),
            ("Applied answer length", applied.capitalize() if applied else f"{NOT_RECORDED} (older trace)")]

    scope = plan.get("answer_scope") or {}
    if scope:
        rows.append(("Answer scope", f"{str(scope.get('scope') or '?').replace('_', ' ')}: "
                                     f"{_n(scope.get('cap'))} tokens per answer call ({scope.get('explanation') or ''})"))
    first = b.get("max_tokens_first_call")
    if first is not None:
        why = WORKLOAD_TEXT.get(fc.get("workload"), fc.get("workload") or "adaptive")
        triggers = "; ".join(fc.get("triggers") or [])
        rows.append(("First-call allocation", f"{first:,} tokens ({why}" + (f": {triggers}" if triggers else "") + ")"))
    elif fc:
        rows.append(("First-call allocation", f"{_n(cap)} tokens (route cap; {fc.get('explanation') or 'policy not applied'})"))
    elif cap is not None:
        rows.append(("First-call allocation", f"{cap:,} tokens (the route cap; no adaptive first-call allocation)"))
    else:
        rows.append(("First-call allocation", NOT_RECORDED))
    rows.append(("Regeneration cap", f"{cap:,} tokens per later answer call" if cap is not None else NOT_RECORDED))

    retry = b.get("max_tokens_per_truncation_retry")
    if retry is not None:
        rows.append(("Same-model truncation retry", f"{retry:,} tokens (one retry on the same model if the first "
                                                    "answer is cut off)"))
    elif plan.get("truncation_retry") == "same_model_larger_cap":
        expl = fc.get("explanation") or ""
        dropped = next((p.strip() for p in expl.split(";") if "truncation retry" in p), "")
        rows.append(("Same-model truncation retry", "not budgeted for this request: "
                     + (dropped or "the route has no larger cap to retry with")))
    elif plan.get("truncation_retry") == "escalate" or (plan and "truncation_retry" not in plan and plan.get("budget")):
        rows.append(("Same-model truncation retry", "not enabled (policy: escalate to a stronger model)"))
    else:
        rows.append(("Same-model truncation retry", NOT_RECORDED))

    if plan.get("knowledge_check") and b.get("max_tokens_per_verify_call") is not None:
        why = plan.get("verify_cap_reason")
        rows.append(("Verification cap", f"{b['max_tokens_per_verify_call']:,} tokens per independent check"
                     + (f" ({why})" if why else "")))
    elif any(s.get("kind") == "verify" for s in plan.get("steps") or []):
        v = b.get("max_tokens_per_verify_call")
        rows.append(("Verification cap", f"{v:,} tokens per verifier call" if v is not None
                     else f"{_n(cap)} tokens per verifier call (same as the answer cap)"))
    else:
        rows.append(("Verification cap", "no verification planned"))

    rows.append(("Total request budget", f"{_n(total)} output tokens across up to {_n(calls)} model calls"
                 if total is not None else NOT_RECORDED))
    charged = ledger.get("output_tokens_charged")
    u = pg.budget(t)  # the same provider-reported total the metric strip and pathway inspector show
    reported = {"complete": f"{_n(u['output_reported'])} reported by the provider",
                "none": "0 (no model call reached the provider)",
                "partial": f"{_n(u['output_reported'])} known; incomplete: {u['output_calls_missing']} of "
                           f"{u['output_calls']} calls did not report output tokens",
                "unavailable": f"{UNAVAILABLE}: the provider reported no output count for "
                               f"{'any of the ' + str(u['output_calls']) + ' calls' if u['output_calls'] != 1 else 'the call'}",
                }.get(u["output_status"], NOT_RECORDED)
    rows.append(("Output tokens reported", reported
                 + (f" ({charged:,} charged against the budget)" if isinstance(charged, int) else "")))
    left = ledger.get("output_tokens_remaining")
    if left is None and isinstance(total, int) and isinstance(charged, int):
        left = max(0, total - charged)
    calls_left = ledger.get("model_calls_remaining")
    used = ledger.get("model_calls_used")
    if calls_left is None and isinstance(calls, int) and isinstance(used, int):
        calls_left = max(0, calls - used)
    rows.append(("Remaining", f"{_n(left)} output tokens · {_n(calls_left)} model call"
                 + ("" if calls_left == 1 else "s") if ledger else NOT_RECORDED))
    return [{"budget item": k, "value": v} for k, v in rows]


# ---- why this route: the decisions the trace recorded, in plain words ------------------------------------
# Built only from trace metadata (estimate, plan, step records, assessments, stop code). Model text other
# than the released answer or withheld draft (already shown above) is never repeated here.

OPTIMIZED = {"truncation_retry": "same_model_larger_cap", "medium_drafter": "price_dominant",
             "token_policy": "adaptive_first_call"}
STANDARD = {"truncation_retry": "escalate", "medium_drafter": "medium", "token_policy": "route_cap"}
SCOPED = {**OPTIMIZED, "token_policy": "answer_scope"}   # scripts/launch.py --profile scoped
LEVEL_TIER = {"easy": "small", "medium": "medium", "hard": "large"}
END_NODE = {"accepted": "Accepted", "answer_withheld": "Withheld", "no_stronger_model": "Withheld",
            "budget_exhausted": "Stopped: budget", "step_failed": "Stopped: step failed",
            "check_failed": "Withheld", "verification_unavailable": "Held: no verifier",
            "needs_clarification": "Clarification requested"}


INDEPENDENT = "independent_answer"  # PlanStep.args["against"] of the knowledge check (neuroroute.reliability)
TOOL_NAMES = {"trusted_reference": "Trusted reference"}
SOURCE_NAMES = {"calculator": "the calculator", "trusted_reference": "a trusted local reference",
                "vision_red_blue": "the vision tool's pixel count", "audio_half_levels": "the audio tool's RMS measurement"}


def _reason_key(s: dict) -> str | None:
    st_ = s.get("step") or {}
    if st_.get("kind") == "retrieval":
        return "biography" if (st_.get("args") or {}).get("collection") else "retrieval"
    tool = st_.get("tool") or ""
    return next((k for k in ("calculator", "vision", "audio") if tool.startswith(k)), tool or None)


def policy_view(plan: dict) -> str:
    """The five policies the trace's plan actually ran with, and the launcher profile they match. A plan records
    fact_policy and completion_policy only when they are on, so their absence means `off` / `model`."""
    active = {k: plan.get(k) or STANDARD[k] for k in STANDARD}
    if not any(k in plan for k in STANDARD):
        return "not recorded (older trace)"
    fact = plan.get("fact_policy") or "off"
    completion = plan.get("completion_policy") or "model"
    if active == STANDARD and fact == "off" and completion == "model":
        name = "standard profile (production defaults)"
    elif active == OPTIMIZED and fact == "off" and completion == "model":
        name = "optimized profile (EXPERIMENTAL)"
    elif active == OPTIMIZED and fact == "knowledge_checks" and completion == "deterministic":
        name = ("reliable profile (EXPERIMENTAL; knowledge-aware checks and deterministic completion; a cross-check "
                "is secondary evidence, not proof)")
    elif active == SCOPED and fact == "knowledge_checks" and completion == "deterministic":
        name = ("scoped profile (EXPERIMENTAL; reliable + Auto answer caps sized by the question's answer scope)")
    elif active == SCOPED and fact == "knowledge_checks_scoped" and completion == "deterministic":
        name = ("scoped_checked profile (EXPERIMENTAL offline candidate; scoped + list-aware independent checks and a "
                "larger retry for cut-off drafts)")
    elif active == OPTIMIZED and fact == "bounded_checks" and completion == "model":
        name = "earlier reliable profile (EXPERIMENTAL bounded checks; a cross-check is secondary evidence, not proof)"
    else:
        name = "custom combination (EXPERIMENTAL)"
    return f"{name}: truncation retry `{active['truncation_retry']}`, medium drafter `{active['medium_drafter']}`, " \
           f"token policy `{active['token_policy']}`, fact policy `{fact}`, completion `{completion}`"


def route_pathway(t: dict) -> list[str]:
    """The executed steps as a short path: Input → … → outcome. Steps that never ran are left out."""
    nodes, prev = ["Input"], None
    for s in t.get("steps") or []:
        st_, status = s.get("step") or {}, s.get("status")
        kind = st_.get("kind")
        if kind in ("retrieval", "tool"):
            if status in ("ok", "not_applicable", "failed"):
                name = ("Reference lookup" if (st_.get("args") or {}).get("collection") else "Retrieval") \
                    if kind == "retrieval" else TOOL_NAMES.get(st_.get("tool") or "",
                                                               (st_.get("tool") or "tool").split("_")[0].capitalize())
                if status == "not_applicable" and (s.get("output") or "").startswith("needs clarification"):
                    nodes.append(name + " (needs clarification)")
                else:
                    nodes.append(name + {"not_applicable": " (not applicable)", "failed": " (failed)"}.get(status, ""))
            continue
        if not _executed(s):
            continue
        if kind == "verify":
            nodes.append("Independent check" if (st_.get("args") or {}).get("against") == INDEPENDENT else "Verifier")
            continue
        label = call_label(s, prev)
        tier = (st_.get("tier") or "").capitalize()
        nodes.append({"first answer call": f"{tier} model", "same-model retry (larger cap)": "Larger-cap retry",
                      "same-model regeneration": "Same-model regeneration"}.get(
            label, f"Escalation → {tier} model" if label.startswith("escalation") else f"{tier} model"))
        prev = s
        decision = (s.get("assessment") or {}).get("decision")
        if decision:
            nodes.append({"accept": "Confidence check", "escalate": "Check rejected",
                          "withhold": "Check withheld"}.get(decision, "Confidence check"))
    if t.get("completion"):
        nodes.append("Deterministic answer (no model call)")
    nodes.append(END_NODE.get(t.get("stop_code"), "Released" if t.get("status") == "complete" else "Not released"))
    return nodes


def why_rows(t: dict) -> list[dict]:
    est, plan, steps = t.get("estimate") or {}, t.get("plan") or {}, t.get("steps") or []
    reasons = est.get("reasons") or []
    by_key = {}
    for r in reasons:
        k, _, rest = r.partition(": ")
        by_key.setdefault(k, []).append(rest or r)
    rows = []
    level = est.get("level")
    if est:
        rows.append(("Estimated complexity", f"{level or NOT_RECORDED} (difficulty {est.get('difficulty', '?')}, risk "
                     f"{est.get('risk', '?')})" + (f": {'; '.join(by_key.get('difficulty', []))}" if by_key.get("difficulty") else "")))
    else:
        rows.append(("Estimated complexity", f"{NOT_RECORDED} (older trace)"))
    rows.append(("Active inference policy", policy_view(plan)))

    first = next((s for s in steps if (s.get("step") or {}).get("kind") == "model" and _executed(s)), None)
    planned = next((p for p in plan.get("steps") or [] if p.get("kind") == "model"), {})
    args = planned.get("args") or {}
    if first:
        rows.append(("Selected model and tier", f"{(first.get('step') or {}).get('tier')} · {first.get('model') or UNAVAILABLE}"))
    elif planned:
        rows.append(("Selected model and tier", f"{planned.get('tier')} (planned; no model call ran)"))
    nominal = args.get("nominal_tier") or (LEVEL_TIER.get(level) if level else None)
    why_tier = []
    if (est.get("risk") or 0) >= 0.5:
        why_tier.append("high-risk request: the large tier answers and a different model verifies")
        why_tier += by_key.get("risk", [])
    elif level:
        why_tier.append(f"{level} route → {LEVEL_TIER.get(level, '?')} tier")
    rows.append(("Why this model", "; ".join(why_tier) or NOT_RECORDED))
    if args.get("drafter_reason"):
        rows.append(("Price-based drafting", f"applied: {nominal} route {args['drafter_reason']}"))
    elif plan.get("medium_drafter") == "price_dominant":
        rows.append(("Price-based drafting", "enabled, not applied (only eligible Auto medium routes are re-drafted)"))
    else:
        rows.append(("Price-based drafting", "not enabled" if "medium_drafter" in plan else NOT_RECORDED))

    tools = [s for s in steps if (s.get("step") or {}).get("kind") in ("retrieval", "tool")]
    if tools:
        for s in tools:
            name = route_pathway({"steps": [s]})[1] if s.get("status") in ("ok", "not_applicable", "failed") else \
                f"{(s.get('step') or {}).get('tool') or 'retrieval'} (not run)"
            why = "; ".join(by_key.get(_reason_key(s) or "", [])) or (
                "knowledge-aware plan: a trusted local collection may answer this question"
                if (s.get("step") or {}).get("tool") == "trusted_reference" else
                "planned by the router for this question type")
            result = s.get("source") or (s.get("output") or s.get("error") or "")[:160]
            rows.append((f"Tool: {name}", f"why: {why}" + (f" · result: {result}" if result else "")))
    else:
        rows.append(("Tools", "none: the question needed no lookup or calculation"))

    rows += knowledge_rows(t)

    fc = plan.get("first_call") or {}
    cap0 = first.get("max_tokens") if first else None
    if plan.get("answer_scope"):
        alloc = f"answer scope: {plan['answer_scope'].get('explanation') or plan['answer_scope'].get('scope')}"
    elif fc:
        alloc = fc.get("explanation") or f"{fc.get('workload')} workload"
    elif cap0 is not None:
        alloc = f"the {level or 'route'} route's per-call cap for answer length `{plan.get('answer_length') or '?'}`"
    else:
        alloc = NOT_RECORDED
    rows.append(("Initial token allocation", (f"{cap0:,} tokens: " if isinstance(cap0, int) else "") + alloc))

    a = t.get("assessment") or {}
    if a:
        ev = "; ".join(a.get("reasons") or []) or "no reasons recorded"
        verdict = f"; verifier ({a.get('verifier_model')}) said {a['verifier_verdict']}" if a.get("verifier_verdict") else ""
        rows.append(("Confidence evidence and decision",
                     f"`{a.get('decision')}` (score {a.get('score')} vs threshold {a.get('threshold')}): {ev}{verdict}"))
    else:
        rows.append(("Confidence evidence and decision", "no draft reached the confidence check"))
    rows.append(("Answer evidence", evidence_view(t)))

    follow, prev = [], None
    for s in steps:
        if (s.get("step") or {}).get("kind") != "model":
            continue
        if _executed(s):
            if s.get("attempt"):
                kind = call_label(s, prev)
                tag = "same-model retry, not an escalation" if kind.startswith("same-model") else "tier escalation"
                follow.append(f"{kind} ({tag}): {s.get('trigger') or 'reason not recorded'}")
            prev = s
        elif s.get("status") == "budget_exhausted":
            follow.append(f"follow-up blocked by the budget: {s.get('error') or s.get('trigger') or ''}".rstrip(": "))
    rows.append(("Retry or escalation", " | ".join(follow) or "none: the first draft decided the outcome"))
    stop = t.get("stop_code")
    rows.append(("Final stopping reason", f"`{stop or UNAVAILABLE}`: " + (t.get("stop_reason") or STOP_TEXT.get(stop) or "")))
    return [{"aspect": k, "detail": v} for k, v in rows]


ROUTE_TEXT = {"none": "none needed", "tool": "a deterministic tool (calculator)",
              "supplied_context": "the material in the question itself", "trusted_reference": "a trusted local reference",
              "cross_check": "an independent cross-check by another model (secondary evidence)",
              "clarification": "a clarification from you", "unavailable": "a current or external source, which "
                                                                          "NeuroRoute does not have"}


def _independent(t: dict) -> dict | None:
    return next((s for s in reversed(t.get("steps") or []) if (s.get("step") or {}).get("kind") == "verify"
                 and ((s.get("step") or {}).get("args") or {}).get("against") == INDEPENDENT), None)


PART_STATUS_TEXT = {"supported": "answered and backed by", "contradicted": "CONTRADICTS", "unsupported":
                    "not answered with the answer of", "addressed": "answered", "missing": "NOT ANSWERED"}


def coverage_row(t: dict) -> tuple[str, str] | None:
    """Evidence coverage of the assessed draft (reliable profile): each requested part and what backs it, and any
    claim nothing backs. A trusted record that answers one part never validates the rest."""
    cov = (t.get("assessment") or {}).get("coverage")
    if not cov:
        return None
    lines = []
    for i, p in enumerate(cov.get("parts") or [], 1):
        st_ = p.get("status")
        line = f"part {i} '{p.get('part')}': {PART_STATUS_TEXT.get(st_, st_)}"
        if p.get("evidence") and st_ in ("supported", "contradicted", "unsupported"):
            line += f" {p['evidence']}"
        elif st_ == "addressed":
            line += (f"; independent check: {p['check']}" if p.get("check") else
                     " (open-ended: no factual claim needs evidence)" if not p.get("needs_evidence") else "")
        lines.append(line)
    if cov.get("unrequested"):
        lines.append("claims nothing backs and no part asked for: " + "; ".join(f"'{u}'" for u in cov["unrequested"][:3]))
    head = ("every part answered and backed" if cov.get("complete") else
            "incomplete: not every part is answered and backed" if cov.get("compound") else "unbacked extra claims")
    return ("Evidence coverage", f"{head}. " + " | ".join(lines))


def knowledge_rows(t: dict) -> list[tuple[str, str]]:
    """Knowledge dependency, evidence required and obtained, deterministic vs model, verification method and
    remaining uncertainty, all from trace metadata (never from model text)."""
    est, plan, steps = t.get("estimate") or {}, t.get("plan") or {}, t.get("steps") or []
    k, done, a = est.get("knowledge") or {}, t.get("completion") or {}, t.get("assessment") or {}
    acts = plan.get("fact_policy") in ("knowledge_checks", "knowledge_checks_scoped")
    rows = []
    if k:
        kind = k.get("kind", "?").replace("_", " ")
        also = f" (also: {', '.join(x.replace('_', ' ') for x in k.get('secondary') or [])})" if k.get("secondary") else ""
        sig = f"; signals: {', '.join(k.get('signals') or [])}" if k.get("signals") else ""
        rows.append(("Knowledge dependency", f"{kind}{also}: {k.get('reason') or NOT_RECORDED}{sig}"))
        need = (f"yes, via {ROUTE_TEXT.get(k.get('evidence_route'), k.get('evidence_route'))}" if k.get("evidence_required")
                else f"no: {ROUTE_TEXT.get(k.get('evidence_route'), 'none needed')}")
        rows.append(("Evidence required", need + ("" if acts else " (descriptive only: this profile does not act on it)")))
    else:
        rows.append(("Knowledge dependency", f"{NOT_RECORDED} (older trace)"))
    ref = next((s for s in steps if (s.get("step") or {}).get("tool") == "trusted_reference" and s.get("status") == "ok"
                and s.get("evidence")), None)
    calc = next((s for s in steps if (s.get("step") or {}).get("tool") == "calculator" and s.get("status") == "ok"), None)
    ind = _independent(t)
    if done:
        got = f"{SOURCE_NAMES.get(done.get('source'), done.get('source'))}: {done.get('evidence')}"
        if done.get("source_urls"):
            got += f" ({'; '.join(done['source_urls'])})"
    elif ref:
        ev = ref["evidence"]
        got = (f"trusted reference {ev.get('record_id')}: {ev.get('answer')} ({ev.get('source_name')}, retrieved "
               f"{ev.get('retrieved')})")
    elif calc:
        got = f"calculator result: {calc.get('output')}"
    elif ind and ind.get("status") == "ok":
        got = f"an independent answer from {ind.get('model')} (secondary evidence, not a source)"
    elif any((s.get("step") or {}).get("kind") == "retrieval" and s.get("status") == "ok" for s in steps):
        got = "a retrieved passage (see Tools)"
    else:
        got = "none: the answer rests on the model's own knowledge"
    rows.append(("Evidence obtained", got))
    if (cov := coverage_row(t)) is not None:
        rows.append(cov)
    if done:
        answered = (f"deterministic: {SOURCE_NAMES.get(done.get('source'), done.get('source'))} ({done.get('detail')}); "
                    "0 model calls, 0 tokens, $0")
    else:
        n = sum(1 for s in steps if (s.get("step") or {}).get("kind") == "model" and _executed(s))
        answered = (f"model ({n} answer call{'s' if n != 1 else ''})" if n else
                    f"{UNAVAILABLE}: the response recorded no execution steps" if not steps and t.get("answer") else
                    "no answer was produced")
        if t.get("completion_note"):
            answered += f"; not answered deterministically: {t['completion_note'].removeprefix('model path: ')}"
    rows.append(("Deterministic or model", answered))
    methods = []
    if done:
        methods.append("deterministic validation: " + "; ".join(done.get("validation") or []))
    if ref:
        methods.append("draft compared with the trusted reference record")
    if calc and not done:
        methods.append("draft compared with the calculator result")
    if ind:
        methods.append(f"independent answer by {ind.get('model')} (it did not see the draft)" if ind.get("status") == "ok"
                       else f"independent check not completed: {ind.get('error') or ind.get('status')}")
    kv = t.get("knowledge_verification") or {}
    if kv.get("method") == "independent_answer":
        methods.append(f"required check outcome: {kv.get('outcome')} "
                       f"({'released' if kv.get('released') else 'draft withheld'})")
    for s in steps:
        st_ = s.get("step") or {}
        if st_.get("kind") == "verify" and (st_.get("args") or {}).get("against") != INDEPENDENT and _executed(s):
            methods.append(f"{'cross-check' if (st_.get('args') or {}).get('against') == 'cross_check' else 'verifier'} "
                           f"{s.get('model')} ({s.get('status')})")
    rows.append(("Verification method", "; ".join(methods) or "none"))
    label = a.get("evidence")
    left = {"tool_evidence": "low: a deterministic tool result backs the answer",
            "retrieved_evidence": "low: a source-linked record or passage backs the answer",
            "model_cross_check": "moderate: two models agree, but no source backs the answer",
            "partial_evidence": "moderate: a source backs some parts only; see Evidence coverage",
            "unverified_model_knowledge": "not assessed: nothing checked the answer",
            "insufficient_information": "unresolved: the evidence did not support releasing an answer"}.get(label)
    if t.get("status") == "needs_clarification":
        left = "unresolved: the question needs a clarification first"
    if left is None:
        left = "no answer was released" if t.get("status") != "complete" else NOT_RECORDED
    if k.get("kind") in ("time_sensitive", "external_evidence") and t.get("status") == "complete":
        left += "; the answer may be out of date (no current source was consulted)"
    if done and k.get("secondary"):
        left += "; only the deterministic part is backed"
    rows.append(("Remaining uncertainty", left))
    return rows


def render_why(t: dict) -> None:
    with st.expander("Why this route?", expanded=False):
        st.markdown("**Path taken:** " + md(" → ".join(route_pathway(t))))
        st.table(inert_table(why_rows(t), "aspect"))
        st.caption("From the returned trace: the router's estimate and plan, the steps that ran, and the confidence "
                   "check. It shows decisions and their recorded reasons, not the model's private reasoning.")


def render_budget(sent: str | None, t: dict) -> None:
    with st.expander("Token budget: allocated vs used", expanded=False):
        st.table(inert_table(budget_rows(sent, t), "budget item"))
        calls = executed_calls(t)
        st.markdown("**Model calls that actually ran** (cap sent with each call, tokens the provider reported)")
        if calls:
            st.table(inert_table(calls, "#"))
        else:
            st.markdown("No model call reached the provider.")
        for line in not_executed(t):
            st.caption(line)


def attachment_line(att: dict | None) -> str:
    """The attachment that went with this submission: name, size and fingerprint (never its content)."""
    if not att:
        return ""
    return (f"Sent with {'image' if att.get('kind') == 'image' else 'recording'} {att.get('name')} "
            f"({att.get('size', 0):,} bytes, sha256 {att.get('digest')}…)")


def render_measurement(t: dict, att: dict | None) -> None:
    """The tool's structured measurement, drawn as bars + rows. Only from the trace's tool step."""
    m, s = media_view.find_measurement(t)
    view = media_view.measurement_view(m)
    if view is None:
        return
    src = (f"Measured by {view['tool']} in {pg.fmt_ms(s.get('latency_ms'))} from the uploaded file"
           + (f" {att.get('name')} (sha256 {att.get('digest')}…)" if att else "")
           + ". Nothing here comes from model text.")
    st.html(media_view.measurement_html(view, source=src))


def route_sentence(t: dict) -> str:
    """One plain sentence about the route taken, from the trace (never from model text)."""
    path = [p for p in route_pathway(t) if p != "Input"]
    calls = (t.get("budget") or {}).get("model_calls_used")
    done = t.get("completion")
    if done:
        why = f"answered locally by {SOURCE_NAMES.get(done.get('source'), done.get('source'))} with no model call"
    elif calls:
        why = f"{calls} model call{'s' if calls != 1 else ''}"
    else:
        why = "no model call"
    return (f'<p class="nr-route"><b>Route:</b> {esc(" → ".join(path) or "no steps recorded")} '
            f"<span>({esc(why)})</span></p>")


def render(question: str, outcome, answer_length: str | None = None, attachment: dict | None = None) -> None:
    """The result, in reading order: the answer, a compact metric row, the route in one sentence, the pathway,
    then evidence and verification (expandable) and technical details (collapsed). A withheld draft is never
    shown as an answer: it stays in its own collapsed, labelled expander."""
    st.markdown(f"**Question:** {md(question)}")
    if attachment:
        st.caption(attachment_line(attachment))
    if outcome.trace is None:
        st.markdown(length_view(answer_length, outcome.trace))
        st.error(outcome.message)
        st.caption("No answer is shown for this submission because the request did not return a usable trace.")
        return
    t = outcome.trace
    graph = pg.build(t, provenance="new_live", elapsed_ms=outcome.elapsed_ms, answer_length=answer_length,
                     title=question)
    b = t.get("budget") or {}
    limits = b.get("limits") or {}

    # ---- 1. the outcome ------------------------------------------------------------------------------------
    status, stop_code = t.get("status"), t.get("stop_code")
    if status == "complete":
        st.success(f"**Answer:** {md(t.get('answer'))}")
    elif status == "needs_clarification":
        c = t.get("clarification") or {}
        st.info(f"**Clarification needed:** {md(c.get('question') or UNAVAILABLE)}")
        st.markdown(f"**Why:** {md(c.get('reason') or t.get('stop_reason') or STOP_TEXT['needs_clarification'])}")
        st.caption("Nothing was answered and no answer was released. Rephrase the question with the missing detail "
                   "and ask again.")
    else:
        where = f"Terminal status `{status or UNAVAILABLE}`" + (f", stop code `{stop_code}`" if stop_code else "") + "."
        if t.get("draft") or stop_code in WITHHELD_CODES:  # a draft existed but was held back
            st.warning("**Answer withheld.** NeuroRoute produced a draft but could not confirm it well enough to "
                       "release it, so it gave no answer rather than a possibly wrong one.")
        else:  # nothing usable was produced
            st.error("**No answer released.** NeuroRoute could not produce an answer it was able to release.")
        reason = t.get("stop_reason") or STOP_TEXT.get(stop_code)
        st.markdown(f"**Why:** {md(reason or UNAVAILABLE)}")
        if (cov := coverage_row(t)) is not None:  # which parts were answered and backed, in plain words
            st.markdown(f"**{cov[0]}:** {md(cov[1])}")
        with st.expander("Diagnostic details", expanded=False):
            st.markdown(where)
        if t.get("draft"):  # kept apart from any answer and collapsed by default
            with st.expander("Withheld draft (not released)", expanded=False):
                st.markdown("**Withheld draft (not released):**")
                st.code(t["draft"], language=None)

    # ---- 2. compact metrics, 3. the route in one sentence ----------------------------------------------------
    pv.metrics(graph)
    if t.get("total_cost_usd") is None:
        st.caption(cost_view(t)[1])
    st.html(route_sentence(t))
    render_measurement(t, attachment)

    # ---- 4. the interactive pathway ----------------------------------------------------------------------------
    st.html('<h2 class="nr-h2">Computational pathway</h2>')
    pv.pathway(graph, key=f"live_path_{pv.graph_uid(graph)}")

    # ---- 5. evidence and verification ------------------------------------------------------------------------
    with st.expander("Evidence and verification", expanded=False):
        if status == "complete":
            st.markdown(f"**Evidence:** {evidence_view(t)}")
            done = t.get("completion")
            if done:
                st.markdown(f"**Answered without a model call** by {SOURCE_NAMES.get(done.get('source'), done.get('source'))}"
                            f" ({done.get('detail')}): 0 model calls, 0 tokens, $0."
                            + (f" Local measurement and validation took {pg.fmt_ms(done.get('local_ms'))} plus the tool step."
                               if isinstance(done.get("local_ms"), (int, float)) else ""))
            elif not pg.execution_recorded(t):  # an answer with no record of how it was produced: claim nothing
                st.caption("Execution details unavailable: the response recorded no steps, so how this answer was "
                           "produced cannot be shown. No model, tool or deterministic path is claimed.")
        pv.evidence(graph, key=f"live_ev_{pv.graph_uid(graph)}")

    # ---- 6. technical details (collapsed) ----------------------------------------------------------------------
    st.html('<h2 class="nr-h2">Technical details</h2>')
    match = graph["policy"]["match"]
    st.html(pv.provenance_html(graph, "One POST /ask, answered synchronously; the pathway above replays the "
                                      "returned trace." + (f" The plan's recorded policies match the {match} profile "
                                                           "settings." if match in ("standard", "optimized", "reliable")
                                                           else "")))
    st.markdown(length_view(answer_length, t))
    a = t.get("assessment")
    with st.expander("Confidence check (as recorded)", expanded=False):
        if a:
            st.markdown(f"**Decision:** `{a.get('decision')}` (heuristic score {a.get('score')} vs threshold "
                        f"{a.get('threshold')}; an evidence score, not a probability)")
            st.markdown(f"**Evidence:** {evidence_view(t)}")
            for r in a.get("reasons") or []:
                st.markdown(f"- {md(r)}")
        else:
            st.markdown("No confidence decision was recorded (no draft reached the check).")
    with st.expander("Steps that actually ran", expanded=False):
        rows = step_rows(t)
        if rows:
            st.table(inert_table(rows, "#"))
        else:
            st.markdown("No steps were recorded.")
        st.caption(f"Sum of step times (trace.total_latency_ms): {fmt_ms(t.get('total_latency_ms'))}. "
                   "This excludes network and server overhead, so it is not the request time above.")
        if b:
            st.caption(f"Output tokens charged / allowed: {b.get('output_tokens_charged', UNAVAILABLE)} / "
                       f"{limits.get('max_output_tokens', UNAVAILABLE)} (budget accounting, separate from cost)")
    render_why(t)
    render_budget(answer_length, t)
