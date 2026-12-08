"""Trace -> computational-pathway graph. Pure Python: no Streamlit, no network, no neuroroute imports.

    graph = build(trace_dict, provenance="new_live", elapsed_ms=812.4)

Accepts a serialized POST /ask Trace (also what the offline explorer produces) or a compact v6 benchmark trace
(normalized by from_compact). The graph only states what the trace recorded:

* nodes appear in execution order; the executor is sequential, so there is no parallel branch;
* a planned step that never ran (skipped, pending, blocked by the budget) is drawn off the executed path and
  never given an execution order, tokens, cost or a model;
* a later answer call on the same tier is a same-model retry; only a call on a higher tier is an escalation;
* the estimator, knowledge assessment and router record no duration of their own: their time is "not recorded";
* fields a trace does not carry are reported as unavailable, never filled in.

Every string in the result is plain text. Renderers must insert it as text (never as markup) and must only
follow links in `links`, which are restricted here to http(s) URLs.
"""
from __future__ import annotations

import math
import re

import media_view

SCHEMA = 1
UNAVAILABLE = "unavailable"
NOT_RECORDED = "not recorded"
NOT_IN_EVIDENCE = "not in the packaged evidence"
MAX_TEXT = 4000

PROVENANCE = {
    "offline_fixture": "Offline fixture replay",
    "recorded_live": "Recorded live execution",
    "new_live": "Newly submitted live request",
}

# type -> (default label, colour group). Groups: input, routing (purple), tool (blue), model (pink),
# verify (gold), success (green), warn (amber), error (red). Grey is a state (skipped / planned), not a group.
NODE_TYPES = {
    "user_input": ("Your question", "input"),
    "complexity_estimator": ("Complexity estimator", "routing"),
    "knowledge_assessment": ("Knowledge assessment", "routing"),
    "dynamic_router": ("Dynamic router", "routing"),
    "trusted_reference": ("Trusted reference", "tool"),
    "handbook_retrieval": ("Handbook retrieval", "tool"),
    "calculator": ("Calculator", "tool"),
    "vision": ("Vision tool", "tool"),
    "audio": ("Audio tool", "tool"),
    "tool": ("Tool", "tool"),
    "model_small": ("Small model", "model"),
    "model_medium": ("Medium model", "model"),
    "model_large": ("Large model", "model"),
    "retry_same_model": ("Same-model retry", "model"),
    "escalation_stronger_model": ("Escalation", "verify"),
    "regeneration": ("Regeneration", "model"),
    "independent_check": ("Independent check", "verify"),
    "verifier": ("Verifier", "verify"),
    "confidence_check": ("Confidence check", "verify"),
    "local_validation": ("Local validation", "verify"),
    "deterministic_completion": ("Deterministic answer", "success"),
    "execution_unavailable": ("Execution details", "routing"),
    "clarification": ("Clarification", "warn"),
    "budget_stop": ("Budget stop", "warn"),
    "withheld_answer": ("Answer withheld", "warn"),
    "released_answer": ("Answer released", "success"),
    "execution_failure": ("Execution failure", "error"),
}
TERMINAL_TYPES = ("released_answer", "clarification", "budget_stop", "withheld_answer", "execution_failure")
TIER_RANK = {"small": 0, "medium": 1, "large": 2}
INDEPENDENT = "independent_answer"
TOOL_TYPES = {"trusted_reference": "trusted_reference", "calculator": "calculator", "vision_red_blue": "vision",
              "audio_half_levels": "audio"}
MEDIA_SOURCES = ("vision_red_blue", "audio_half_levels")   # deterministic completions drawn with a validation stage
NOT_RUN = {"skipped": "skipped (never attempted)", "pending": "pending (waiting on an unavailable stage)",
           "budget_exhausted": "blocked by the request budget"}
NOT_RUN_SHORT = {"skipped": "never attempted", "pending": "pending", "budget_exhausted": "blocked by budget"}
WITHHELD_CODES = {"answer_withheld", "no_stronger_model", "verification_unavailable", "check_failed"}

EVIDENCE_TEXT = {
    "tool_evidence": "Tool evidence: a deterministic calculator, pixel or audio result matches the answer",
    "retrieved_evidence": "Retrieved evidence: a source-linked record or passage backs the answer",
    "model_cross_check": "Model cross-check: a second model agreed (agreement, not proof)",
    "partial_evidence": "Partial evidence: a source backs some parts only",
    "unverified_model_knowledge": "Unverified model knowledge: nothing checked this answer",
    "insufficient_information": "Insufficient information: the draft was not accepted",
}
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
DECISION_TEXT = {"accept": "accepted", "escalate": "rejected (escalate)", "withhold": "withheld"}
CHECK_FLAGS = {
    "conflict": ("contradiction", "The independent answer contradicts the draft"),
    "unsupported": ("unsupported", "The independent answer does not support the draft"),
    "inconclusive": ("inconclusive", "The comparison of the draft with the independent answer was inconclusive"),
    "unverified_detail": ("partial", "The draft asserts more than the independent answer establishes"),
    "incomplete": ("partial", "Not every requested part is answered and backed"),
    "timeout": ("verification_failure", "The independent check timed out"),
    "provider_error": ("verification_failure", "The independent check hit a provider error"),
    "malformed": ("verification_failure", "The independent answer was malformed"),
    "truncated": ("verification_failure", "The independent answer was cut off"),
    "no_verifier": ("verification_failure", "No distinct verifier model was available"),
    "duplicate_model": ("verification_failure", "The only checker was the drafting model"),
    "budget_exhausted": ("budget_exhaustion", "The independent check was blocked by the budget"),
    "not_run": ("verification_failure", "The required independent check did not run"),
}

# Launcher profiles, as the plan records them (scripts/launch.py). A plan records fact_policy and
# completion_policy only when they are on.
STANDARD = {"truncation_retry": "escalate", "medium_drafter": "medium", "token_policy": "route_cap"}
OPTIMIZED = {"truncation_retry": "same_model_larger_cap", "medium_drafter": "price_dominant",
             "token_policy": "adaptive_first_call"}
SCOPED = {**OPTIMIZED, "token_policy": "answer_scope"}   # scripts/launch.py --profile scoped


# ---- small formatting helpers ---------------------------------------------------------------------------

def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def fmt_int(v, missing=NOT_RECORDED) -> str:
    return f"{int(v):,}" if _num(v) else missing


def fmt_ms(v, missing=NOT_RECORDED) -> str:
    if not _num(v):
        return missing
    return f"{v:.2f} ms" if v < 1 else f"{v:.1f} ms" if v < 10 else f"{v:,.0f} ms"


def fmt_usd(v, missing=UNAVAILABLE) -> str:
    if not _num(v):
        return missing
    return "$0" if v == 0 else f"${v:.8f}".rstrip("0").rstrip(".")


def text(v, limit=MAX_TEXT) -> str:
    """Plain text, length-capped. Control characters other than newline and tab are dropped."""
    s = "" if v is None else str(v)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s if len(s) <= limit else s[:limit] + "…"


def safe_url(u) -> str | None:
    s = str(u or "").strip()
    return s if re.fullmatch(r"https?://[^\s<>\"'`]+", s) and len(s) <= 500 else None


# ---- input normalization --------------------------------------------------------------------------------

def is_compact(t: dict) -> bool:
    return isinstance(t, dict) and "executed_steps" in t and "steps" not in t


def from_compact(c: dict, question: str | None = None) -> dict:
    """A v6 benchmark compact trace in the shape of a serialized Trace. Fields the compact record does not hold
    stay absent (the graph reports them as not in the packaged evidence)."""
    steps = []
    for e in c.get("executed_steps") or []:
        args = {"against": e["against"]} if e.get("against") else {}
        s = {"step": {"kind": e.get("kind"), "tier": e.get("tier"), "tool": e.get("tool"), "args": args},
             "status": e.get("status"), "model": e.get("model"), "max_tokens": e.get("max_tokens"),
             "finish_reason": e.get("finish"), "input_tokens": e.get("input_tokens"),
             "output_tokens": e.get("output_tokens"), "reasoning_tokens": e.get("reasoning_tokens"),
             "cost_usd": e.get("cost_usd"), "latency_ms": e.get("latency_ms"), "trigger": e.get("trigger"),
             "check_outcome": e.get("check_outcome"), "output": e.get("output") or ""}
        steps.append(s)
    conf = c.get("confidence") or {}
    assessment = ({k: conf.get(k) for k in ("score", "decision", "evidence", "reasons")}
                  if any(conf.get(k) is not None for k in ("score", "decision", "evidence")) else None)
    # The trace-level assessment is the check of the latest assessed draft (schemas.Trace.assessment): attach it
    # to the last answer call that ran. Earlier drafts' checks are not in the compact record.
    last = next((s for s in reversed(steps) if s["step"]["kind"] == "model" and executed(s)), None)
    if assessment and assessment.get("decision") and last is not None:
        last["assessment"] = dict(assessment)
    return {
        "query": question if question is not None else c.get("question", ""),
        "estimate": c.get("estimate"), "plan": c.get("plan"), "steps": steps,
        "status": c.get("status"), "stop_code": c.get("stop_code"), "stop_reason": c.get("stop_reason"),
        "answer": c.get("answer") or "", "assessment": assessment,
        "clarification": c.get("clarification"), "knowledge_verification": c.get("knowledge_verification"),
        "_compact": {"elapsed_ms": c.get("elapsed_ms"), "calls": c.get("calls"),
                     "http_attempts": c.get("http_attempts"), "cost_known_usd": c.get("cost_known_usd"),
                     "arm": c.get("arm"), "outcome_frozen_grading": c.get("outcome_frozen_grading")},
    }


# ---- step classification --------------------------------------------------------------------------------

def _kind(s: dict) -> str | None:
    return (s.get("step") or {}).get("kind")


def _args(s: dict) -> dict:
    return (s.get("step") or {}).get("args") or {}


def executed(s: dict) -> bool:
    """A step that was attempted. Model/verify calls count only when they reached the provider: ok, or failed
    with a model or a cap sent. A tool that reported not_applicable did run."""
    status, kind = s.get("status"), _kind(s)
    if kind in ("model", "verify"):
        return status == "ok" or (status == "failed" and bool(s.get("model") or s.get("max_tokens") is not None))
    return status in ("ok", "not_applicable", "failed")


def step_type(s: dict, prev_model: dict | None) -> str:
    st, kind = s.get("step") or {}, _kind(s)
    if kind == "retrieval":
        return "trusted_reference" if _args(s).get("collection") else "handbook_retrieval"
    if kind == "tool":
        tool = st.get("tool") or ""
        return next((v for k, v in TOOL_TYPES.items() if tool.startswith(k)), "tool")
    if kind == "verify":
        return "independent_check" if _args(s).get("against") == INDEPENDENT else "verifier"
    if kind == "model":
        tier = st.get("tier")
        if prev_model is None:
            return f"model_{tier}" if tier in TIER_RANK else "regeneration"
        before = (prev_model.get("step") or {}).get("tier")
        if tier and before and tier == before:
            return "retry_same_model"
        if TIER_RANK.get(tier, -1) > TIER_RANK.get(before, -1) >= 0:
            return "escalation_stronger_model"
        return "regeneration"
    return "tool"


def _tier_label(tier) -> str:
    return f"{str(tier).capitalize()} model" if tier else "Model"


# ---- graph construction ---------------------------------------------------------------------------------

def _node(nid, ntype, *, label=None, sub="", state="executed", seq=None, duration_ms=None, facts=None,
          texts=None, links=None, budget=None, step_index=None, badges=None, timed=None):
    base_label, group = NODE_TYPES[ntype]
    return {"id": nid, "type": ntype, "group": group, "label": text(label or base_label, 60), "sub": text(sub, 80),
            "state": state, "seq": seq, "duration_ms": duration_ms if _num(duration_ms) else None,
            "timed": bool(timed) if timed is not None else _num(duration_ms),
            "facts": [[text(k, 60), text(v, 600)] for k, v in (facts or [])],
            "texts": [{"title": text(t, 80), "body": text(b), "collapsed": bool(c)} for t, b, c in (texts or [])],
            "links": [{"label": text(lb, 120), "url": u} for lb, u in (links or []) if safe_url(u)],
            "budget": budget, "step_index": step_index, "badges": [text(b, 40) for b in (badges or [])],
            "col": 0.0, "lane": 0}


def policy_match(plan: dict) -> tuple[str, str]:
    """(short name, detail) of the launcher profile the plan's recorded policies match. This names a match
    on recorded settings; the API itself does not report which profile the backend was launched with."""
    if not plan or not any(k in plan for k in STANDARD):
        return "not recorded", "this trace does not record its policy settings"
    active = {k: plan.get(k) or STANDARD[k] for k in STANDARD}
    fact = plan.get("fact_policy") or "off"
    completion = plan.get("completion_policy") or "model"
    if active == STANDARD and fact == "off" and completion == "model":
        name = "standard"
    elif active == OPTIMIZED and fact == "off" and completion == "model":
        name = "optimized"
    elif active == OPTIMIZED and fact == "knowledge_checks" and completion == "deterministic":
        name = "reliable"
    elif active == SCOPED and fact == "knowledge_checks" and completion == "deterministic":
        name = "scoped"
    elif active == SCOPED and fact == "knowledge_checks_scoped" and completion == "deterministic":
        name = "scoped_checked (EXPERIMENTAL)"
    elif active == OPTIMIZED and fact == "bounded_checks" and completion == "model":
        name = "earlier reliable (bounded checks)"
    else:
        name = "custom combination"
    detail = (f"truncation retry {active['truncation_retry']}, medium drafter {active['medium_drafter']}, token "
              f"policy {active['token_policy']}, fact policy {fact}, completion {completion}")
    return name, detail


def _model_budget(s: dict, compact: bool) -> dict:
    cap, out, rsn = s.get("max_tokens"), s.get("output_tokens"), s.get("reasoning_tokens")
    missing = set(s.get("usage_missing") or [])
    out_known = _num(out) and "output_tokens" not in missing
    return {"cap": cap if _num(cap) else None,
            "output": out if out_known else None,
            "reasoning": rsn if _num(rsn) else None,
            "visible": (out - rsn) if out_known and _num(rsn) else None,
            "input": s.get("input_tokens") if _num(s.get("input_tokens")) and "input_tokens" not in missing else None,
            "utilization": (out / cap) if out_known and _num(cap) and cap > 0 else None,
            "truncated": s.get("finish_reason") == "length"}


def _model_facts(s: dict, ntype: str, prev_model: dict | None, trace: dict, compact: bool) -> list:
    st = s.get("step") or {}
    a = s.get("assessment") or {}
    attempt = s.get("attempt")
    role = {"retry_same_model": "same-model retry (not an escalation)",
            "escalation_stronger_model": f"escalation {((prev_model or {}).get('step') or {}).get('tier')} → {st.get('tier')}",
            "regeneration": "regeneration on another model"}.get(ntype, "first answer call")
    b = _model_budget(s, compact)
    missing = s.get("usage_missing") or []
    facts = [("Role", role), ("Model ID", s.get("model") or UNAVAILABLE), ("Tier", st.get("tier") or UNAVAILABLE),
             ("Attempt", str(attempt) if attempt is not None else (NOT_IN_EVIDENCE if compact else NOT_RECORDED)),
             ("Status", s.get("status") or UNAVAILABLE)]
    if prev_model is None:
        fc = (trace.get("plan") or {}).get("first_call") or {}
        why = fc.get("explanation") or "; ".join(((trace.get("estimate") or {}).get("reasons") or [])[:2])
        facts.append(("Why this tier", why or NOT_RECORDED))
    else:
        facts.append(("Why this call", s.get("trigger") or NOT_RECORDED))
    facts += [("Output-token limit (cap sent)", fmt_int(b["cap"])),
              ("Input tokens", fmt_int(b["input"], "not reported" if "input_tokens" in missing else NOT_RECORDED)),
              ("Output tokens", fmt_int(b["output"], "not reported" if "output_tokens" in missing else NOT_RECORDED)),
              ("Reasoning tokens (part of output)", fmt_int(b["reasoning"], "not reported")),
              ("Cost (estimate)", fmt_usd(s.get("cost_usd"), f"unknown ({s.get('cost_unknown_reason') or 'reason not recorded'})")),
              ("Latency", fmt_ms(s.get("latency_ms"))),
              ("Finish reason", {"length": "length (cut off at the cap)"}.get(s.get("finish_reason"), s.get("finish_reason"))
               or "not reported")]
    if a.get("decision"):
        facts.append(("Confidence decision", f"{DECISION_TEXT.get(a['decision'], a['decision'])} (heuristic score "
                                             f"{a.get('score')} vs threshold {a.get('threshold', NOT_RECORDED)})"))
        facts.append(("Why " + ("accepted" if a["decision"] == "accept" else "rejected"),
                      " | ".join(a.get("reasons") or []) or NOT_RECORDED))
    else:
        facts.append(("Confidence decision", "no check recorded for this draft" if not compact else NOT_IN_EVIDENCE))
    if s.get("error"):
        facts.append(("Error", s["error"]))
    pe = s.get("provider_error") or {}
    if pe:
        facts.append(("Provider error", f"{pe.get('category') or 'error'}"
                                        + (f" (HTTP {pe['http_status']})" if pe.get("http_status") else "")))
    return facts


def build(trace: dict, *, provenance: str = "new_live", elapsed_ms: float | None = None,
          answer_length: str | None = None, title: str | None = None) -> dict:
    """The pathway graph for one trace. `trace` may be a serialized Trace or a compact benchmark trace."""
    if not isinstance(trace, dict):
        raise TypeError("trace must be a dict")
    compact = is_compact(trace) or "_compact" in trace
    t = _clean(from_compact(trace) if is_compact(trace) else trace)
    est, plan = t.get("estimate") or {}, t.get("plan") or {}
    steps = [s for s in (t.get("steps") or []) if isinstance(s, dict)]
    status, stop_code = t.get("status"), t.get("stop_code")
    nodes, edges = [], []
    seq = 0

    def add(n):
        nodes.append(n)
        return n

    # 1. pre-execution stages: recorded results, no recorded duration of their own
    add(_node("input", "user_input", sub=f"answer length: {answer_length}" if answer_length else "",
              seq=(seq := seq + 1), timed=False,
              facts=[("Answer length", answer_length or NOT_RECORDED)],
              texts=[("Question", t.get("query") or NOT_RECORDED, False)]))
    if est:
        add(_node("estimator", "complexity_estimator", sub=f"{est.get('level') or '?'} · difficulty "
                  f"{est.get('difficulty', '?')}", seq=(seq := seq + 1), timed=False,
                  facts=[("Level", est.get("level") or NOT_RECORDED), ("Difficulty", str(est.get("difficulty", NOT_RECORDED))),
                         ("Risk", str(est.get("risk", NOT_IN_EVIDENCE if compact else NOT_RECORDED))),
                         ("Reasons", "; ".join(est.get("reasons") or []) or (NOT_IN_EVIDENCE if compact else NOT_RECORDED)),
                         ("Answer scope", (est.get("answer_scope") or {}).get("explanation")
                          or (NOT_IN_EVIDENCE if compact else NOT_RECORDED)),
                         ("Stage time", "not recorded (the trace times execution steps only)")]))
    else:
        add(_node("estimator", "complexity_estimator", sub=NOT_RECORDED, state="unavailable", timed=False,
                  facts=[("Estimate", f"{NOT_RECORDED} in this trace")]))
    k = est.get("knowledge") or {}
    if k:
        parts = k.get("parts") or []
        add(_node("knowledge", "knowledge_assessment", sub=str(k.get("kind") or "?").replace("_", " "),
                  seq=(seq := seq + 1), timed=False,
                  facts=[("Knowledge kind", str(k.get("kind") or NOT_RECORDED).replace("_", " ")),
                         ("Evidence route", str(k.get("evidence_route") or NOT_RECORDED).replace("_", " ")),
                         ("Trusted collection", k.get("reference_domain") or "none"),
                         ("Uncertainty", k.get("uncertainty") or (NOT_IN_EVIDENCE if compact else NOT_RECORDED)),
                         ("Reason", k.get("reason") or NOT_RECORDED),
                         ("Detected parts", " | ".join(text(p.get("text"), 120) for p in parts) if parts else "one part"),
                         ("Stage time", "not recorded (computed with the estimate)")]))
    pname, pdetail = policy_match(plan)
    fc = plan.get("first_call") or {}
    pbudget = plan.get("budget") or {}
    planned_txt = " → ".join(
        (p.get("tool") or (f"{p.get('tier')} model" if p.get("kind") == "model" else p.get("kind") or "?"))
        + (" (independent check)" if (p.get("args") or {}).get("against") == INDEPENDENT else "")
        for p in plan.get("steps") or []) or NOT_RECORDED
    add(_node("router", "dynamic_router", sub=f"{len(plan.get('steps') or [])} planned steps" if plan else NOT_RECORDED,
              state="executed" if plan else "unavailable", seq=(seq := seq + 1) if plan else None, timed=False,
              facts=[("Planned steps", planned_txt),
                     ("Model-call ceiling", fmt_int(pbudget.get("max_model_calls"))),
                     ("Output-token allowance", fmt_int(pbudget.get("max_output_tokens"))),
                     ("Answer cap per call", fmt_int(pbudget.get("max_tokens_per_call"))),
                     ("First-call allocation", fc.get("explanation") or NOT_RECORDED),
                     ("Answer-scope sizing", (plan.get("answer_scope") or {}).get("explanation")
                      or "not applied (token policy is not answer_scope, or the length is not Auto)"),
                     ("Independent check planned", "yes" if plan.get("knowledge_check") == INDEPENDENT else "no"),
                     ("Plan policies match", f"{pname} profile" if pname not in ("not recorded", "custom combination")
                      else pname), ("Policy settings", pdetail),
                     ("Stage time", "not recorded (planning is not timed)")]))

    # 2. execution steps, in trace order (the executor runs them one after another)
    prev_model = None
    pending_check = None      # model step whose confidence check is drawn after its verify steps
    rejected, last_exec_id = [], nodes[-1]["id"]
    for i, s in enumerate(steps):
        kind = _kind(s)
        if kind == "model" and pending_check is not None:
            add(_check_node(pending_check, (seq := seq + 1)))
            pending_check = None
        ran = executed(s)
        ntype = step_type(s, prev_model)
        if kind == "model" and not ran:  # a call that never ran is drawn as the tier it was planned on
            ntype = f"model_{(s.get('step') or {}).get('tier')}" if (s.get("step") or {}).get("tier") in TIER_RANK \
                else "regeneration"
        nid = f"s{i}"
        if not ran:
            why = NOT_RUN.get(s.get("status"), s.get("status") or UNAVAILABLE)
            st = (s.get("step") or {})
            add(_node(nid, ntype, label=_label_for(ntype, s, prev_model), sub=NOT_RUN_SHORT.get(s.get("status"), why),
                      state="blocked" if s.get("status") == "budget_exhausted" else "skipped", step_index=i, timed=False,
                      facts=[("Planned as", (st.get("tool") or _tier_label(st.get("tier")))
                              + (" (independent check)" if _args(s).get("against") == INDEPENDENT else "")),
                             ("Status", why), ("Model called", "none: this call never ran"),
                             ("Tokens / cost", "none: nothing was sent")]
                      + ([("Reason", s["error"])] if s.get("error") else [])))
            continue
        seq += 1
        if kind == "model":
            a = s.get("assessment") or {}
            decision = a.get("decision")
            state = "failed" if s.get("status") == "failed" else "rejected" if decision in ("escalate", "withhold") \
                else "executed"
            b = _model_budget(s, compact)
            badges = (["cut off"] if b["truncated"] else []) + (["rejected"] if state == "rejected" else [])
            out = s.get("output") or ""
            is_final = (status == "complete" and not t.get("completion") and decision != "escalate"
                        and _is_last_ok_model(steps, i))
            texts = []
            if out:
                title_ = ("Released answer" if is_final else
                          "Rejected draft (not released)" if state == "rejected" else "Draft (not released)")
                texts.append((title_, out, state == "rejected"))
            if state == "rejected":
                rejected.append({"attempt": s.get("attempt"), "model": text(s.get("model") or UNAVAILABLE, 80),
                                 "tier": (s.get("step") or {}).get("tier"), "text": text(out),
                                 "reasons": [text(r, 400) for r in a.get("reasons") or []],
                                 "decision": decision})
            add(_node(nid, ntype, label=_label_for(ntype, s, prev_model), sub=text(s.get("model") or "", 40),
                      state=state, seq=seq, duration_ms=s.get("latency_ms"), step_index=i, badges=badges,
                      facts=_model_facts(s, ntype, prev_model, t, compact), texts=texts, budget=b))
            prev_model = s
            if s.get("assessment"):
                pending_check = (s, i)
        elif kind == "verify":
            add(_verify_node(nid, ntype, s, i, seq, t))
        else:
            add(_tool_node(nid, ntype, s, i, seq))
        last_exec_id = nid
    if pending_check is not None:
        add(_check_node(pending_check, (seq := seq + 1)))

    # 3. deterministic completion and the terminal state
    # A deterministic answer is drawn only with evidence for it (completion_evidence); a complete trace with no
    # model call and no such evidence does not say how its answer was produced, and is shown as unavailable.
    done = completion_evidence(t)
    model_ran = any(_kind(s) == "model" and executed(s) for s in steps)
    if status == "complete" and done:
        facts = [("Source", str(done.get("source") or NOT_RECORDED).replace("_", " "))]
        if done["compact"]:
            facts += [("Completion record", NOT_IN_EVIDENCE),
                      ("Why this is deterministic", "status complete, completion policy deterministic, 0 model calls "
                                                    "recorded, and the tool result below")]
        else:
            facts += [("Detail", done.get("detail") or "")]
        checks = done.get("validation") or []
        media = done.get("source") in MEDIA_SOURCES and not done["compact"]
        if media:  # the checks ran locally before release: drawn as their own stage
            lms = (t.get("completion") or {}).get("local_ms")
            add(_node("validation", "local_validation", sub=f"{len(checks)} checks passed", seq=(seq := seq + 1),
                      duration_ms=lms if _num(lms) else None,
                      facts=[(f"Check {k}", text(c, 400)) for k, c in enumerate(checks, 1)]
                      + [("Model calls", "0"),
                         ("Stage time", fmt_ms(lms) + " measured locally (re-run, independent recount, read-back)"
                          if _num(lms) else NOT_RECORDED)]))
        facts += [("Evidence", done.get("evidence") or ""),
                  ("Validation", "; ".join(checks) or "none recorded") if not media
                  else ("Validation", f"{len(checks)} local checks passed (see Local validation)"),
                  ("Model calls", "0"), ("Tokens / cost", "0 tokens, $0 for this step")]
        dnode = add(_node("complete", "deterministic_completion", sub="0 model calls", seq=(seq := seq + 1),
                          timed=False, facts=facts,
                          links=[("Source", u) for u in done.get("source_urls") or [] if safe_url(u)]))
        if media and (view := media_view.measurement_view((t.get("completion") or {}).get("measurement"))):
            dnode["measurement"] = _measurement_payload(view)
    elif status == "complete" and not model_ran:
        add(_node("execution", "execution_unavailable", sub=UNAVAILABLE, state="unavailable", seq=(seq := seq + 1),
                  timed=False,
                  facts=[("Execution steps", f"{len(steps)} recorded" if steps else "none recorded in this trace"),
                         ("Completion record", NOT_IN_EVIDENCE if compact else NOT_RECORDED),
                         ("What this means", "the answer arrived without a record of how it was produced, so no "
                                             "model, tool or deterministic step is shown and no validation is "
                                             "claimed")]))
    term = _terminal(t)
    tnode = add(_node("terminal", term, sub=text(stop_code or status or UNAVAILABLE, 40).replace("_", " "),
                      seq=(seq := seq + 1),
                      timed=False, state="terminal",
                      facts=[("Status", status or UNAVAILABLE), ("Stop code", stop_code or NOT_RECORDED),
                             ("Why", t.get("stop_reason") or STOP_TEXT.get(stop_code) or NOT_RECORDED)],
                      texts=_terminal_texts(t, term)))

    _layout(nodes)
    edges = _edges(nodes, steps)
    return {"schema": SCHEMA, "title": text(title or "", 120),
            "provenance": provenance, "provenance_label": PROVENANCE.get(provenance, PROVENANCE["new_live"]),
            "nodes": nodes, "edges": edges, "terminal": {"type": term, "label": tnode["label"]},
            "metrics": metrics(t, elapsed_ms=elapsed_ms, provenance=provenance),
            "budget": budget(t), "evidence": evidence(t, rejected),
            "replay": {"recorded_ms": sum(n["duration_ms"] or 0 for n in nodes) if execution_recorded(t) else None,
                       "note": "Replay of recorded step durations, compressed. /ask is synchronous: the trace "
                               "arrives only when the request finishes, so this is not live progress."},
            "policy": {"match": pname, "detail": pdetail}, "compact": compact}


def _clean(t: dict) -> dict:
    """A shallow copy with malformed parts dropped: non-dict steps, step records and stage records."""
    t = dict(t)
    for k in ("estimate", "plan", "budget", "assessment", "completion", "clarification", "knowledge_verification"):
        if not isinstance(t.get(k), dict):
            t[k] = None
    steps = []
    for s in t.get("steps") if isinstance(t.get("steps"), list) else []:
        if isinstance(s, dict):
            steps.append(s if isinstance(s.get("step"), dict) else {**s, "step": {}})
    t["steps"] = steps
    return t


def _label_for(ntype: str, s: dict, prev_model) -> str:
    st = s.get("step") or {}
    if ntype == "retry_same_model":
        return f"Retry · {st.get('tier') or ''}".strip(" ·")
    if ntype == "escalation_stronger_model":
        return f"Escalate → {st.get('tier') or '?'}"
    if ntype == "regeneration":
        return f"Regenerate · {st.get('tier') or '?'}"
    if ntype == "tool":
        return text(st.get("tool") or "Tool", 40)
    return NODE_TYPES[ntype][0]


def _is_last_ok_model(steps, i) -> bool:
    return not any(_kind(s) == "model" and s.get("status") == "ok" for s in steps[i + 1:])


def _check_node(pending, seq):
    s, i = pending
    a = s.get("assessment") or {}
    d = a.get("decision")
    state = "executed" if d == "accept" else "rejected"
    return _node(f"c{i}", "confidence_check", sub=DECISION_TEXT.get(d, d or NOT_RECORDED), state=state, seq=seq,
                 timed=False, step_index=i,
                 facts=[("Decision", DECISION_TEXT.get(d, d or NOT_RECORDED)),
                        ("Heuristic score", f"{a.get('score')} vs threshold {a.get('threshold', NOT_RECORDED)} "
                                            "(an evidence score, not a probability of correctness)"),
                        ("Evidence label", EVIDENCE_TEXT.get(a.get("evidence"), a.get("evidence") or NOT_RECORDED)),
                        ("Reasons", " | ".join(a.get("reasons") or []) or NOT_RECORDED),
                        ("Checked draft", f"attempt {s.get('attempt')}" if s.get("attempt") is not None else "the draft before it"),
                        ("Stage time", "not timed separately (computed locally)")])


def _verify_node(nid, ntype, s, i, seq, t):
    kv = t.get("knowledge_verification") or {}
    outcome = s.get("check_outcome") or (kv.get("outcome") if ntype == "independent_check" else None)
    state = "failed" if s.get("status") == "failed" else "executed"
    if outcome in ("conflict", "unsupported", "inconclusive") and state == "executed":
        state = "rejected"
    facts = [("Model ID", s.get("model") or UNAVAILABLE), ("Tier", (s.get("step") or {}).get("tier") or UNAVAILABLE),
             ("Checks against", "an independent answer (the checker never saw the draft)" if ntype == "independent_check"
              else str(_args(s).get("against") or "the draft")),
             ("Why", s.get("trigger") or NOT_RECORDED), ("Status", s.get("status") or UNAVAILABLE)]
    if s.get("verdict"):
        facts.append(("Verdict", s["verdict"]))
    if outcome:
        facts.append(("Check outcome", outcome))
    if ntype == "independent_check" and kv.get("detail"):
        facts.append(("Comparison", kv["detail"]))
    b = _model_budget(s, False)
    facts += [("Output-token limit (cap sent)", fmt_int(b["cap"])), ("Output tokens", fmt_int(b["output"])),
              ("Reasoning tokens (part of output)", fmt_int(b["reasoning"], "not reported")),
              ("Cost (estimate)", fmt_usd(s.get("cost_usd"), "unknown")), ("Latency", fmt_ms(s.get("latency_ms"))),
              ("Finish reason", s.get("finish_reason") or "not reported")]
    if s.get("error"):
        facts.append(("Error", s["error"]))
    texts = [("Independent answer (model text)" if ntype == "independent_check" else "Verifier output",
              s.get("output"), True)] if s.get("output") else []
    badges = [outcome] if outcome and outcome != "agree" else (["agree"] if outcome == "agree" else [])
    return _node(nid, ntype, sub=text(s.get("model") or "", 40), state=state, seq=seq, duration_ms=s.get("latency_ms"),
                 step_index=i, facts=facts, texts=texts, budget=b, badges=badges)


def _tool_node(nid, ntype, s, i, seq):
    ev = s.get("evidence") or {}
    status = s.get("status")
    clar = status == "not_applicable" and (s.get("output") or "").startswith("needs clarification")
    sub = {"ok": "result", "not_applicable": "needs clarification" if clar else "not applicable",
           "failed": "failed"}.get(status, status or "")
    facts = [("Status", status or UNAVAILABLE), ("Latency", fmt_ms(s.get("latency_ms"))),
             ("Model calls", "0 (deterministic)" if ntype != "handbook_retrieval" else "0 (local corpus search)")]
    if s.get("source"):
        facts.append(("Source", s["source"]))
    if ev:
        facts += [("Record", ev.get("record_id") or ""), ("Looked up", ev.get("question") or ""),
                  ("Answer", ev.get("answer") or ""), ("Source name", ev.get("source_name") or ""),
                  ("Retrieved", ev.get("retrieved") or NOT_RECORDED),
                  ("Exact", "yes" if ev.get("exact", True) else "no (rounded)")]
        if ev.get("assumptions"):
            facts.append(("Assumptions", "; ".join(ev["assumptions"])))
    view = media_view.measurement_view(s.get("measurement")) if status == "ok" else None
    if view:
        facts += [(k, text(v, 300)) for k, v in view["rows"]]
    if s.get("error"):
        facts.append(("Error", s["error"]))
    urls = list(s.get("source_urls") or []) + [u for u in ev.get("source_urls") or [] if u not in (s.get("source_urls") or [])]
    texts = [("Tool output" if ntype != "handbook_retrieval" else "Retrieved passage", s.get("output"), False)] \
        if s.get("output") else []
    state = "failed" if status == "failed" else "not_applicable" if status == "not_applicable" else "executed"
    node = _node(nid, ntype, sub=sub, state=state, seq=seq, duration_ms=s.get("latency_ms"), step_index=i,
                 facts=facts, texts=texts, links=[("Source", u) for u in urls])
    if view:
        node["measurement"] = _measurement_payload(view)
    return node


def _measurement_payload(view: dict) -> dict:
    """Plain-text bar data for the renderer (no markup)."""
    return {"title": text(view["title"], 80), "verdict": text(view["verdict"], 200),
            "note": text(view["scale_note"], 400), "consistent": bool(view["consistent"]),
            "bars": [{"label": text(b["label"], 40), "share": max(0.0, min(1.0, float(b["share"]))),
                      "cls": b["cls"] if b["cls"] in media_view.COLOURS else "other", "text": text(b["text"], 80)}
                     for b in view["bars"]]}


def _terminal(t: dict) -> str:
    status, code = t.get("status"), t.get("stop_code")
    if status == "complete":
        return "released_answer"
    if status == "needs_clarification" or code == "needs_clarification":
        return "clarification"
    if status == "budget_exhausted" or code == "budget_exhausted":
        return "budget_stop"
    if t.get("draft") or code in WITHHELD_CODES:
        return "withheld_answer"
    return "execution_failure"


def _terminal_texts(t: dict, term: str) -> list:
    if term == "released_answer":
        return [("Released answer", t.get("answer") or "", False)]
    if term == "clarification":
        c = t.get("clarification") or {}
        return [("Clarification question", c.get("question") or NOT_RECORDED, False),
                ("Why", c.get("reason") or t.get("stop_reason") or STOP_TEXT["needs_clarification"], False)]
    out = [("Why", t.get("stop_reason") or STOP_TEXT.get(t.get("stop_code")) or NOT_RECORDED, False)]
    if t.get("draft"):
        out.append(("Withheld draft (not released)", t["draft"], True))
    return out


def _layout(nodes: list) -> None:
    """Executed nodes take consecutive columns on lane 0 in execution order. A planned step that never ran
    hangs below the gap after the last executed node before it (lane 1, 2, ... when several share a gap)."""
    col, gap_count = -1, {}
    for n in nodes:
        if n["seq"] is not None:
            col += 1
            n["col"], n["lane"] = float(col), 0
        else:
            key = max(col, 0)
            gap_count[key] = gap_count.get(key, 0) + 1
            n["col"], n["lane"] = key + 0.5, gap_count[key]


def _edges(nodes: list, steps: list) -> list:
    out, prev = [], None
    for n in nodes:
        if n["seq"] is None:
            if prev is not None:
                out.append({"from": prev["id"], "to": n["id"], "kind": "skipped", "executed": False, "label": ""})
            continue
        if prev is not None:
            kind, label = "flow", ""
            if n["type"] == "retry_same_model":
                kind, label = "retry", "retry · same model"
            elif n["type"] == "escalation_stronger_model":
                kind, label = "escalation", "escalate"
            elif n["type"] == "regeneration":
                kind, label = "retry", "regenerate"
            out.append({"from": prev["id"], "to": n["id"], "kind": kind, "executed": True, "label": label})
        prev = n
    return out


# ---- metrics, budget and evidence summaries --------------------------------------------------------------

def _ran_calls(t: dict) -> list:
    return [s for s in t.get("steps") or [] if _kind(s) in ("model", "verify") and executed(s)]


def execution_recorded(t: dict) -> bool:
    """True when the trace records how it ran: at least one step, a budget ledger call count, or (compact) a
    recorded call count. Without any of these, "no model call" cannot be told apart from "not recorded"."""
    steps = t.get("steps")
    return bool(isinstance(steps, list) and steps) or _num((t.get("budget") or {}).get("model_calls_used")) \
        or _num((t.get("_compact") or {}).get("calls"))


def usage_total(t: dict, field: str) -> dict:
    """Provider-reported `field` ("input_tokens" / "output_tokens") over the calls that reached the provider.
    A count listed in a step's usage_missing is a stored placeholder 0, never a reported value; an explicitly
    reported 0 is kept. status: "none" (recorded execution, no call reached the provider: 0 is confirmed),
    "complete", "partial" (value = known subtotal), "unavailable" (no attempted call reported it), "not_recorded" (an older trace without the field), or
    "unknown" (no execution record)."""
    calls = _ran_calls(t)
    if not calls:
        return ({"status": "none", "value": 0, "known": 0, "calls": 0} if execution_recorded(t)
                else {"status": "unknown", "value": None, "known": 0, "calls": 0})
    known = [s.get(field) for s in calls if _num(s.get(field)) and field not in (s.get("usage_missing") or [])]
    status = "complete" if len(known) == len(calls) else "partial" if known else "unavailable"
    if status == "unavailable" and not any(field in s or field in (s.get("usage_missing") or []) for s in calls):
        status = "not_recorded"  # an older trace that never stored the count: not a provider gap
    return {"status": status, "value": sum(known) if known else None, "known": len(known), "calls": len(calls)}


def usage_cell(u: dict, noun: str = "") -> tuple[str, str]:
    """(value, note) for a usage_total() result, shared by the metric strip and the Live Ask budget table."""
    n, c = u["calls"], u["calls"] - u["known"]
    if u["status"] == "complete":
        return fmt_int(u["value"]), "provider-reported"
    if u["status"] == "none":
        return "0", "no model call reached the provider"
    if u["status"] == "partial":
        return f"{fmt_int(u['value'])} known", f"incomplete: {c} of {n} calls did not report {noun or 'it'}"
    if u["status"] == "unavailable":
        return UNAVAILABLE, f"not reported by the provider ({n} call{'s' if n != 1 else ''})"
    if u["status"] == "not_recorded":
        return UNAVAILABLE, "not recorded in this trace"
    return UNAVAILABLE, "no execution record in this trace"


def completion_evidence(t: dict) -> dict | None:
    """The evidence that the answer was completed deterministically, or None. A serialized Trace carries it as
    `completion`. Compact benchmark records omit that field, so there it is accepted only when the record shows
    all of: status complete, completion policy deterministic, zero model calls recorded, a tool step that ran
    ok, no model call that ran, and the recorded "validated:" checks (which become the validation shown)."""
    done = t.get("completion")
    if isinstance(done, dict) and done:
        return {"compact": False, "source": done.get("source"), "detail": done.get("detail"),
                "evidence": done.get("evidence"), "validation": list(done.get("validation") or []),
                "source_urls": list(done.get("source_urls") or [])}
    compact = t.get("_compact")
    if not compact or t.get("status") != "complete":
        return None
    steps = t.get("steps") or []
    tools = [s for s in steps if _kind(s) in ("tool", "retrieval") and s.get("status") == "ok"]
    validated = [r.split(":", 1)[1].strip() for r in ((t.get("assessment") or {}).get("reasons") or [])
                 if isinstance(r, str) and r.startswith("validated:")]
    if ((t.get("plan") or {}).get("completion_policy") != "deterministic" or compact.get("calls") != 0 or not tools
            or any(_kind(s) == "model" and executed(s) for s in steps) or not validated):
        return None
    src = (tools[-1].get("step") or {}).get("tool") or _kind(tools[-1])
    return {"compact": True, "source": src, "detail": None, "evidence": text(tools[-1].get("output"), 400),
            "validation": validated, "source_urls": []}


def metrics(t: dict, *, elapsed_ms=None, provenance="new_live") -> list:
    """[label, value, note] rows for the compact metric strip. Missing values say so."""
    compact = t.get("_compact") or {}
    calls = _ran_calls(t)
    b = t.get("budget") or {}
    limits = b.get("limits") or (t.get("plan") or {}).get("budget") or {}
    recorded = execution_recorded(t)
    used = b.get("model_calls_used") if _num(b.get("model_calls_used")) else len(calls) if recorded else None
    allowed = limits.get("max_model_calls")
    models = sorted({s.get("model") for s in calls if s.get("model")})
    types, prev = [], None
    for s in t.get("steps") or []:
        if _kind(s) == "model" and executed(s):
            types.append(step_type(s, prev))
            prev = s
    inp_v, inp_n = usage_cell(usage_total(t, "input_tokens"), "input tokens")
    out_v, out_n = usage_cell(usage_total(t, "output_tokens"), "output tokens")
    rsn = [s.get("reasoning_tokens") for s in calls if _num(s.get("reasoning_tokens"))]
    time_k = "Total time"
    if elapsed_ms is not None:
        time_k, time_v, time_n = "Request time (client, end to end)", fmt_ms(elapsed_ms), "network, server and all steps"
    elif _num(compact.get("elapsed_ms")):
        time_v, time_n = fmt_ms(compact["elapsed_ms"]), "recorded in the benchmark"
    else:
        total = sum(s.get("latency_ms") or 0 for s in t.get("steps") or [])
        lms = (t.get("completion") or {}).get("local_ms") if isinstance(t.get("completion"), dict) else None
        total += lms if _num(lms) else 0
        time_v, time_n = fmt_ms(total), ("local execution only (fixture: no network, no model)"
                                          if provenance == "offline_fixture" else "sum of recorded step times"
                                          + (" + local validation" if _num(lms) else ""))
    if "total_cost_usd" in t and t.get("total_cost_usd") is None:
        cost_v, cost_n = "Estimate incomplete", f"known subtotal {fmt_usd(t.get('priced_cost_usd'))}"
    else:
        cost = t.get("total_cost_usd") if "total_cost_usd" in t else compact.get("cost_known_usd")
        cost_v = fmt_usd(cost)
        cost_n = ("fixture data" if provenance == "offline_fixture" else
                  "known cost in the benchmark" if compact else
                  "estimate from configured rates, not a bill" if recorded or _num(cost) else
                  "no execution record in this trace")
    kv = t.get("knowledge_verification") or {}
    verifies = [s for s in calls if _kind(s) == "verify"]
    if kv:
        ver = f"{kv.get('outcome')} ({'released' if kv.get('released') else 'withheld'})"
    elif verifies:
        ver = ", ".join(sorted({(s.get("verdict") or s.get("check_outcome") or s.get("status") or "?") for s in verifies}))
    elif completion_evidence(t):
        ver = "deterministic validation"
    elif not recorded:
        ver = "not recorded"
    else:
        ver = "none run"
    return [[time_k, time_v, time_n],
            ["Model calls (used / allowed)",
             f"{used} / {fmt_int(allowed, '?')}" if used is not None else UNAVAILABLE,
             "from the budget ledger" if _num(b.get("model_calls_used")) else
             "counted from the steps" if recorded else "no execution record in this trace"],
            ["Models used", ", ".join(m.split("/")[-1] for m in models) or ("none" if recorded else UNAVAILABLE),
             f"{len(models)} distinct" if recorded else "no execution record in this trace"],
            ["Estimated cost", cost_v, cost_n],
            ["Input tokens", inp_v, inp_n],
            ["Output tokens", out_v, out_n],
            ["Reasoning tokens", fmt_int(sum(rsn)) if rsn else
             ("0" if not calls and recorded else UNAVAILABLE if not recorded else "not reported"),
             "part of output tokens, not extra"],
            ["Same-model retries", str(types.count("retry_same_model")) if recorded else UNAVAILABLE, "not escalations"],
            ["Tier escalations", str(types.count("escalation_stronger_model")) if recorded else UNAVAILABLE,
             "to a stronger tier"],
            ["Verification calls", str(len(verifies)) if recorded else UNAVAILABLE, f"outcome: {ver}"]]


def budget(t: dict) -> dict:
    """Request budget: allowances and provider-reported use. 'Charged' (which includes reservations for calls
    that reported no usage) is kept apart from what the provider reported."""
    b = t.get("budget") or {}
    limits = b.get("limits") or (t.get("plan") or {}).get("budget") or {}
    calls = _ran_calls(t)
    # Provider-reported output only: a placeholder 0 (usage_missing) never counts as reported. The ledger's
    # output_tokens_reported sums the supplied counts only, so it equals the known subtotal; it is used when
    # the trace has no step records.
    u = usage_total(t, "output_tokens")
    if u["status"] == "unknown" and _num(b.get("output_tokens_reported")):
        u = {**u, "status": "complete", "value": b["output_tokens_reported"]}
    rsn = [s.get("reasoning_tokens") for s in calls if _num(s.get("reasoning_tokens"))]
    used = b.get("model_calls_used") if _num(b.get("model_calls_used")) else len(calls) if execution_recorded(t) else None
    per_call = []
    for s in calls:
        mb = _model_budget(s, False)
        per_call.append({"label": text(f"{(s.get('step') or {}).get('tier') or '?'} · {'check' if _kind(s) == 'verify' else 'answer'}", 40),
                         "model": text(s.get("model") or UNAVAILABLE, 60), **mb})
    return {"calls_used": used, "calls_allowed": limits.get("max_model_calls"),
            "output_reported": u["value"], "output_status": u["status"],
            "output_calls_missing": u["calls"] - u["known"], "output_calls": u["calls"],
            "execution_recorded": execution_recorded(t), "output_allowed": limits.get("max_output_tokens"),
            "output_charged": b.get("output_tokens_charged") if _num(b.get("output_tokens_charged")) else None,
            "output_remaining": b.get("output_tokens_remaining") if _num(b.get("output_tokens_remaining")) else None,
            "calls_remaining": b.get("model_calls_remaining") if _num(b.get("model_calls_remaining")) else None,
            "reasoning": sum(rsn) if rsn else None, "per_call": per_call,
            "ledger": bool(b), "cap_per_call": limits.get("max_tokens_per_call"),
            "cap_first_call": limits.get("max_tokens_first_call"),
            "cap_verify": limits.get("max_tokens_per_verify_call"),
            "cap_truncation_retry": limits.get("max_tokens_per_truncation_retry")}


def evidence(t: dict, rejected: list | None = None) -> dict:
    """What backs (or blocked) the outcome: sources, checks, coverage, flags. Plain text only."""
    a = t.get("assessment") or {}
    steps = t.get("steps") or []
    sources = []
    for s in steps:
        kind, ev = _kind(s), s.get("evidence") or {}
        if not executed(s) or kind not in ("tool", "retrieval"):
            continue
        typ = step_type(s, None)
        urls = [u for u in list(s.get("source_urls") or []) + list(ev.get("source_urls") or []) if safe_url(u)]
        sources.append({"type": typ, "label": NODE_TYPES[typ][0], "status": s.get("status"),
                        "summary": text(ev.get("answer") or s.get("output") or s.get("error") or "", 600),
                        "detail": text(" · ".join(x for x in (ev.get("record_id"), ev.get("source_name"),
                                                               f"retrieved {ev['retrieved']}" if ev.get("retrieved") else "",
                                                               s.get("source")) if x), 300),
                        "urls": list(dict.fromkeys(urls))})
    done = t.get("completion") or {}
    for u in done.get("source_urls") or []:
        if safe_url(u) and not any(u in x["urls"] for x in sources):
            sources.append({"type": "deterministic_completion", "label": "Deterministic answer", "status": "ok",
                            "summary": text(done.get("evidence"), 600), "detail": "", "urls": [u]})
    ind = next((s for s in reversed(steps) if _kind(s) == "verify" and _args(s).get("against") == INDEPENDENT
                and executed(s)), None)
    kv = t.get("knowledge_verification") or {}
    flags = []
    outcome = kv.get("outcome") or (ind or {}).get("check_outcome")
    if outcome in CHECK_FLAGS:
        flags.append(list(CHECK_FLAGS[outcome]))
    if any(s.get("finish_reason") == "length" for s in steps if executed(s)):
        flags.append(["truncation", "At least one call was cut off at its token cap"])
    if any(_kind(s) == "verify" and s.get("status") == "failed" for s in steps) and not any(f[0] == "verification_failure" for f in flags):
        flags.append(["verification_failure", "A verification call failed"])
    if t.get("stop_code") == "budget_exhausted" or any(s.get("status") == "budget_exhausted" for s in steps):
        flags.append(["budget_exhaustion", "A needed call was blocked by the request budget"])
    if t.get("status") == "needs_clarification":
        flags.append(["clarification", "The question needs a clarification before it can be answered"])
    proof = completion_evidence(t)
    if t.get("status") == "complete" and not execution_recorded(t):
        flags.append(["execution_unavailable", "Execution details unavailable: the response recorded no steps, so "
                                               "how the answer was produced cannot be shown"])
    cov = a.get("coverage") or {}
    parts = [{"part": text(p.get("part"), 200), "status": p.get("status") or "?",
              "evidence": text(p.get("evidence") or "", 300), "check": text(p.get("check") or "", 80),
              "needs_evidence": bool(p.get("needs_evidence"))} for p in cov.get("parts") or []]
    if cov and not cov.get("complete") and not any(f[0] == "partial" for f in flags):
        flags.append(["partial", "Coverage is incomplete: not every part is answered and backed"])
    if a.get("evidence") == "partial_evidence" and not any(f[0] == "partial" for f in flags):
        flags.append(["partial", "Only some parts are backed by a source"])
    return {"execution_recorded": execution_recorded(t), "label": a.get("evidence"),
            "label_text": EVIDENCE_TEXT.get(a.get("evidence"),
                                                                         a.get("evidence") or "no evidence label"),
            "score": a.get("score") if _num(a.get("score")) else None,
            "threshold": a.get("threshold") if _num(a.get("threshold")) else None,
            "decision": a.get("decision"), "reasons": [text(r, 500) for r in a.get("reasons") or []],
            "sources": sources,
            "independent": ({"model": text(ind.get("model") or UNAVAILABLE, 80), "status": ind.get("status"),
                             "outcome": outcome, "answer": text(ind.get("output") or "", 1200),
                             "detail": text(kv.get("detail") or "", 600)} if ind else None),
            "verification": ({k: (text(v, 600) if isinstance(v, str) else v) for k, v in kv.items()} if kv else None),
            "coverage": {"compound": bool(cov.get("compound")), "complete": bool(cov.get("complete")), "parts": parts,
                         "unrequested": [text(u, 120) for u in (cov.get("unrequested") or [])[:5]]} if cov else None,
            "flags": flags, "rejected": rejected or [],
            "clarification": ({"question": text((t.get("clarification") or {}).get("question")),
                               "reason": text((t.get("clarification") or {}).get("reason"))}
                              if t.get("clarification") else None),
            "completion": ({"source": proof.get("source"), "detail": text(proof.get("detail")),
                            "validation": [text(v, 200) for v in proof.get("validation") or []]} if proof else None)}
