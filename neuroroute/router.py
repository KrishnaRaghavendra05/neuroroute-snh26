"""Day 3: turn an estimate into an execution plan (Model/Tool Graph Generation).

    from neuroroute.router import route, UnsupportedToolError
    plan = route(estimate)            # -> schemas.Plan

Pure function: no network, no provider, no prices, no tool execution, and it
never mutates the estimate. Steps are ordered and the executor runs them in
order; each step may use the results of every step before it:

    retrieval -> tool(calculator, vision_red_blue, audio_half_levels) -> model (primary answer) -> verify

Difficulty, capabilities and risk are independent: capabilities add steps,
level picks the primary tier, high risk upgrades the tier to large and adds a
verify step. Exactly one model step per plan.

Biography lookups ("Who is <name>?", estimate.biography_subject) that name no local
document get a reference lookup (a retrieval step with args collection="people") and
a verify step with args against="reference": the draft is checked against the matched
reference passage only. Neither changes the tier or the budget.
"""
from __future__ import annotations

from neuroroute import estimator
from neuroroute.schemas import (TIERS, AnswerLength, ComputeBudget, Estimate, FirstCallAllocation, FirstCallWorkload,
                                Level, Plan, PlanStep, Tier, TokenPolicy, TruncationRetry)

REFERENCE_COLLECTION = "people"  # biography lookups: neuroroute.tools.references.COLLECTION

LEVEL_TIER: dict[Level, Tier] ={"easy": "small", "medium": "medium", "hard": "large"}

# Step-kind order every plan follows; the executor validates against it.
STEP_ORDER: tuple[str, ...] = ("retrieval", "tool", "model", "verify")

# Estimator emits risk 0.0 or estimator.HIGH_RISK (0.8); anything >= this verifies.
RISK_VERIFY_THRESHOLD = 0.5
RISK_TIER: Tier = "large"

# Compute budget per request (hackathon defaults, tunable, not measured optima).
# Retrieval and tool steps use no model calls. Spare calls exist for Day 4
# verification/escalation; nothing makes a call just to use the allowance.
BUDGETS: dict[str, ComputeBudget] = {
    "easy": ComputeBudget(max_model_calls=2, max_tokens_per_call=128, max_output_tokens=256),
    "medium": ComputeBudget(max_model_calls=2, max_tokens_per_call=256, max_output_tokens=512),
    "hard": ComputeBudget(max_model_calls=3, max_tokens_per_call=512, max_output_tokens=1024),
}
RISK_BUDGET = "hard"  # high risk (verification planned) gets the hard budget

# ---- answer length: the ONE place that sizes answer calls ------------------------------
# POST /ask, the Live Ask page (through /ask), the Explore page and the benchmark's
# adaptive arm all call route(), so the same question and length always get the same
# budget. A length choice changes only the answer calls' output cap and the request
# total: never the tier, the tools, the call limit, or the verifier's cap.
BRIEF_CAP = 128           # brief: a concise answer
LONG_FORM_MIN_CAP = 512   # auto: floor for questions that ask for an explanation/story/walkthrough
DETAILED_CAP = 2048       # detailed: room for a developed, several-paragraph answer
DEFAULT_ANSWER_LENGTH: AnswerLength = "auto"


def answer_cap(est: Estimate, answer_length: AnswerLength, level_cap: int,
               token_policy: TokenPolicy = "route_cap") -> int:
    """Output cap for every answer attempt (the first one and any regeneration)."""
    if answer_length == "brief":
        return BRIEF_CAP
    if answer_length == "detailed":
        return DETAILED_CAP
    if token_policy == "answer_scope" and est.answer_scope is not None:
        # EXPERIMENTAL: the question's answer scope sizes the call (a list or an overview gets more room than a
        # single fact); never below the route's own cap.
        return max(level_cap, est.answer_scope.cap)
    # auto: economical level caps for lookups and calculations; a floor for long-form asks
    return max(level_cap, LONG_FORM_MIN_CAP) if est.long_form else level_cap


# ---- EXPERIMENTAL truncation retry ------------------------------------------------------
# truncation_retry="same_model_larger_cap": when an Auto route's answer cap is below
# TRUNCATION_RETRY_CAP, a first answer cut off at that cap may be retried ONCE on the same
# model with TRUNCATION_RETRY_CAP. The request total is raised up front to first cap + retry
# cap so the retry is never starved; the call ceiling is unchanged. Every other rejection
# (calculator mismatch, invented citation, verdict...) escalates exactly as before, with the
# route's own per-call cap. "escalate" (the default) is the original policy.
DEFAULT_TRUNCATION_RETRY: TruncationRetry = "escalate"
TRUNCATION_RETRY_CAP = 512


def with_truncation_retry(budget: ComputeBudget, answer_length: AnswerLength,
                          truncation_retry: TruncationRetry) -> ComputeBudget:
    cap = budget.max_tokens_per_call
    if truncation_retry != "same_model_larger_cap" or answer_length != "auto" or cap >= TRUNCATION_RETRY_CAP:
        return budget
    return budget.model_copy(update={
        "max_tokens_per_truncation_retry": TRUNCATION_RETRY_CAP,
        "max_output_tokens": max(budget.max_output_tokens, cap + TRUNCATION_RETRY_CAP),
    })


def budget_for(est: Estimate, answer_length: AnswerLength = DEFAULT_ANSWER_LENGTH,
               truncation_retry: TruncationRetry = DEFAULT_TRUNCATION_RETRY,
               token_policy: TokenPolicy = "route_cap") -> ComputeBudget:
    return with_truncation_retry(_length_budget(est, answer_length, token_policy), answer_length, truncation_retry)


# ---- EXPERIMENTAL adaptive first-call allocation -------------------------------------------
# token_policy="adaptive_first_call": the FIRST answer call's cap follows the work the query
# measurably asks for (estimator signals, read as typed fields; never the reason strings).
#
#   workload    when (Auto routes without a verify step)                     first-call cap
#   direct      none of the triggers below: lookups, bare expressions,      the route cap
#               single-quantity conversions                                 (easy 128, medium 256)
#   multi_step  a word problem combining >= MANY_QUANTITIES quantities,      MULTI_STEP_FIRST_CAP
#               a range count, a dependent step, retrieval combined with
#               a computed amount, or >= 2 comparisons/constraints
#   complex     a hard route: the large tier has no stronger model to       the route's whole output
#               escalate to and no verify step is planned, so its later     allowance, at most
#               calls can never run: their allowance moves to the first     COMPLEX_FIRST_CAP
#
# Budget rules: the call ceiling never changes; regenerations keep the route's own cap; the
# request total is raised only to fit first cap + one regeneration at the route cap (easy and
# medium under same_model_larger_cap: unchanged at 640 / 768; complex: unchanged). A same-model
# truncation retry stays budgeted only while it is LARGER than the first cap. Brief, Detailed,
# long-form Auto (its own floor), high-risk and biography routes (verify step) are unchanged.
# The executor never follows a cut-off answer under this policy with a call whose cap is not
# larger than the cut-off one (executor.cutoff_followup_blocked).
DEFAULT_TOKEN_POLICY: TokenPolicy = "route_cap"
# Policies that run the adaptive first-call allocation. answer_scope = adaptive_first_call + scope-sized Auto caps
# (answer_cap): with a scope cap at or above the multi-step allocation the route cap is simply kept.
ADAPTIVE_TOKEN_POLICIES: tuple[TokenPolicy, ...] = ("adaptive_first_call", "knowledge_adaptive", "answer_scope")
MULTI_STEP_FIRST_CAP = TRUNCATION_RETRY_CAP   # 512
COMPLEX_FIRST_CAP = 1024
MULTI_STEP_MIN_REASONING = 2                  # comparisons + constraints


def mixed_evidence_parts(est: Estimate) -> list[str]:
    """knowledge_adaptive: the parts of a compound question the model must supply itself while a trusted local
    record answers another part (typed KnowledgeAssessment.parts; never the reason strings). Live first pass
    2026-12-07: both such first calls on a reasoning model ran out of their 128-token cap before any visible
    text (L01, L22); none of the 11 other first calls did."""
    k = est.knowledge
    parts = (k.parts or []) if k is not None else []
    local = [p for p in parts if p.evidence is not None]
    open_ = [p.text for p in parts if p.needs_evidence and p.evidence is None]
    clarified = k is not None and (k.clarification_question or any(p.clarification for p in parts))
    return open_ if (local and open_ and not clarified) else []


def first_call_workload(est: Estimate, token_policy: TokenPolicy = "adaptive_first_call"
                        ) -> tuple[FirstCallWorkload, list[str]]:
    """(workload, triggers) from typed estimate fields only."""
    s = est.signals
    if level_of(est) == "hard":
        return "complex", [f"hard route (difficulty {est.difficulty})"]
    if token_policy == "knowledge_adaptive" and (open_ := mixed_evidence_parts(est)):
        return "mixed_evidence", [f"compound question: a trusted record answers one part, the model must supply "
                                  f"{len(open_)} other part(s) ({'; '.join(open_)[:120]})"]
    triggers: list[str] = []
    if s.quantities >= estimator.MANY_QUANTITIES and not s.bare_arithmetic:
        triggers.append(f"word problem combining {s.quantities} quantities")
    if s.range_count:
        triggers.append("counts integers in a range")
    if s.dependent_steps:
        triggers.append(f"{s.dependent_steps} dependent step(s)")
    if est.needs_retrieval and (s.computed_amount_cue or "calculator" in est.needs_tools):
        triggers.append("retrieval combined with a computed amount")
    if s.comparisons + s.constraints >= MULTI_STEP_MIN_REASONING:
        triggers.append(f"{s.comparisons} comparison(s) and {s.constraints} constraint(s)")
    return ("multi_step" if triggers else "direct"), triggers


def first_call_allocation(est: Estimate, budget: ComputeBudget, *, answer_length: AnswerLength, tier: Tier,
                          verifies: bool, token_policy: TokenPolicy = "adaptive_first_call"
                          ) -> tuple[ComputeBudget, FirstCallAllocation]:
    """(budget to enforce, recorded allocation) under token_policy="adaptive_first_call" (or the experimental
    "knowledge_adaptive", which adds the mixed_evidence workload; same budget rules)."""
    route_cap, route_total = budget.max_tokens_per_call, budget.max_output_tokens

    def record(workload, first, total, triggers, why):
        return FirstCallAllocation(policy=token_policy, workload=workload, first_call_cap=first,
                                   route_cap=route_cap, max_output_tokens=total,
                                   route_max_output_tokens=route_total, triggers=triggers, explanation=why)

    skip = ("an explicit answer length sizes every answer call" if answer_length != "auto"
            else "a verify step is planned; its budget is kept as routed" if verifies
            else "the estimate carries no typed signals" if est.signals is None else None)
    if skip:
        return budget, record("not_applied", route_cap, route_total, [], f"route cap kept: {skip}")
    workload, triggers = first_call_workload(est, token_policy)
    if workload == "complex" and tier == TIERS[-1]:
        first, total = min(COMPLEX_FIRST_CAP, route_total), route_total
        why = (f"first call may use {first} tokens: hard route on the top tier ({tier}) with no verify step, so no "
               f"stronger model or second answer call can follow; request total unchanged ({route_total})")
    elif workload in ("multi_step", "complex", "mixed_evidence"):
        first = max(route_cap, MULTI_STEP_FIRST_CAP)
        total = max(route_total, first + route_cap)
        why = (f"first call may use {first} tokens ({'; '.join(triggers)}); a regeneration keeps the route cap "
               f"{route_cap}; request total {route_total}" + (f" -> {total}" if total != route_total else " unchanged"))
    else:
        return budget, record("direct", route_cap, route_total, [],
                              f"route cap kept ({route_cap}): direct question, no multi-step signal")
    if first <= route_cap:
        return budget, record(workload, route_cap, route_total, triggers,
                              f"route cap kept ({route_cap}): already at least the {workload} allocation")
    retry = budget.max_tokens_per_truncation_retry
    if retry is not None and retry <= first:  # a retry must have more room than the cut-off attempt
        retry = None
        why += f"; the same-model truncation retry ({budget.max_tokens_per_truncation_retry}) is dropped: not larger"
    return (budget.model_copy(update={"max_tokens_first_call": first, "max_output_tokens": total,
                                      "max_tokens_per_truncation_retry": retry}),
            record(workload, first, total, triggers, why))


def _length_budget(est: Estimate, answer_length: AnswerLength, token_policy: TokenPolicy = "route_cap"
                   ) -> ComputeBudget:
    key = RISK_BUDGET if est.risk >= RISK_VERIFY_THRESHOLD else level_of(est)
    base = BUDGETS[key].model_copy()
    cap = answer_cap(est, answer_length, base.max_tokens_per_call, token_policy)
    if cap == base.max_tokens_per_call:
        return base  # unchanged level budget (every lookup/calculation on auto)
    # Total = every permitted call at its full cap, so a retry is never starved by its
    # first attempt. With a verify step the calls alternate answer, verify, answer, ...
    calls = base.max_model_calls
    verifies = calls // 2 if est.risk >= RISK_VERIFY_THRESHOLD else 0
    answers = calls - verifies
    verify_cap = base.max_tokens_per_call  # the verifier keeps the route's own cap
    return ComputeBudget(max_model_calls=calls, max_tokens_per_call=cap,
                         max_output_tokens=answers * cap + verifies * verify_cap,
                         max_tokens_per_verify_call=verify_cap if verifies else None)


# Tools the executor will know how to run, in the order they run.
SUPPORTED_TOOLS: tuple[str, ...] = ("calculator", "vision_red_blue", "audio_half_levels")

# Fallback for estimates without `level`: same boundaries as the estimator's
# work units (difficulty = BASE + STEP * work), i.e. 0.45 and 0.75.
MEDIUM_MIN_DIFFICULTY = round(
    estimator.BASE_DIFFICULTY + estimator.DIFFICULTY_STEP * estimator.MEDIUM_MIN_WORK, 2
)
HARD_MIN_DIFFICULTY = round(
    estimator.BASE_DIFFICULTY + estimator.DIFFICULTY_STEP * estimator.HARD_MIN_WORK, 2
)


class UnsupportedToolError(ValueError):
    """The estimate asks for a tool the pipeline cannot run."""

    def __init__(self, tools: list[str]):
        self.tools = tools
        super().__init__(f"unsupported tool(s): {', '.join(tools)}")


def level_of(est: Estimate) -> Level:
    """Typed level if present, else derived from numeric difficulty."""
    if est.level is not None:
        return est.level
    if est.difficulty >= HARD_MIN_DIFFICULTY:
        return "hard"
    if est.difficulty >= MEDIUM_MIN_DIFFICULTY:
        return "medium"
    return "easy"


def route(est: Estimate, answer_length: AnswerLength = DEFAULT_ANSWER_LENGTH,
          truncation_retry: TruncationRetry = DEFAULT_TRUNCATION_RETRY,
          token_policy: TokenPolicy = DEFAULT_TOKEN_POLICY) -> Plan:
    """Build the ordered plan for one estimate, requested answer length, truncation-retry
    policy (default: the original escalation) and first-call token policy (default: route
    cap). Raises UnsupportedToolError."""
    requested = list(dict.fromkeys(est.needs_tools))  # dedupe, keep order
    unsupported = [t for t in requested if t not in SUPPORTED_TOOLS]
    if unsupported:
        raise UnsupportedToolError(unsupported)

    high_risk = est.risk >= RISK_VERIFY_THRESHOLD
    tier = RISK_TIER if high_risk else LEVEL_TIER[level_of(est)]

    biography = est.biography_subject is not None and not est.needs_retrieval
    steps: list[PlanStep] = []
    if est.needs_retrieval:
        steps.append(PlanStep(kind="retrieval"))
    elif biography:  # look the person up in the local reference collection (no model call)
        steps.append(PlanStep(kind="retrieval", args={"collection": REFERENCE_COLLECTION,
                                                      "subject": est.biography_subject}))
    steps += [PlanStep(kind="tool", tool=t) for t in SUPPORTED_TOOLS if t in requested]
    steps.append(PlanStep(kind="model", tier=tier))
    if high_risk:
        steps.append(PlanStep(kind="verify"))
    elif biography:  # verified against the reference only; skipped (no call) when none matched
        steps.append(PlanStep(kind="verify", args={"against": "reference"}))
    # Same budget as any route of this level and length: on an easy route the draft and the
    # verification use both calls.
    budget = budget_for(est, answer_length, truncation_retry, token_policy)
    plan = Plan(steps=steps, budget=budget, answer_length=answer_length, truncation_retry=truncation_retry)
    if token_policy in ADAPTIVE_TOKEN_POLICIES:
        budget, allocation = first_call_allocation(est, budget, answer_length=answer_length, tier=tier,
                                                   verifies=any(s.kind == "verify" for s in steps),
                                                   token_policy=token_policy)
        plan = plan.model_copy(update={"budget": budget, "token_policy": token_policy, "first_call": allocation})
    if token_policy == "answer_scope" and answer_length == "auto" and est.answer_scope is not None:
        plan = plan.model_copy(update={"answer_scope": est.answer_scope})
    return plan
