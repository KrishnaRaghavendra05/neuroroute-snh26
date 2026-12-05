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
from neuroroute.schemas import AnswerLength, ComputeBudget, Estimate, Level, Plan, PlanStep, Tier, TruncationRetry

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


def answer_cap(est: Estimate, answer_length: AnswerLength, level_cap: int) -> int:
    """Output cap for every answer attempt (the first one and any regeneration)."""
    if answer_length == "brief":
        return BRIEF_CAP
    if answer_length == "detailed":
        return DETAILED_CAP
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
               truncation_retry: TruncationRetry = DEFAULT_TRUNCATION_RETRY) -> ComputeBudget:
    return with_truncation_retry(_length_budget(est, answer_length), answer_length, truncation_retry)


def _length_budget(est: Estimate, answer_length: AnswerLength) -> ComputeBudget:
    key = RISK_BUDGET if est.risk >= RISK_VERIFY_THRESHOLD else level_of(est)
    base = BUDGETS[key].model_copy()
    cap = answer_cap(est, answer_length, base.max_tokens_per_call)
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
          truncation_retry: TruncationRetry = DEFAULT_TRUNCATION_RETRY) -> Plan:
    """Build the ordered plan for one estimate, requested answer length and truncation-retry
    policy (default: the original escalation). Raises UnsupportedToolError."""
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
    return Plan(steps=steps, budget=budget_for(est, answer_length, truncation_retry), answer_length=answer_length,
                truncation_retry=truncation_retry)
