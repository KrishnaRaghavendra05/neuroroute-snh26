"""Shared types for requests, results, and traces."""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, model_validator

Tier = Literal["small", "medium", "large"]
TIERS: tuple[Tier, ...] = ("small", "medium", "large")
# Why a call's cost estimate is unknown (cost_usd None): the model has no
# configured rates (missing_rates), or the provider did not supply all token
# counts needed to estimate the call's cost (missing_usage: partial usage, or
# none at all, e.g. a timeout).
CostUnknown = Literal["missing_rates", "missing_usage"]
# A token count the provider did not supply (absent or null). Its numeric field
# then holds 0 as a placeholder, which is NOT an explicit zero.
UsageField = Literal["input_tokens", "output_tokens"]


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ModelResult(BaseModel):
    """One model call: what came back and what it cost."""

    tier: Tier
    model: str
    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    usage_missing: list[UsageField] = Field(default_factory=list)  # counts not supplied (0 = placeholder)
    # Estimate from configured rates. None = unknown, never $0; cost_unknown_reason
    # says why (missing_rates or missing_usage).
    cost_usd: float | None = 0.0
    cost_unknown_reason: CostUnknown | None = None
    # Provider's stop reason when reported ("stop", "length" = hit max_tokens, ...); None = not reported.
    finish_reason: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


Level = Literal["easy", "medium", "hard"]


class Estimate(BaseModel):
    """Day 2: complexity estimator output.

    level/difficulty, risk, and capability hints are independent axes.
    """

    difficulty: float = Field(ge=0.0, le=1.0)
    risk: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_retrieval: bool = False
    needs_tools: list[str] = Field(default_factory=list)
    rationale: str = ""
    level: Level | None = None
    reasons: list[str] = Field(default_factory=list)
    # The words that ask for a long-form answer (an explanation, a story or a walkthrough),
    # e.g. "why"; None = no such request. Sizes the Auto answer allowance only: it never
    # changes difficulty, tier or tools.
    long_form: str | None = None
    # The person a biography lookup asks about ("Who is Ali Hazelwood?" -> "Ali Hazelwood"),
    # as written; None = not a biography lookup. Adds a reference lookup and a source-backed
    # verify step (router); never changes difficulty, tier or tools.
    biography_subject: str | None = None


# Requested answer length (POST /ask answer_length). router.answer_cap owns what each means.
AnswerLength = Literal["brief", "auto", "detailed"]


class PlanStep(BaseModel):
    """Day 3: one node in the execution graph."""

    kind: Literal["model", "retrieval", "tool", "verify"]
    tier: Tier | None = None
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)


class ComputeBudget(BaseModel):
    """Per-request allocation made by the router before execution.

    A model call = one logical Gateway.generate invocation (provider-internal
    HTTP retries are part of that one call)."""

    max_model_calls: int = Field(ge=0)
    max_tokens_per_call: int = Field(ge=0)         # answer calls (primary and regenerations)
    max_output_tokens: int = Field(ge=0)   # whole request
    # Verifier calls' cap when it differs from the answer cap (an answer-length choice
    # never shrinks or grows the verifier's allowance); None = same as max_tokens_per_call.
    max_tokens_per_verify_call: int | None = Field(default=None, ge=0)
    # EXPERIMENTAL (truncation_retry="same_model_larger_cap"): cap for the one same-model
    # retry after a first answer cut off at its cap; None = no such retry is budgeted.
    max_tokens_per_truncation_retry: int | None = Field(default=None, ge=0)


# What happens after a first answer the provider cut off at its cap (finish_reason "length").
#   escalate               (default) the usual escalation: next stronger model, same per-call cap
#   same_model_larger_cap  EXPERIMENTAL: one retry on the same model with a larger cap
TruncationRetry = Literal["escalate", "same_model_larger_cap"]

# Which model drafts an eligible Auto medium route (neuroroute.drafter owns the rule).
#   medium          (default) the routed medium tier
#   price_dominant  EXPERIMENTAL: a stronger configured tier priced at or below medium on both
#                   rates with a lower worst-case output cost for the request
MediumDrafter = Literal["medium", "price_dominant"]


class Plan(BaseModel):
    steps: list[PlanStep]
    budget_ms: float | None = None     # unused: live latency not yet measured
    budget_usd: float | None = None    # unused: live prices not yet verified
    budget: ComputeBudget | None = None  # None = legacy plan, no enforcement
    answer_length: AnswerLength | None = None  # the length the budget was sized for; None = legacy plan
    truncation_retry: TruncationRetry | None = None  # None = legacy plan (escalate)
    medium_drafter: MediumDrafter | None = None  # None = legacy plan (medium drafts)


class Passage(BaseModel):
    """Retrieval evidence: text plus where it came from."""

    source: str
    text: str
    urls: list[str] = Field(default_factory=list)  # authoritative pages behind a reference passage


class ToolResult(BaseModel):
    """Tool handler outcome. not_applicable = nothing to compute, not an error."""

    status: Literal["ok", "not_applicable", "error"]
    output: str = ""
    detail: str = ""


StepStatus = Literal["ok", "not_applicable", "failed", "pending", "skipped", "budget_exhausted"]
TraceStatus = Literal["complete", "failed", "awaiting_verification", "budget_exhausted", "needs_escalation"]
Verdict = Literal["supported", "contradicted", "insufficient_evidence"]
# Why a request reached its terminal outcome (Day 5). Every trace returned by
# execute() has one; None only on traces written before automatic escalation.
StopCode = Literal[
    "accepted",                  # complete: the latest draft passed the confidence check
    "no_stronger_model",         # needs_escalation: rejected, no higher tier with an unused model ID
    "budget_exhausted",          # a needed call (primary, verify or regeneration) was blocked
    "step_failed",               # retrieval/tool/provider/verifier failure or malformed verdict
    "check_failed",              # the confidence check itself raised
    "verification_unavailable",  # awaiting_verification: no distinct verifier model
    "answer_withheld",           # check withheld the draft for another recorded cause
    "released_unchecked",        # benchmark baseline only (executor.execute_unchecked): single
                                 # attempt released with no confidence check; never from /ask
]


class ConfidenceAssessment(BaseModel):
    """Day 4 confidence check of a draft. score is a heuristic evidence score
    (0.5 = draft with no independent evidence either way), NOT a probability."""

    score: float = Field(ge=0.0, le=1.0)
    threshold: float
    decision: Literal["accept", "escalate", "withhold"]
    reasons: list[str] = Field(default_factory=list)
    verifier_verdict: Verdict | None = None
    verifier_model: str | None = None


class BudgetLedger(BaseModel):
    """Request-local budget: the allocation and what has been charged against it.

    output_tokens_reported = what the provider said it generated (measured; only
    supplied counts are added).
    output_tokens_charged  = what counts against the allowance: the reported
    count for a successful call that supplied a positive output-token count,
    otherwise the whole cap reserved for that call (failed call, gateway error,
    missing output count, or an explicit 0). The trace tells a missing output
    count (listed in the step's usage_missing) apart from an explicit 0; the
    budget conservatively keeps the reservation in both cases."""

    limits: ComputeBudget
    model_calls_used: int = 0
    output_tokens_charged: int = 0
    output_tokens_reported: int = 0

    @computed_field
    @property
    def model_calls_remaining(self) -> int:
        return max(0, self.limits.max_model_calls - self.model_calls_used)

    @computed_field
    @property
    def output_tokens_remaining(self) -> int:
        return max(0, self.limits.max_output_tokens - self.output_tokens_charged)


class TraceStep(BaseModel):
    """One planned step. ok/not_applicable/failed = attempted;
    pending = waiting on an unavailable stage; skipped = never attempted."""

    step: PlanStep
    started_at: float | None = None   # wall-clock start; None if never attempted
    latency_ms: float = 0.0           # monotonic elapsed time
    cost_usd: float | None = 0.0      # estimate from configured rates; None = unknown (see reason)
    cost_unknown_reason: CostUnknown | None = None  # missing_rates | missing_usage when cost_usd is None
    output: str = ""
    error: str | None = None
    status: StepStatus = "ok"
    source: str | None = None         # retrieval source id
    source_urls: list[str] = Field(default_factory=list)  # reference lookups: the pages the passage cites
    model: str | None = None          # model id actually called
    input_tokens: int = 0
    output_tokens: int = 0            # provider-reported, never the reserved cap
    usage_missing: list[UsageField] = Field(default_factory=list)  # counts the provider did not supply
    max_tokens: int | None = None     # output cap actually sent with this call
    # Provider's stop reason for this call when reported; "length" = cut off at max_tokens.
    # None = not reported (fixtures, older providers, traces written before this field).
    finish_reason: str | None = None
    verdict: Verdict | None = None    # verify steps: parsed verifier verdict
    # Day 5 escalation. attempt links a model step to its verify step and
    # assessment: 0 = planned primary, 1+ = regeneration after a rejection.
    attempt: int | None = None        # None on retrieval/tool steps and legacy traces
    assessment: ConfidenceAssessment | None = None  # model steps: check of THIS draft
    trigger: str | None = None        # regeneration steps: which rejection caused it

    @model_validator(mode="before")
    @classmethod
    def _legacy_status(cls, data: Any) -> Any:
        # Pre-status traces: a step that carries an error failed. An explicit
        # status is never overridden; error-free legacy steps stay "ok".
        if isinstance(data, dict) and "status" not in data and data.get("error"):
            data = {**data, "status": "failed"}
        return data


class Trace(BaseModel):
    """Full record of one request through the pipeline."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = Field(default_factory=time.time)
    query: str
    estimate: Estimate | None = None
    plan: Plan | None = None
    steps: list[TraceStep] = Field(default_factory=list)
    confidence: float | None = None
    escalations: int = 0              # regeneration calls actually attempted (incl. failed ones)
    answer: str = ""                  # final answer; empty unless status=complete
    status: TraceStatus | None = None
    draft: str = ""                   # latest draft held back (not released as the answer)
    budget: BudgetLedger | None = None  # allocation + usage; None for unbudgeted plans
    stop_reason: str | None = None      # why execution stopped without an answer
    stop_code: StopCode | None = None   # machine-readable terminal outcome
    # Check of the latest assessed draft: the accepted one on complete, else the
    # last completed rejection. Per-attempt checks live on the model steps.
    assessment: ConfidenceAssessment | None = None

    # Serialized with the trace so the dashboard reads them directly. Each
    # step's latency/cost is counted once; pending/skipped steps add 0.
    @computed_field
    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.steps)

    @computed_field
    @property
    def total_cost_usd(self) -> float | None:
        """Estimate from configured per-token rates (config.py), not a bill.
        None = incomplete: some call's cost is unknown (see unpriced_models and
        usage_unavailable_models)."""
        if any(s.cost_usd is None for s in self.steps):
            return None
        return sum(s.cost_usd for s in self.steps)

    @computed_field
    @property
    def priced_cost_usd(self) -> float:
        """Known-cost subtotal: estimated charges of calls whose cost is known.
        Equals total_cost_usd when complete."""
        return sum((s.cost_usd for s in self.steps if s.cost_usd is not None), 0.0)

    @computed_field
    @property
    def unpriced_models(self) -> list[str]:
        """Models called with no configured rates (cost unknown: missing_rates)."""
        return sorted({s.model or "unknown" for s in self.steps
                       if s.cost_usd is None and s.cost_unknown_reason != "missing_usage"})

    @computed_field
    @property
    def usage_unavailable_models(self) -> list[str]:
        """Models whose provider did not supply all token counts needed to estimate
        a call's cost (partial usage, or none, e.g. a timeout): cost unknown,
        missing_usage. Their rates are still known."""
        return sorted({s.model or "unknown" for s in self.steps
                       if s.cost_usd is None and s.cost_unknown_reason == "missing_usage"})
