"""Shared types for requests, results, and traces."""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, model_serializer, model_validator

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


def _drop_unset(data: dict, keys: tuple[str, ...]) -> dict:
    """Experimental fields left unset are omitted, so default-policy plans and budgets serialize
    exactly as they did before those fields existed (older readers and saved traces match)."""
    return {k: v for k, v in data.items() if not (k in keys and v is None)}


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
    reasoning_tokens: int | None = None   # provider-reported hidden reasoning tokens (count only), if reported
    error: str | None = None
    provider_error: ProviderFailure | None = None  # sanitized diagnostics when the provider call failed

    @property
    def ok(self) -> bool:
        return self.error is None


Level = Literal["easy", "medium", "hard"]


class QuerySignals(BaseModel):
    """Typed counts the estimator measured on the query text (no inference). Read by routing
    policies instead of the human-readable reasons. Every field has a neutral default, so an
    estimate built by hand or saved before these signals existed stays valid."""

    quantities: int = Field(default=0, ge=0)     # real quantities (dates, times, labels and years removed)
    arithmetic_expression: str | None = None     # first explicit expression found ("9999 * 12"), if any
    bare_arithmetic: bool = False                # the request is only an expression (+ "what is"/"compute")
    range_count: bool = False                    # counts integers in a range by divisibility or a digit
    dependent_steps: int = Field(default=0, ge=0)  # "then", "after that", "using the result", ... (capped)
    comparisons: int = Field(default=0, ge=0)    # "cheaper", "largest", "more than", ... (capped)
    constraints: int = Field(default=0, ge=0)    # "at least", "exactly", "under $50", ... (capped)
    computed_amount_cue: bool = False            # asks for a computed amount ("how many", "total", ...)
    questions: int = Field(default=0, ge=0)      # question marks
    words: int = Field(default=0, ge=0)


ClarificationCode = Literal["unresolved_reference", "missing_attachment", "ambiguous_calculation", "ambiguous_entity",
                            "ambiguous_reference", "incompatible_comparison"]


class Clarification(BaseModel):
    """A request that cannot be answered as written: what to ask the user, and why (recorded in the trace).
    Decided deterministically (neuroroute.clarify, or the calculator's "ambiguous" result); never by a model."""

    question: str                 # the concise, specific question shown to the user
    reason: str                   # why the request cannot be answered as written
    code: ClarificationCode


# What kind of knowledge an answer depends on (neuroroute.knowledge owns the rules). Separate from
# reasoning difficulty (level), safety risk (risk) and answer uncertainty: an easy question can need
# strong factual evidence ("Which element has the symbol Fe?").
KnowledgeKind = Literal[
    "computable",            # determined by arithmetic or a deterministic conversion of stated values
    "supplied_context",      # answerable from material in the request (puzzle facts, code, a document, an attachment)
    "stable_fact",           # general factual recall that does not change (capitals, largest, how many legs)
    "named_entity",          # facts about a specific person, work or organisation
    "historical",            # dates and events of the past
    "scientific_technical",  # scientific, mathematical-definition or technical facts
    "time_sensitive",        # the answer can change over time ("current", "latest")
    "ambiguous_factual",     # a factual request that does not say which entity is meant
    "external_evidence",     # needs live or private data the system cannot see (weather, a stock price, a URL)
    "open_ended",            # explanations, opinions, advice and creative requests
]
# How the reliable profile would back an answer of this kind.
EvidenceRoute = Literal["none", "tool", "supplied_context", "trusted_reference", "cross_check", "clarification",
                        "unavailable"]
ReferenceDomain = Literal["elements", "units"]
Uncertainty = Literal["low", "moderate", "high"]


class KnowledgePart(BaseModel):
    """One requested part of a compound question and the deterministic evidence that answers it, if any."""

    text: str
    evidence: Literal["trusted_reference", "calculator", "comparison"] | None = None  # a local answer for this part
    needs_evidence: bool = False   # a factual part: under the reliable profile its claims need evidence
    clarification: str | None = None  # a comparison that cannot be made as asked (e.g. "hotter" for a mass)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("clarification",))


class KnowledgeAssessment(BaseModel):
    """Typed knowledge-dependency assessment (deterministic, local; recorded in the trace).
    Descriptive under the standard and optimized profiles; the reliable profile acts on it."""

    kind: KnowledgeKind
    secondary: list[KnowledgeKind] = Field(default_factory=list)   # other kinds the question also touches
    evidence_required: bool = False      # would the reliable profile want evidence beyond the model's word?
    evidence_route: EvidenceRoute = "none"
    reference_domain: ReferenceDomain | None = None   # a trusted local collection that may answer it
    uncertainty: Uncertainty = "low"     # how likely the answer is to be unsettled before any draft exists
    signals: list[str] = Field(default_factory=list)  # the rule hits behind the classification
    reason: str = ""                     # one-line routing reason
    clarification_question: str | None = None  # ambiguous_factual only: what to ask
    # A question with more than one requested part (neuroroute.parts); None = one part (the usual case).
    parts: list[KnowledgePart] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("parts",))


# How much answer a question asks for (neuroroute.answer_scope owns the rule and the caps).
AnswerScopeKind = Literal["simple_fact", "short_explanation", "enumeration", "overview", "multi_part", "comparison",
                          "detailed_explanation", "complex_reasoning"]


class AnswerScope(BaseModel):
    """The answer scope of one question and the Auto answer cap it asks for. Read only by the experimental
    token policy "answer_scope"; recorded on every estimate."""

    scope: AnswerScopeKind
    cap: int = Field(ge=1)
    cues: list[str] = Field(default_factory=list)   # "enumeration: who all", "comparison: compare", ...
    explanation: str = ""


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
    # Typed measurements behind level/tools (estimator.estimate fills them); None = an estimate
    # built without them (older traces, hand-made test estimates): policies then keep the route cap.
    signals: QuerySignals | None = None
    # Set when the question cannot be answered as written (a pronoun with nothing to refer to, an image or
    # recording that is mentioned but not attached). The executor then asks instead of calling any model.
    # None = answerable as written (and on every estimate made before this field existed).
    clarification: Clarification | None = None
    # Knowledge dependency (neuroroute.knowledge). None on estimates made before it existed.
    knowledge: KnowledgeAssessment | None = None
    # Answer scope (neuroroute.answer_scope). None on estimates made before it existed.
    answer_scope: AnswerScope | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("knowledge", "answer_scope"))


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
    # EXPERIMENTAL (token_policy="adaptive_first_call"): cap for the FIRST answer attempt only;
    # None = the first attempt uses max_tokens_per_call like every other answer call.
    max_tokens_first_call: int | None = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("max_tokens_first_call",))


# What happens after a first answer the provider cut off at its cap (finish_reason "length").
#   escalate               (default) the usual escalation: next stronger model, same per-call cap
#   same_model_larger_cap  EXPERIMENTAL: one retry on the same model with a larger cap
TruncationRetry = Literal["escalate", "same_model_larger_cap"]

# Opt-in factual reliability policy (neuroroute.reliability owns the rules; NR_FACT_POLICY).
#   off             (default) unchanged behaviour; answers still carry an evidence label
#   bounded_checks  EXPERIMENTAL: ask which person is meant when a name matches several references;
#                   cross-check a biography with no reference, or arithmetic the calculator could not
#                   read, with the cheapest different model when the request budget still allows a call;
#                   caveat time-sensitive facts; withhold drafts that say they are unsure or give
#                   conflicting answers. Model agreement is reported as a cross-check, never as proof.
#   knowledge_checks EXPERIMENTAL: everything bounded_checks does, plus the knowledge-dependency
#                   assessment: trusted local references (chemical elements, unit conversions) as
#                   evidence, one independent answer from a different model for other knowledge-
#                   dependent questions (the draft is not shown to it), conflicting conclusions
#                   withheld, and a deterministic clarification for an ambiguous factual request.
# knowledge_checks_scoped: EXPERIMENTAL knowledge_checks + list-aware independent checks for enumeration questions,
#   an independent check deferred past a cut-off draft, and a larger same-model retry for answer-scope drafts
FactPolicy = Literal["off", "bounded_checks", "knowledge_checks", "knowledge_checks_scoped"]

# Whether a request that a trusted deterministic tool fully solves still calls a model.
#   model          (default) the model writes every answer; tools are evidence for the check
#   deterministic  EXPERIMENTAL: a fully parsed, validated calculator result or an exact trusted
#                  reference lookup is returned directly with zero model calls (never for high-risk,
#                  ambiguous, multi-part or explanation requests)
CompletionPolicy = Literal["model", "deterministic"]

# What backs a checked draft (ConfidenceAssessment.evidence). Descriptive only: it never changes a decision.
#   tool_evidence               a deterministic tool result (calculator, pixel count, RMS) matches the draft
#   retrieved_evidence          the draft cites a retrieved source, or a reference check supports it
#   model_cross_check           another model agreed (verifier "supported"); agreement is not proof
#   unverified_model_knowledge  released on the model's own knowledge, nothing checked it
#   insufficient_information    not accepted: rejected, withheld, contradicted or unsettled
#   partial_evidence            compound question: deterministic evidence backs some parts; the others are
#                               open-ended or were cross-checked by another model (never a source for them)
EvidenceLabel = Literal["tool_evidence", "retrieved_evidence", "model_cross_check", "partial_evidence",
                        "unverified_model_knowledge", "insufficient_information"]

# Which model drafts an eligible Auto medium route (neuroroute.drafter owns the rule).
#   medium          (default) the routed medium tier
#   price_dominant  EXPERIMENTAL: a stronger configured tier priced at or below medium on both
#                   rates with a lower worst-case output cost for the request
MediumDrafter = Literal["medium", "price_dominant"]

# How the first answer call's output cap is chosen (router.first_call_allocation owns the rule).
#   route_cap            (default) every answer call uses the route's per-call cap
#   adaptive_first_call  EXPERIMENTAL: the first call's cap follows the query's measured workload
# knowledge_adaptive: EXPERIMENTAL, adaptive_first_call plus the knowledge assessment (router.first_call_workload)
# answer_scope: EXPERIMENTAL, adaptive_first_call plus Auto answer caps sized by the question's answer scope
#   (estimate.answer_scope: a list, an overview or a comparison gets more room than a single fact)
TokenPolicy = Literal["route_cap", "adaptive_first_call", "knowledge_adaptive", "answer_scope"]
# direct: route cap kept; multi_step: larger first cap; complex: the route's whole allowance on
# the first call; not_applied: the policy left the budget alone (reason in the explanation).
# mixed_evidence (knowledge_adaptive only): a compound question where a trusted record answers one part and
# the model must supply another; the first call gets the multi-step allowance.
FirstCallWorkload = Literal["direct", "multi_step", "complex", "mixed_evidence", "not_applied"]


class FirstCallAllocation(BaseModel):
    """What the adaptive first-call policy decided for one plan, and why (shown in the trace)."""

    policy: TokenPolicy
    workload: FirstCallWorkload
    first_call_cap: int              # cap the first answer call is allowed
    route_cap: int                   # the route's own per-call cap (regenerations keep it)
    max_output_tokens: int           # request total after the allocation
    route_max_output_tokens: int     # request total the route had before it
    triggers: list[str] = Field(default_factory=list)  # typed signals that set the workload
    explanation: str = ""


class Plan(BaseModel):
    steps: list[PlanStep]
    budget_ms: float | None = None     # unused: live latency not yet measured
    budget_usd: float | None = None    # unused: live prices not yet verified
    budget: ComputeBudget | None = None  # None = legacy plan, no enforcement
    answer_length: AnswerLength | None = None  # the length the budget was sized for; None = legacy plan
    truncation_retry: TruncationRetry | None = None  # None = legacy plan (escalate)
    medium_drafter: MediumDrafter | None = None  # None = legacy plan (medium drafts)
    token_policy: TokenPolicy | None = None  # None = legacy plan (route cap)
    first_call: FirstCallAllocation | None = None  # set when token_policy is adaptive_first_call
    fact_policy: FactPolicy | None = None  # set only when NR_FACT_POLICY is not "off" (None = off)
    completion_policy: CompletionPolicy | None = None  # set only when not "model" (None = model)
    # knowledge_checks: the planned independent-answer check for a knowledge-dependent question (its
    # call is in the budget); None = no such check planned.
    knowledge_check: Literal["independent_answer"] | None = None
    # token_policy="answer_scope": the scope that sized the Auto answer calls, and the cap applied (None otherwise)
    answer_scope: AnswerScope | None = None
    # EXPERIMENTAL knowledge_checks_scoped: why the independent check's allowance differs from the usual one
    # (None = the usual allowance)
    verify_cap_reason: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("token_policy", "first_call", "fact_policy", "completion_policy",
                                           "knowledge_check", "answer_scope", "verify_cap_reason"))


class Passage(BaseModel):
    """Retrieval evidence: text plus where it came from."""

    source: str
    text: str
    urls: list[str] = Field(default_factory=list)  # authoritative pages behind a reference passage


CalcErrorKind = Literal["malformed_expression", "missing_evidence", "unsupported_calculation", "ambiguous"]


class ReferenceEvidence(BaseModel):
    """A trusted local reference result (neuroroute.tools.facts): what it settles and where it comes from."""

    collection: ReferenceDomain
    record_id: str                      # e.g. "elements.json#26", "units.json#mile->kilometer"
    question: str                       # what was looked up, e.g. "element with symbol Fe"
    answer: str                         # display answer, e.g. "Iron (symbol Fe, atomic number 26)"
    answer_kind: Literal["entity", "number"]
    expected_terms: list[str] = Field(default_factory=list)  # entity answers: names that confirm it
    other_terms: list[str] = Field(default_factory=list)     # entity answers: names that would contradict it
    value: str | None = None            # number answers: the displayed decimal text (rounded when not exact)
    exact: bool = True                  # number answers: False when the display or a source factor is rounded
    # unit answers: the converted amount as an exact fraction of the source factors ("50000000000/22679618.5"
    # never: "p/q" integers). Comparisons use THIS, never the rounded display text.
    exact_value: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("exact_value",))
    unit: str | None = None
    complete: bool = True               # the reference fully determines the requested answer
    assumptions: list[str] = Field(default_factory=list)  # e.g. "gallon read as the U.S. gallon"
    source_name: str = ""
    source_urls: list[str] = Field(default_factory=list)
    retrieved: str = ""                 # retrieval date of the bundled data


class MediaMeasurement(BaseModel):
    """Structured result of an offline media tool (vision_red_blue / audio_half_levels), recorded with the tool
    step so a reader never has to parse the evidence text. Numbers only: never pixel or sample data.

    image_red_blue: width, height, red, blue, other, transparent (whole-pixel counts; their sum is
    width x height); coverage percentages use `visible` (= red + blue + other) as the denominator.
    audio_half_rms: sample_rate, frames, frames_per_half (= frames // 2), middle_omitted (frames odd),
    first_energy / second_energy (exact integer sums of squared samples), first_rms / second_rms."""

    kind: Literal["image_red_blue", "audio_half_rms"]
    result: str                          # image: red|blue|tie|none; audio: first|second|equal|silent
    # image
    width: int | None = None
    height: int | None = None
    red: int | None = None
    blue: int | None = None
    other: int | None = None
    transparent: int | None = None
    # audio
    sample_rate: int | None = None
    frames: int | None = None
    frames_per_half: int | None = None
    middle_omitted: bool | None = None
    first_energy: int | None = None
    second_energy: int | None = None
    first_rms: float | None = None
    second_rms: float | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}

    @property
    def visible(self) -> int | None:
        if None in (self.red, self.blue, self.other):
            return None
        return self.red + self.blue + self.other


class ToolResult(BaseModel):
    """Tool handler outcome. not_applicable = nothing to compute, not an error."""

    status: Literal["ok", "not_applicable", "error"]
    output: str = ""
    detail: str = ""
    # Why an error is an error (None on ok/not_applicable and for handlers that predate it):
    #   malformed_expression    an explicit expression the grammar cannot read (strict: the request fails)
    #   missing_evidence        a required rate/fact must come from evidence and none matched (strict)
    #   unsupported_calculation well-formed language the calculator does not handle (the model answers,
    #                           labelled as not calculator-verified)
    #   ambiguous               the question leaves something essential open (a clarification is asked)
    error_kind: CalcErrorKind | None = None
    # error_kind "ambiguous" only: the question to ask the user ("What does one apple cost?")
    clarification: str = ""
    # Trusted reference lookups only: the structured, source-linked result.
    evidence: ReferenceEvidence | None = None
    # Offline media tools only: the structured measurement behind `output` (same numbers, never media data).
    measurement: MediaMeasurement | None = None


# Provider failure classes (neuroroute.models.provider_errors owns the rules).
ProviderErrorCategory = Literal["auth_permission", "invalid_parameters", "unsupported_model", "rate_limit",
                                "temporary", "timeout", "content_refusal", "model_tool_call", "unknown"]


class ProviderFailure(BaseModel):
    """Sanitized diagnostics for one failed provider call. Never holds credentials, headers, the prompt
    or model reasoning; the message is the provider's own error text, length-limited and scrubbed."""

    category: ProviderErrorCategory
    http_status: int | None = None
    error_type: str | None = None
    error_code: str | None = None
    message: str = ""
    request_id: str | None = None
    model: str | None = None
    max_tokens: int | None = None
    recoverable: bool = False           # True only when a bounded fallback may route around it


StepStatus = Literal["ok", "not_applicable", "failed", "pending", "skipped", "budget_exhausted"]
TraceStatus = Literal["complete", "failed", "awaiting_verification", "budget_exhausted", "needs_escalation",
                      "needs_clarification"]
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
    "needs_clarification",       # needs_clarification: the question cannot be answered as written; a
                                 # clarification question is returned instead (Trace.clarification)
    "released_unchecked",        # benchmark baseline only (executor.execute_unchecked): single
                                 # attempt released with no confidence check; never from /ask
]


PartStatus = Literal[
    "supported",     # deterministic evidence for this part, and the draft gives the same answer
    "contradicted",  # deterministic evidence for this part, and the draft gives a different answer
    "unsupported",   # deterministic evidence for this part, but the draft does not give its answer
    "addressed",     # no deterministic evidence: the draft answers it (checked further if factual)
    "missing",       # the draft does not answer this part
]


class PartCoverage(BaseModel):
    part: str
    evidence: str | None = None          # the record or tool result that answers this part, if any
    needs_evidence: bool = False
    status: PartStatus
    check: str | None = None             # factual part with no deterministic evidence: the independent check outcome
    detail: str = ""


class EvidenceCoverage(BaseModel):
    """Evidence coverage of one draft: which requested parts it answers and what backs each. A trusted record
    that answers one part never validates another part, or a claim nobody asked for."""

    compound: bool                       # more than one requested part
    parts: list[PartCoverage] = Field(default_factory=list)
    unrequested: list[str] = Field(default_factory=list)  # claims (names, numbers) no part asked for or backs
    complete: bool = False               # every part answered and backed as its kind requires; nothing extra


class ConfidenceAssessment(BaseModel):
    """Day 4 confidence check of a draft. score is a heuristic evidence score
    (0.5 = draft with no independent evidence either way), NOT a probability."""

    score: float = Field(ge=0.0, le=1.0)
    threshold: float
    decision: Literal["accept", "escalate", "withhold"]
    reasons: list[str] = Field(default_factory=list)
    verifier_verdict: Verdict | None = None
    verifier_model: str | None = None
    evidence: EvidenceLabel | None = None  # None on assessments written before labels existed
    # NR_FACT_POLICY=knowledge_checks: which requested parts the draft answers and what backs each (None
    # when not assessed: other policies, or a single-part question with no trusted record behind it).
    coverage: EvidenceCoverage | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("coverage",))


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
    # Provider-reported hidden reasoning tokens of this call (included in output_tokens); None = not reported.
    # Only the count is recorded: reasoning text is never stored.
    reasoning_tokens: int | None = None
    verdict: Verdict | None = None    # verify steps: parsed verifier verdict
    # Day 5 escalation. attempt links a model step to its verify step and
    # assessment: 0 = planned primary, 1+ = regeneration after a rejection.
    attempt: int | None = None        # None on retrieval/tool steps and legacy traces
    assessment: ConfidenceAssessment | None = None  # model steps: check of THIS draft
    trigger: str | None = None        # regeneration steps: which rejection caused it
    evidence: ReferenceEvidence | None = None      # trusted reference steps: the source-linked result
    measurement: MediaMeasurement | None = None    # vision/audio tool steps: the structured measurement
    provider_error: ProviderFailure | None = None  # failed model/verify calls: sanitized diagnostics
    # Knowledge check steps that could not complete: why (a KnowledgeCheckOutcome failure value).
    check_outcome: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("evidence", "measurement", "provider_error", "check_outcome",
                                           "reasoning_tokens"))

    @model_validator(mode="before")
    @classmethod
    def _legacy_status(cls, data: Any) -> Any:
        # Pre-status traces: a step that carries an error failed. An explicit
        # status is never overridden; error-free legacy steps stay "ok".
        if isinstance(data, dict) and "status" not in data and data.get("error"):
            data = {**data, "status": "failed"}
        return data


class DeterministicCompletion(BaseModel):
    """How a zero-model-call answer was produced and validated (completion_policy="deterministic")."""

    source: Literal["calculator", "trusted_reference", "vision_red_blue", "audio_half_levels"]
    detail: str                          # e.g. "arithmetic", "range count", "money", "elements", "units",
                                         # "red vs blue coverage", "louder half"
    answer: str
    evidence: str                        # the tool output or reference record the answer is taken from
    validation: list[str] = Field(default_factory=list)   # independent checks that passed
    source_urls: list[str] = Field(default_factory=list)
    measurement: MediaMeasurement | None = None   # media completions: the measurement the answer states
    # Measured local time of the completion decision and its validation checks (ms); None = not measured.
    local_ms: float | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("measurement", "local_ms"))


KnowledgeCheckOutcome = Literal[
    # comparison of the draft with the independent answer (neuroroute.factcheck.compare)
    "agree", "conflict", "unsupported", "inconclusive",
    # the direct answer agrees, but the draft asserts more than the independent answer establishes
    "unverified_detail",
    # the independent check could not complete (each withholds a draft that needed it)
    "timeout", "provider_error", "malformed", "truncated", "no_verifier", "duplicate_model", "budget_exhausted",
    "not_run",
    # trusted evidence (a source-linked record or retrieved source) backed the answer instead
    "trusted_evidence",
    # compound question: the draft leaves a part unanswered, contradicts a part's evidence, or adds claims
    "incomplete",
]


class KnowledgeVerification(BaseModel):
    """NR_FACT_POLICY=knowledge_checks: the verification a knowledge-dependent answer required, what happened,
    and why the draft was withheld (None when released). Agreement between models is never a source."""

    required: bool                      # True: the plan required an independent check unless a source backed it
    method: Literal["independent_answer", "trusted_reference", "retrieved_source"]
    outcome: KnowledgeCheckOutcome
    detail: str
    released: bool
    stop_reason: str | None = None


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
    # status needs_clarification only: what to ask the user and why. Unanswered (never an answer).
    clarification: Clarification | None = None
    # Set when the answer came from a deterministic tool with zero model calls (completion_policy).
    completion: DeterministicCompletion | None = None
    # completion_policy="deterministic" only: why the answer was NOT completed without a model (None otherwise).
    completion_note: str | None = None
    # NR_FACT_POLICY=knowledge_checks only: the required verification and its outcome (None otherwise).
    knowledge_verification: KnowledgeVerification | None = None

    # Serialized with the trace so the dashboard reads them directly. Each
    # step's latency/cost is counted once; pending/skipped steps add 0.
    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return _drop_unset(handler(self), ("completion", "completion_note", "knowledge_verification"))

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


ModelResult.model_rebuild()  # provider_error refers to ProviderFailure, defined after ModelResult
