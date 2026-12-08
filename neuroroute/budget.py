"""Per-request compute budget enforcement.

    from neuroroute.budget import BudgetExhausted, generate_within_budget, new_ledger
    ledger = new_ledger(plan.budget)
    result, cap = generate_within_budget(gw, ledger, "large", messages)

Every model call in a request goes through generate_within_budget: the
executor's primary call today, Day 4 verification and escalation next. One
ledger per request; it is never shared between requests.

Rules
  * A logical model call = one Gateway.generate invocation. HTTP retries inside
    the provider (GroqProvider retries 429/5xx) are part of that one call.
  * Before a call: at least one call and one output token must remain, else
    BudgetExhausted is raised and the gateway is NOT called.
  * max_tokens = min(per-call cap, request tokens remaining). Answer calls use
    max_tokens_per_call; verifier calls use max_tokens_per_verify_call when set; the
    planned first answer call (kind "first_call") uses max_tokens_first_call when set
    (EXPERIMENTAL adaptive first-call allocation), else max_tokens_per_call.
  * Every attempted call counts once, including failed ones.
  * Reserve, then reconcile: once the call is granted, it is counted and its
    whole cap is charged BEFORE the gateway is invoked. Only a successful
    result with a SUPPLIED, POSITIVE output-token count is reconciled to that
    count. Missing output usage (absent or null: listed in result.usage_missing)
    keeps the full reservation and adds nothing to reported usage; so does an
    explicit 0 (an answer cannot have cost zero output tokens) and an error
    result or the gateway raising: tokens may have been generated.
    output_tokens_reported only ever adds supplied non-negative integers, never a
    reservation. Budget charges are token accounting, separate from dollar
    estimates.
  * If the gateway raises, ModelCallError carries the cap that was sent, so the
    trace can show it, plus the model ID and that attempt's cost (unknown
    unless known to be zero); the original exception is its __cause__.
  * A call blocked before invocation (BudgetExhausted) adds no call, no charge,
    no cost and no model, and has no cap.
  * Exhaustion only blocks the NEXT call; a call may use the last token and
    still complete.
"""
from __future__ import annotations

from neuroroute.config import TierSpec
from neuroroute.models.gateway import Gateway, failed_call_cost
from neuroroute.schemas import BudgetLedger, ComputeBudget, Message, ModelResult, Tier


class BudgetExhausted(RuntimeError):
    """A model call was needed but the request budget does not allow it."""


class ModelCallError(RuntimeError):
    """The gateway raised during a granted call. The call and its reserved cap
    stay charged; `max_tokens` is the cap that was sent. `model`, `cost_usd` and
    `cost_unknown_reason` describe the attempt (see gateway.failed_call_cost). If
    the tier's model cannot be resolved, model is None and the cost is unknown
    (missing_usage): the call was still attempted."""

    def __init__(self, max_tokens: int, cause: BaseException, spec: TierSpec | None = None):
        self.max_tokens = max_tokens
        self.model = spec.model if spec is not None else None
        self.cost_usd, self.cost_unknown_reason = (
            failed_call_cost(spec) if spec is not None else (None, "missing_usage"))
        super().__init__(f"{type(cause).__name__}: {cause}")


def _spec_or_none(gw: Gateway, tier: Tier) -> TierSpec | None:
    try:
        return gw.spec(tier)
    except Exception:  # a gateway without a resolvable spec still gets its call recorded
        return None


def new_ledger(budget: ComputeBudget) -> BudgetLedger:
    return BudgetLedger(limits=budget.model_copy())


def per_call_cap(limits: ComputeBudget, kind: str = "model") -> int:
    """The output cap for one call of this kind: verifier calls use their own cap
    when the budget sets one; answer calls (and legacy budgets) use max_tokens_per_call."""
    if kind == "verify" and limits.max_tokens_per_verify_call is not None:
        return limits.max_tokens_per_verify_call
    if kind == "truncation_retry" and limits.max_tokens_per_truncation_retry is not None:
        return limits.max_tokens_per_truncation_retry  # EXPERIMENTAL same-model retry after a cut-off
    if kind == "first_call" and limits.max_tokens_first_call is not None:
        return limits.max_tokens_first_call  # EXPERIMENTAL adaptive first-call allocation
    return limits.max_tokens_per_call


def next_call_cap(ledger: BudgetLedger, kind: str = "model") -> int:
    """The max_tokens the next call of this kind would be sent (0 = it would be blocked)."""
    if blocked_reason(ledger, kind):
        return 0
    return min(per_call_cap(ledger.limits, kind), ledger.output_tokens_remaining)


def blocked_reason(ledger: BudgetLedger, kind: str = "model") -> str | None:
    lim = ledger.limits
    if ledger.model_calls_remaining <= 0:
        return f"model-call limit reached ({ledger.model_calls_used}/{lim.max_model_calls} calls used)"
    if ledger.output_tokens_remaining <= 0:
        return (f"output-token allowance exhausted "
                f"({ledger.output_tokens_charged}/{lim.max_output_tokens} tokens charged)")
    if per_call_cap(lim, kind) <= 0:
        return "per-call output-token cap is 0"
    return None


def generate_within_budget(
    gw: Gateway, ledger: BudgetLedger, tier: Tier, messages: list[Message] | str, *, kind: str = "model"
) -> tuple[ModelResult, int]:
    """One budgeted model call. Returns (result, max_tokens sent). kind is "model"
    (an answer attempt) or "verify" (a verifier call, which may have its own cap).
    Raises BudgetExhausted without calling the gateway if no budget remains,
    and ModelCallError (reservation kept) if the gateway raises."""
    reason = blocked_reason(ledger, kind)
    if reason:
        raise BudgetExhausted(reason)
    cap = min(per_call_cap(ledger.limits, kind), ledger.output_tokens_remaining)
    spec = _spec_or_none(gw, tier)  # resolved before the attempt, so a failure can name its model
    # Reserve before invoking: whatever happens next, this call and cap are spent.
    ledger.model_calls_used += 1
    ledger.output_tokens_charged += cap
    try:
        res = gw.generate(tier, messages, max_tokens=cap)
    except Exception as e:
        raise ModelCallError(cap, e, spec) from e
    reported = res.output_tokens
    supplied = "output_tokens" not in res.usage_missing  # a missing count is a placeholder 0
    usable = supplied and isinstance(reported, int) and not isinstance(reported, bool) and reported >= 0
    if usable:
        ledger.output_tokens_reported += reported
        if res.ok and reported > 0:  # reconcile reservation to measured usage
            ledger.output_tokens_charged += reported - cap
    return res, cap
