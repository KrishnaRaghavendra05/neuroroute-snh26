"""EXPERIMENTAL, opt-in: price-based drafter for Auto medium routes.

    from neuroroute.drafter import apply_medium_drafter
    plan = apply_medium_drafter(route(est, ...), policy, gw.spec)

The router stays price-free. This step runs after route(), where the gateway's resolved
tier prices are known, and it is the single rule shared by POST /ask and the benchmark's
adaptive arm (NR_MEDIUM_DRAFTER selects the policy in both).

Policies:
  medium          (default) the routed plan is executed as is.
  price_dominant  an ELIGIBLE plan drafts on a stronger configured tier when that tier's model
                  is priced on both rates, neither rate exceeds the medium model's, and its
                  worst-case output cost for this request (price_out x budget.max_output_tokens)
                  is lower. The cheapest such tier wins; a tie, an unpriced medium model or an
                  unpriced stronger model keeps medium.

Eligible: answer_length "auto", a compute budget, exactly one model step and it is on the
medium tier, and no verify step (high-risk routes and biography reference checks keep their
plan). Only the model step's tier changes: retrieval, tools, budget caps, the truncation-retry
cap, the call ceiling and the truncation-retry policy are kept, and the executor's usual
model-identity checks still apply to every later call.

Consequence: the default configuration (medium qwen/qwen3.8-27b, large openai/gpt-oss-120b)
moves an eligible draft to the LARGEST tier. A completed draft that the confidence check
rejects (e.g. a calculator mismatch) then has no stronger tier left to escalate to, so it is
withheld instead of getting the medium route's second opinion from large. A cut-off draft
still gets the same-model retry when truncation_retry="same_model_larger_cap" budgets it.

The policy is recorded on the plan (Plan.medium_drafter); an eligible plan's model step
carries args {"nominal_tier": "medium", "drafter_reason": "..."} in the trace, so a nominal
medium route that drafted on another model says why.

Inputs: the routed plan and the configured tier specs only.
"""
from __future__ import annotations

from collections.abc import Callable

from neuroroute.config import TierSpec
from neuroroute.schemas import TIERS, MediumDrafter, Plan, Tier

MEDIUM_DRAFTER_ENV = "NR_MEDIUM_DRAFTER"  # EXPERIMENTAL: medium (default) | price_dominant
DEFAULT_MEDIUM_DRAFTER: MediumDrafter = "medium"
NOMINAL_TIER: Tier = "medium"


def eligible(plan: Plan) -> bool:
    """An Auto plan with a budget, one model step on the medium tier and no verify step."""
    models = [s for s in plan.steps if s.kind == "model"]
    return (plan.answer_length == "auto" and plan.budget is not None and len(models) == 1
            and models[0].tier == NOMINAL_TIER and not any(s.kind == "verify" for s in plan.steps))


def choose_tier(plan: Plan, spec: Callable[[Tier], TierSpec]) -> tuple[Tier, str]:
    """(drafting tier, why) for an eligible plan."""
    base = spec(NOMINAL_TIER)
    allowance = plan.budget.max_output_tokens
    if base.price_in is None or base.price_out is None:
        return NOMINAL_TIER, f"medium kept: medium model ({base.model}) has no configured rates"
    best, best_cost = NOMINAL_TIER, base.price_out * allowance
    for tier in TIERS[TIERS.index(NOMINAL_TIER) + 1:]:
        s = spec(tier)
        if s.price_in is None or s.price_out is None:
            continue  # never choose an unpriced model
        if s.price_in <= base.price_in and s.price_out <= base.price_out and s.price_out * allowance < best_cost:
            best, best_cost = tier, s.price_out * allowance
    medium_cost = f"medium ({base.model}) ${base.price_out * allowance / 1e6:.6f}"
    if best == NOMINAL_TIER:
        return best, (f"medium kept: no stronger configured tier is priced at or below the medium model on both "
                      f"rates with a lower worst-case output cost for {allowance} tokens ({medium_cost})")
    return best, (f"drafted on {best} ({spec(best).model}): no higher rate than the medium model and worst-case "
                  f"output ${best_cost / 1e6:.6f} for {allowance} tokens vs {medium_cost}")


def apply_medium_drafter(plan: Plan, policy: MediumDrafter, spec: Callable[[Tier], TierSpec]) -> Plan:
    """The plan to execute, with the policy recorded. Under "price_dominant" an eligible plan's
    model step is annotated and, when a cheaper-or-equal stronger tier wins, retargeted; nothing
    else in the plan changes. The caller's plan is not mutated."""
    if policy != "price_dominant" or not eligible(plan):
        return plan.model_copy(update={"medium_drafter": policy})
    tier, why = choose_tier(plan, spec)
    steps = [s.model_copy(update={"tier": tier, "args": {**s.args, "nominal_tier": NOMINAL_TIER,
                                                         "drafter_reason": why}})
             if s.kind == "model" else s for s in plan.steps]
    return plan.model_copy(update={"steps": steps, "medium_drafter": policy})
