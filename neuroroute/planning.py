"""One plan-building path for POST /ask, the offline route explorer and the benchmark.

    from neuroroute.planning import Policies, plan_request, policies_from_env
    plan = plan_request(est, "auto", gw.spec, policies_from_env())

route() (pure, price-free) builds the plan; the opt-in price-based drafter then needs the
gateway's resolved tier prices. Policies are read from the environment, all unset by default:

    NR_TRUNCATION_RETRY  escalate (default) | same_model_larger_cap   EXPERIMENTAL
    NR_MEDIUM_DRAFTER    medium (default) | price_dominant            EXPERIMENTAL
    NR_TOKEN_POLICY      route_cap (default) | adaptive_first_call | knowledge_adaptive | answer_scope   EXPERIMENTAL
    NR_FACT_POLICY       off (default) | bounded_checks | knowledge_checks | knowledge_checks_scoped   EXPERIMENTAL
                         (neuroroute.reliability)
    NR_COMPLETION_POLICY model (default) | deterministic              EXPERIMENTAL (neuroroute.deterministic)

Knowledge-aware additions (only when knowledge_checks or deterministic completion is on; default plans unchanged):
  * a question a trusted local collection covers (estimate.knowledge.reference_domain) gets a
    tool step "trusted_reference" before the model step (no model call);
  * deterministic completion lets the calculator read word operators ("125 times 8", "15% of 80");
  * knowledge_checks plans ONE independent-answer check for a factual (not computable) question whose
    evidence is a cross-check or a trusted reference that may not settle it, when no verify step is already
    planned. Its call and cap are added to the budget up front (plan.knowledge_check), so the ledger still
    bounds it; the executor runs it only when no trusted reference record backs the answer.

An unknown value raises ValueError before any provider call.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import get_args

from neuroroute.config import TierSpec
from neuroroute.knowledge import SPOKEN_EXPRESSION
from neuroroute.drafter import DEFAULT_MEDIUM_DRAFTER, MEDIUM_DRAFTER_ENV, apply_medium_drafter
from neuroroute.router import DETAILED_CAP, DEFAULT_TOKEN_POLICY, DEFAULT_TRUNCATION_RETRY, route
from neuroroute.schemas import (AnswerLength, CompletionPolicy, Estimate, FactPolicy, MediumDrafter, Plan, PlanStep,
                                Tier, TokenPolicy, TruncationRetry)

TRUNCATION_RETRY_ENV = "NR_TRUNCATION_RETRY"
TOKEN_POLICY_ENV = "NR_TOKEN_POLICY"
FACT_POLICY_ENV = "NR_FACT_POLICY"
DEFAULT_FACT_POLICY: FactPolicy = "off"
COMPLETION_POLICY_ENV = "NR_COMPLETION_POLICY"
DEFAULT_COMPLETION_POLICY: CompletionPolicy = "model"
KNOWLEDGE_CHECKS = "knowledge_checks"
SCOPED_CHECKS = "knowledge_checks_scoped"   # EXPERIMENTAL: knowledge_checks + scope-aware additions
REFERENCE_TOOL = "trusted_reference"      # neuroroute.tools.facts.TOOL_NAME
INDEPENDENT_ANSWER_CAP = 256              # output cap of the independent-answer check call


@dataclass(frozen=True)
class Policies:
    truncation_retry: TruncationRetry = DEFAULT_TRUNCATION_RETRY
    medium_drafter: MediumDrafter = DEFAULT_MEDIUM_DRAFTER
    token_policy: TokenPolicy = DEFAULT_TOKEN_POLICY
    fact_policy: FactPolicy = DEFAULT_FACT_POLICY
    completion_policy: CompletionPolicy = DEFAULT_COMPLETION_POLICY


def read_policy(env: str, allowed, default: str) -> str:
    """The env setting, or the default when unset/blank. ValueError names the allowed values."""
    value = os.getenv(env, "").strip() or default
    if value not in get_args(allowed):
        raise ValueError(f"{env} must be one of {', '.join(get_args(allowed))}")
    return value


def policies_from_env() -> Policies:
    return Policies(read_policy(TRUNCATION_RETRY_ENV, TruncationRetry, DEFAULT_TRUNCATION_RETRY),
                    read_policy(MEDIUM_DRAFTER_ENV, MediumDrafter, DEFAULT_MEDIUM_DRAFTER),
                    read_policy(TOKEN_POLICY_ENV, TokenPolicy, DEFAULT_TOKEN_POLICY),
                    read_policy(FACT_POLICY_ENV, FactPolicy, DEFAULT_FACT_POLICY),
                    read_policy(COMPLETION_POLICY_ENV, CompletionPolicy, DEFAULT_COMPLETION_POLICY))


def plan_request(est: Estimate, answer_length: AnswerLength, spec: Callable[[Tier], TierSpec],
                 policies: Policies = Policies()) -> Plan:
    """Router plan under the given policies, then the (opt-in) price-based drafter."""
    plan = route(est, answer_length, policies.truncation_retry, policies.token_policy)
    plan = apply_medium_drafter(plan, policies.medium_drafter, spec)
    if policies.fact_policy != DEFAULT_FACT_POLICY:  # recorded only when on: default plans are unchanged
        plan = plan.model_copy(update={"fact_policy": policies.fact_policy})
    if policies.completion_policy != DEFAULT_COMPLETION_POLICY:
        plan = plan.model_copy(update={"completion_policy": policies.completion_policy})
    return scope_retry(scope_verify(knowledge_aware(plan, est, policies), policies), policies)


LIST_CHECK_CAP = 512   # EXPERIMENTAL: the list-form independent check of an enumeration question


def scope_verify(plan: Plan, policies: Policies) -> Plan:
    """EXPERIMENTAL knowledge_checks_scoped: the independent check of an enumeration question answers with a list,
    and a broad list needs more room than one short answer (live: 254 of 256 tokens spent on reasoning, then cut
    off). Its allowance is LIST_CHECK_CAP; the request total grows by exactly the difference. Every other check, and
    every other profile, keeps its allowance; the call ceiling is unchanged; a cut-off check is still never
    accepted."""
    b = plan.budget
    if (policies.fact_policy != SCOPED_CHECKS or plan.answer_scope is None or plan.answer_scope.scope != "enumeration"
            or plan.knowledge_check != "independent_answer" or b is None
            or (b.max_tokens_per_verify_call or 0) >= LIST_CHECK_CAP):
        return plan
    old = b.max_tokens_per_verify_call or 0
    return plan.model_copy(update={
        "budget": b.model_copy(update={"max_tokens_per_verify_call": LIST_CHECK_CAP,
                                       "max_output_tokens": b.max_output_tokens + LIST_CHECK_CAP - old}),
        "verify_cap_reason": (f"enumeration question: its independent check answers with a list, so it gets "
                              f"{LIST_CHECK_CAP} tokens instead of {old} (experimental scoped_checked policy)")})


def scope_retry(plan: Plan, policies: Policies) -> Plan:
    """EXPERIMENTAL knowledge_checks_scoped with answer-scope caps: one same-model retry with twice the answer cap
    (at most the Detailed cap) after a cut-off first draft, budgeted up front. The call ceiling is unchanged; the
    request total covers the first draft, the retry and the planned independent check."""
    b = plan.budget
    if (policies.fact_policy != SCOPED_CHECKS or plan.answer_scope is None or b is None
            or plan.truncation_retry != "same_model_larger_cap" or b.max_tokens_per_truncation_retry is not None
            or b.max_tokens_per_call >= DETAILED_CAP):
        return plan
    retry = min(2 * b.max_tokens_per_call, DETAILED_CAP)
    check = (b.max_tokens_per_verify_call or 0) if plan.knowledge_check else 0
    return plan.model_copy(update={"budget": b.model_copy(update={
        "max_tokens_per_truncation_retry": retry,
        "max_output_tokens": max(b.max_output_tokens, b.max_tokens_per_call + retry + check)})})


def knowledge_aware(plan: Plan, est: Estimate, policies: Policies) -> Plan:
    """The knowledge-aware plan additions (see the module docstring). No-op unless knowledge_checks or
    deterministic completion is on."""
    knowledge_on = policies.fact_policy in (KNOWLEDGE_CHECKS, SCOPED_CHECKS)
    deterministic = policies.completion_policy == "deterministic"
    k = est.knowledge
    if not (knowledge_on or deterministic) or k is None:
        return plan
    steps = [s.model_copy(deep=True) for s in plan.steps]
    if k.reference_domain and not any(s.kind == "tool" and s.tool == REFERENCE_TOOL for s in steps):
        at = next(i for i, s in enumerate(steps) if s.kind == "model")
        steps.insert(at, PlanStep(kind="tool", tool=REFERENCE_TOOL, args={"domain": k.reference_domain}))
    if deterministic:
        if k.kind == "computable" and SPOKEN_EXPRESSION in k.signals \
                and not any(s.kind == "tool" and s.tool == "calculator" for s in steps):
            # A whole question that is one spoken expression ("What is 12 squared?"): the calculator reads it.
            at = next(i for i, s in enumerate(steps) if s.kind in ("tool", "model"))
            steps.insert(at, PlanStep(kind="tool", tool="calculator"))
        for s in steps:
            if s.kind == "tool" and s.tool == "calculator":
                s.args = {**s.args, "word_operators": True}
    update: dict = {"steps": steps}
    # The independent check is planned (and budgeted) for knowledge-dependent questions whose evidence is a
    # cross-check, or a trusted reference that may not settle them; the executor runs it only when no
    # trusted reference record backs the answer. A compound question (neuroroute.parts) gets the same single
    # check when one of its factual parts has no local answer: one call answers every such part.
    whole = (k.evidence_required and k.kind != "computable"
             and k.evidence_route in ("cross_check", "trusted_reference"))
    compound = bool(k.parts) and any(p.needs_evidence and p.evidence is None for p in k.parts)
    if (knowledge_on and (whole or compound) and plan.budget is not None
            and not any(s.kind == "verify" for s in steps)):
        b = plan.budget
        verify_cap = max(b.max_tokens_per_verify_call or 0, INDEPENDENT_ANSWER_CAP)
        update["budget"] = b.model_copy(update={"max_model_calls": b.max_model_calls + 1,
                                                "max_tokens_per_verify_call": verify_cap,
                                                "max_output_tokens": b.max_output_tokens + verify_cap})
        update["knowledge_check"] = "independent_answer"
    return plan.model_copy(update=update)
