"""Opt-in factual reliability policy (NR_FACT_POLICY=bounded_checks) and the rules it uses.

Audit of the default policy (unchanged by this module)
------------------------------------------------------
A direct answer with no tool, retrieval or verifier evidence scores confidence.BASE = 0.5, which equals
ACCEPT_THRESHOLD, so the first draft is accepted whatever it says. The check can catch arithmetic,
pixel/RMS and citation problems; it cannot catch a wrong fact stated with no evidence either way. The
trace says so ("no independent evidence for this answer"), and every assessment now carries an
evidence label (confidence.evidence_label), but nothing stops the wrong fact. That is the default and it
stays the default.

What bounded_checks adds (every rule is deterministic; nothing calls a model to decide whether to check)
-------------------------------------------------------------------------------------------------------
  ambiguous entity     the biography reference lookup matches several people, or only part of a name:
                       the request returns needs_clarification listing the candidates (no model call).
  biography, no ref    the planned source check has nothing to check against: instead of skipping it, one
                       cross-check by the cheapest model different from the drafter, if the request budget
                       still allows a call. "supported" is labelled model_cross_check (agreement, not proof);
                       "contradicted" or "insufficient_evidence" withholds the draft (insufficient_information).
  unread arithmetic    the calculator could not interpret the calculation (unsupported_calculation) and the
                       model answered on its own arithmetic: the same bounded cross-check.
  time-sensitive fact  wording such as "current", "latest", "this year", "who is the president of": the
                       drafter is asked to say what date its information is from, and the reasons say the
                       answer may be out of date. A second model has the same staleness, so no cross-check.
  explicit uncertainty a direct answer (no tool or source evidence) that says it does not know or is not sure:
                       withheld as insufficient_information instead of being released as an answer.
  conflicting claims   a direct answer that offers two different answers ("1912 or 1913") or says sources
                       conflict: withheld as insufficient_information.
  outside the corpus   unchanged: a question about a document that is not in the local corpus already fails at
                       the retrieval step (no answer, no invented source).

Cost bound: at most ONE extra call per request (the cross-check), only for the two cases above, only when the
request's own budget still has a call and tokens for it (budget.next_call_cap); otherwise the answer is
labelled "not cross-checked" and nothing is spent. The budget ledger is never bypassed.
"""
from __future__ import annotations

import re

from neuroroute.models.gateway import Gateway
from neuroroute.schemas import TIERS, Plan, Tier

BOUNDED = "bounded_checks"
CROSS_CHECK = "cross_check"  # PlanStep.args["against"] on a cross-check verify step

TIME_SENSITIVE_INSTRUCTION = (" This question may concern facts that change over time: if your answer could have "
                              "changed recently, say so and state what date your information is from.")

# EXPERIMENTAL knowledge_checks_scoped: how an Auto answer of a broad scope should be shaped, so that it fits the
# scope's token allowance without being cut off and never passes off a partial list as complete. Only Auto answers
# carry a scope (an explicit Brief or Detailed request keeps its own instruction); other scopes get nothing.
_DIRECT = " Start with the answer itself, with no introductory paragraph."
SCOPE_INSTRUCTIONS = {
    "enumeration": (_DIRECT + " Group related items under short labels when that helps, put the major or most "
                    "relevant items first, and keep each item to a name or a short phrase rather than commentary. "
                    "Say whether the list is complete or representative: if the full set is too large to give, say "
                    "that these are the main ones; never present a partial list as complete."),
    "overview": (_DIRECT + " Cover the main stages or parts in order with their key facts and dates, in short "
                 "paragraphs or bullet points, without lengthy commentary."),
    "comparison": (_DIRECT + " State the key differences and similarities point by point, without lengthy "
                   "commentary."),
}


def scope_instruction(plan) -> str:
    """The answer-prompt guidance for the plan's answer scope (knowledge_checks_scoped only; else "")."""
    if not scope_checks(plan) or plan.answer_scope is None:
        return ""
    return SCOPE_INSTRUCTIONS.get(plan.answer_scope.scope, "")


RE_TIME_SENSITIVE = re.compile(
    r"\b(?:current(?:ly)?|latest|newest|most recent|recently|right now|nowadays|these days|as of (?:today|now)|"
    r"this (?:year|month|week|season)|today'?s|still (?:alive|open|in office|the)|"
    r"(?:who|what) is the (?:current |present )?(?:president|prime minister|ceo|leader|chancellor|king|queen|"
    r"mayor|governor|champion|world record|record holder|population|exchange rate|price|interest rate)\b|"
    r"(?:price|stock price|exchange rate|population|net worth) of)",
    re.I)

# First-person statements that the draft does not know the answer (not weak hedges such as "about").
RE_UNCERTAIN = re.compile(
    r"\bI(?:'m| am) (?:not (?:sure|certain)|unsure|uncertain)\b|\bI (?:do not|don't) know\b|"
    r"\bI (?:cannot|can't|could not|couldn't) (?:confirm|verify|determine|be sure)\b|"
    r"\bI (?:do not|don't) have (?:enough|reliable|any|verified) information\b|"
    r"\bno reliable information\b|\bit is (?:unclear|not known|unknown) (?:whether|who|when|what|which|if)\b",
    re.I)

# Two different answers offered for one fact, or an explicit statement that accounts conflict.
RE_CONFLICT = re.compile(
    r"\b(?:sources|accounts|reports|records|references) (?:differ|disagree|conflict|vary)\b|"
    r"\bconflicting (?:sources|accounts|reports|records|information|dates|claims)\b|"
    r"\b(?:either )?(?P<a>(?:1[0-9]|20)\d{2})\s*(?:,\s*)?or\s+(?P<b>(?:1[0-9]|20)\d{2})\b",
    re.I)


KNOWLEDGE = "knowledge_checks"  # bounded_checks plus the knowledge-aware checks (neuroroute.factcheck)
INDEPENDENT = "independent_answer"  # PlanStep.args["against"] on the knowledge check (the draft is not shown)


# EXPERIMENTAL: knowledge_checks plus the scope-aware additions (see scope_checks).
SCOPED = "knowledge_checks_scoped"


def enabled(plan: Plan | None) -> bool:
    """The bounded_checks rules apply (knowledge_checks and knowledge_checks_scoped include them)."""
    return plan is not None and plan.fact_policy in (BOUNDED, KNOWLEDGE, SCOPED)


def knowledge_enabled(plan: Plan | None) -> bool:
    return plan is not None and plan.fact_policy in (KNOWLEDGE, SCOPED)


def scope_checks(plan: Plan | None) -> bool:
    """EXPERIMENTAL NR_FACT_POLICY=knowledge_checks_scoped: everything knowledge_checks does, plus (1) an enumeration
    question's independent answer is asked for as a list and compared item by item (factcheck.compare_list), (2) the
    independent check is not spent on a first draft that was cut off: it runs on the first complete draft instead,
    and (3) planning budgets one larger same-model retry for answer-scope drafts (planning.scope_retry)."""
    return plan is not None and plan.fact_policy == SCOPED


def time_sensitive(query: str) -> str | None:
    m = RE_TIME_SENSITIVE.search(query)
    return m.group(0) if m else None


def explicit_uncertainty(draft: str) -> str | None:
    m = RE_UNCERTAIN.search(draft)
    return m.group(0) if m else None


def conflicting_claims(draft: str) -> str | None:
    for m in RE_CONFLICT.finditer(draft):
        if m.group("a") and m.group("a") == m.group("b"):
            continue  # "1912 or 1912" is not two answers
        return m.group(0)
    return None


def cheapest_cross_checker(gw: Gateway, primary_tier: Tier) -> tuple[Tier | None, str]:
    """The tier with the lowest configured output price whose model differs from the drafter's (input price
    breaks ties; unpriced tiers come last). (None, why) when every tier uses the drafter's model."""
    primary = gw.spec(primary_tier).model
    options = [t for t in TIERS if gw.spec(t).model != primary]
    if not options:
        return None, f"not cross-checked: no configured tier uses a model other than {primary}"

    def price(t: Tier):
        s = gw.spec(t)
        return (not s.priced, s.price_out or 0.0, s.price_in or 0.0)

    best = min(options, key=price)
    return best, f"cross-checker {best} ({gw.spec(best).model}): cheapest configured model other than {primary}"
