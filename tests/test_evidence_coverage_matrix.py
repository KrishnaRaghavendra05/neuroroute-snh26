"""Evidence coverage: adversarial regression matrix (independent review, 2026-12-07).

Every case runs the real pipeline (estimator -> planner -> executor -> confidence) with SCRIPTED provider replies
(no model, no network). The questions are fresh development questions, not benchmark items. Positive controls
(correct, complete answers) must still be released; negative controls must not be.

  released  status complete, with the stated evidence label
  held      not complete and nothing released (withheld, or no stronger model / budget left after a rejection)

Profiles: R = the reliable profile as shipped (zero-call completion on); M = the same knowledge checks with
zero-call completion off, so a question a local source answers in full still reaches a model draft and the
draft's coverage is what is tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.planning import plan_request
from test_knowledge_aware_scenarios import PROFILES, S, TOOLS, Scripted, ind

R = PROFILES["reliable"]
M = R.__class__(**{**R.__dict__, "completion_policy": "model"})


def answers(*items) -> str:
    """A per-part independent reply: answers(("Alexander Fleming", True), ("around 1600", True))."""
    body = ", ".join(f'{{"answer": "{a}", "certain": {"true" if c else "false"}}}' for a, c in items)
    return f'{{"answers": [{body}]}}'


class TruncatingIndependent(Scripted):
    """The independent answerer's reply is cut off at its output cap (finish_reason=length)."""

    def complete(self, model, messages, *, max_tokens, temperature):
        reply = super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)
        return ProviderReply(reply.text, reply.input_tokens, max_tokens, "length") if self.calls[-1][0] == "independent" \
            else reply


@dataclass
class Case:
    id: str
    group: str
    q: str
    drafts: tuple = ()
    independent: tuple = ()
    profile: str = "M"
    outcome: str = "held"            # released | held
    evidence: str | None = None      # label when released
    calls: tuple | None = None       # expected call kinds in order (None: not asserted)
    answer_has: tuple = ()           # substrings of the released answer
    parts: tuple | None = None       # expected per-part statuses of the final assessment
    check: str | None = None         # expected knowledge_verification outcome
    budget_calls: int | None = None
    provider: type = Scripted
    extra: dict = field(default_factory=dict)


CU = "What is the symbol for copper and who discovered penicillin?"
FLEMING = ind("Alexander Fleming")
IRON = "What is the symbol for iron and who discovered it?"
CARBON = "What is the atomic number of carbon and why is it important for life?"
CARBON_OK = "Carbon's atomic number is 6. It forms four stable bonds, so it can build the long chains of organic molecules."
LB = "Convert 2 pounds to grams and compare it with 1 kilogram."
KG = "Convert 5 kilograms to grams and compare it with 12 pounds."
TWO = "Convert 3 miles to kilometers and 20 C to F."
DIV = "What is 48 divided by 6 and is it less than 10?"
HAMLET = "Who wrote Hamlet and when was it first performed?"
NA = "Which element has the symbol Na?"
NA_MELT = "What is the symbol for sodium; what is its melting point?"
GOLD = "What is the symbol for gold and the symbol for silver?"

CASES = [
    # ---- element symbol + unrelated historical claim
    Case("cu_both_correct", "symbol+history", CU, ("The symbol for copper is Cu. Penicillin was discovered by "
         "Alexander Fleming.",), (FLEMING,), outcome="released", evidence="partial_evidence",
         calls=("draft", "independent"), parts=("supported", "addressed"), check="agree"),
    Case("cu_first_wrong", "symbol+history", CU, ("Co. Penicillin was discovered by Alexander Fleming.",) * 3,
         (FLEMING,), parts=("contradicted", "addressed")),
    Case("cu_second_wrong", "symbol+history", CU, ("Cu. Penicillin was discovered by Louis Pasteur.",), (FLEMING,),
         calls=("draft", "independent"), parts=("supported", "addressed"), check="conflict"),
    Case("cu_both_wrong", "symbol+history", CU, ("Co. Penicillin was discovered by Louis Pasteur.",) * 3, (FLEMING,)),
    Case("cu_first_missing", "symbol+history", CU, ("Penicillin was discovered by Alexander Fleming.",) * 3,
         (FLEMING,), parts=("unsupported", "addressed")),
    Case("cu_second_missing", "symbol+history", CU, ("Cu.",) * 3, (FLEMING,), parts=("supported", "missing")),
    Case("cu_fixed_on_escalation", "symbol+history", CU,
         ("Co. Penicillin was discovered by Alexander Fleming.",
          "Cu is copper's symbol. Penicillin was discovered by Alexander Fleming."), (FLEMING,),
         outcome="released", evidence="partial_evidence", calls=("draft", "independent", "draft")),
    Case("iron_einstein", "symbol+history", IRON, ("Fe. It was discovered by Albert Einstein.",),
         (ind("No single discoverer; iron was known in antiquity"),), check="conflict"),
    Case("iron_symbol_only", "symbol+history", IRON, ("Fe.",) * 3, (ind("unknown", False),),
         parts=("supported", "missing"), check="incomplete"),
    Case("iron_uncertain_independent", "symbol+history", IRON, ("Fe. Iron was first smelted by the Hittites.",),
         (ind("unknown", False),), check="unsupported"),
    Case("cu_hedged_second", "symbol+history", CU,
         ("Cu. I think penicillin was probably discovered by Alexander Fleming.",), (FLEMING,)),
    # ---- atomic number + explanation
    Case("carbon_both", "number+explanation", CARBON, (CARBON_OK,), outcome="released", evidence="partial_evidence",
         calls=("draft",), parts=("supported", "addressed")),
    Case("carbon_wrong_number", "number+explanation", CARBON,
         ("Carbon's atomic number is 12. It forms four stable bonds.",) * 3, parts=("contradicted", "addressed")),
    Case("carbon_missing_explanation", "number+explanation", CARBON, ("Carbon's atomic number is 6.",) * 3,
         parts=("supported", "missing")),
    Case("carbon_negated_alternative", "number+explanation", CARBON,
         ("Carbon's atomic number is not 12; it is 6. It forms four bonds, which lets it build complex molecules.",),
         outcome="released", evidence="partial_evidence"),
    Case("carbon_corrected", "number+explanation", CARBON,
         ("Carbon's atomic number is 12. Correction: it is 6, and it forms four bonds that make complex molecules "
          "possible.",), outcome="released", evidence="partial_evidence"),
    Case("carbon_contradictory", "number+explanation", CARBON,
         ("Carbon's atomic number is 6. Its atomic number is 12. It forms four stable bonds.",) * 3,
         parts=("contradicted", "addressed")),
    # ---- conversion + comparison
    Case("lb_zero_call", "conversion+comparison", LB, profile="R", outcome="released", evidence="retrieved_evidence",
         calls=(), answer_has=("2 pounds = 907.18474 grams", "1 kilogram (= 1000 grams) is more than 907.18474 grams")),
    Case("lb_correct_draft", "conversion+comparison", LB,
         ("2 pounds is about 907.18 grams, which is less than 1 kilogram.",), outcome="released",
         evidence="retrieved_evidence", calls=("draft",), parts=("supported", "supported")),
    Case("lb_reversed_comparison", "conversion+comparison", LB,
         ("2 pounds is about 907.18 grams, which is more than 1 kilogram.",) * 3, parts=("supported", "contradicted")),
    Case("lb_missing_comparison", "conversion+comparison", LB, ("2 pounds is about 907.18 grams.",) * 3,
         parts=("supported", "unsupported")),
    Case("lb_wrong_conversion", "conversion+comparison", LB,
         ("2 pounds is 1000 grams, so it is the same as 1 kilogram.",) * 3),
    Case("kg_reversed_subject", "conversion+comparison", KG,
         ("5 kilograms is 5000 grams. 12 pounds is about 5443 grams, so 5 kilograms is heavier.",) * 3,
         parts=("supported", "contradicted")),
    Case("kg_correct_draft", "conversion+comparison", KG,
         ("5 kilograms is 5000 grams. 12 pounds is about 5443 grams, so 12 pounds is heavier.",),
         outcome="released", evidence="retrieved_evidence", parts=("supported", "supported")),
    # ---- two conversions
    Case("two_zero_call", "two conversions", TWO, profile="R", outcome="released", evidence="retrieved_evidence",
         calls=(), answer_has=("4.828032 kilometers", "68 degrees Fahrenheit")),
    Case("two_correct_draft", "two conversions", TWO, ("3 miles is 4.828 kilometers, and 20 C is 68 F.",),
         outcome="released", evidence="retrieved_evidence", parts=("supported", "supported")),
    Case("two_second_wrong", "two conversions", TWO, ("3 miles is 4.828 kilometers, and 20 C is 72 F.",) * 3),
    Case("two_first_missing", "two conversions", TWO, ("20 C is 68 F.",) * 3, parts=("unsupported", "supported")),
    Case("two_unrequested_history", "unsupported additions", TWO,
         ("3 miles is 4.828 kilometers and 20 C is 68 F. The mile was fixed by Queen Elizabeth I in 1593.",) * 3),
    # ---- a comparison settled by the first part's result
    Case("div_zero_call", "derived comparison", DIV, profile="R", outcome="released", evidence="tool_evidence",
         calls=(), answer_has=("48 ÷ 6 = 8", "Yes: 8 is less than 10")),
    Case("div_wrong_polarity", "derived comparison", DIV, ("48 divided by 6 is 8, which is not less than 10.",) * 3,
         parts=("supported", "contradicted")),
    Case("div_yes", "derived comparison", DIV, ("48 / 6 = 8. Yes, it is less than 10.",), outcome="released",
         evidence="tool_evidence"),
    # ---- several parts no local source answers (one independent call answers both)
    Case("hamlet_both_agree", "independent parts", HAMLET,
         ("William Shakespeare wrote Hamlet; it was first performed around 1600.",),
         (answers(("William Shakespeare", True), ("around 1600", True)),), outcome="released",
         evidence="model_cross_check", calls=("draft", "independent"), check="agree"),
    Case("hamlet_second_wrong", "independent parts", HAMLET,
         ("William Shakespeare wrote Hamlet; it was first performed in 1650.",),
         (answers(("William Shakespeare", True), ("around 1600", True)),), check="conflict"),
    Case("hamlet_wrong_answer_count", "verification failures", HAMLET,
         ("William Shakespeare wrote Hamlet; it was first performed around 1600.",),
         (answers(("William Shakespeare", True)),), check="malformed"),
    # ---- verification failures and budgets (the factual part 2 of CU needs the check)
    Case("check_timeout", "verification failures", CU, ("Cu. Penicillin was discovered by Alexander Fleming.",),
         (TimeoutError("read timed out"),), check="timeout"),
    Case("check_malformed", "verification failures", CU, ("Cu. Penicillin was discovered by Alexander Fleming.",),
         ("Alexander Fleming, I believe",), check="malformed"),
    Case("check_truncated", "verification failures", CU, ("Cu. Penicillin was discovered by Alexander Fleming.",),
         (FLEMING,), check="truncated", provider=TruncatingIndependent),
    Case("check_budget_exhausted", "verification failures", CU, ("Cu. Penicillin was discovered by Alexander Fleming.",),
         (), check="budget_exhausted", budget_calls=1, calls=("draft",)),
    Case("missing_part_budget_exhausted", "verification failures", CARBON, ("Carbon's atomic number is 6.",) * 3,
         budget_calls=1, calls=("draft",)),
    # ---- single-part questions (controls: unchanged routes) and single-part extra claims
    Case("na_zero_call", "single intent", NA, profile="R", outcome="released", evidence="retrieved_evidence",
         calls=(), answer_has=("Sodium",)),
    Case("na_clean_draft", "single intent", NA, ("Na is the symbol for sodium.",), outcome="released",
         evidence="retrieved_evidence", calls=("draft",)),
    Case("na_unrequested_claims", "unsupported additions", NA,
         ("Sodium. It was first isolated by Humphry Davy in 1807.",) * 3),
    Case("and_in_a_title", "single intent", "Who wrote Pride and Prejudice?", ("Jane Austen wrote it.",),
         (ind("Jane Austen"),), profile="R", outcome="released", evidence="model_cross_check",
         calls=("draft", "independent")),
    Case("plain_multiplication", "single intent", "What is 37 times 41?", profile="R", outcome="released",
         evidence="tool_evidence", calls=(), answer_has=("1517",)),
    Case("plain_cross_check", "single intent", "Who painted the Mona Lisa?", ("Leonardo da Vinci.",),
         (ind("Leonardo da Vinci"),), profile="R", outcome="released", evidence="model_cross_check",
         calls=("draft", "independent")),
    # ---- wording and punctuation variants of the reproduced defect
    Case("iron_upper_case", "wording variants", "WHAT IS THE SYMBOL FOR IRON AND WHO DISCOVERED IT",
         ("Fe. Albert Einstein discovered it.",), (ind("No single discoverer"),), check="conflict"),
    Case("iron_odd_punctuation", "wording variants", "what is the symbol for iron... and who discovered it??",
         ("Fe.",) * 3, (ind("unknown", False),)),
    Case("iron_also", "wording variants", "Tell me the symbol for iron, also who discovered it.",
         ("Fe. It was discovered by Albert Einstein.",), (ind("No single discoverer"),)),
    Case("na_semicolon_melting_point", "wording variants", NA_MELT, ("Na; it melts at 97.8 C.",),
         (ind("97.8 degrees Celsius"),), outcome="released", evidence="partial_evidence"),
    Case("gold_silver_zero_call", "wording variants", GOLD, profile="R", outcome="released",
         evidence="retrieved_evidence", calls=(), answer_has=("Au", "Ag")),
    Case("gold_only_draft", "wording variants", GOLD, ("Au.",) * 3, parts=("supported", "unsupported")),
]


def run_case(c: Case):
    est = estimate(c.q)
    plan = plan_request(est, "auto", lambda t: S.tiers[t], R if c.profile == "R" else M)
    if c.budget_calls is not None:
        plan = plan.model_copy(update={"budget": plan.budget.model_copy(update={"max_model_calls": c.budget_calls})})
    prov = c.provider(c.drafts, c.independent)
    return execute(Gateway(prov, S), c.q, plan, tools=TOOLS, estimate=est), prov


@pytest.mark.parametrize("c", CASES, ids=[c.id for c in CASES])
def test_matrix(c):
    t, prov = run_case(c)
    a = t.assessment
    info = (t.status, t.answer[:120], [k for k, _ in prov.calls], a.reasons if a else None)
    if c.outcome == "released":
        assert t.status == "complete" and t.answer, info
        assert a.evidence == c.evidence, (a.evidence, info)
    else:
        assert t.status != "complete" and t.answer == "", info
    if c.calls is not None:
        assert tuple(k for k, _ in prov.calls) == c.calls, info
    for s in c.answer_has:
        assert s in t.answer, (s, t.answer)
    if c.parts is not None:
        assert a.coverage is not None and tuple(p.status for p in a.coverage.parts) == c.parts, \
            (a.coverage, info)
    if c.check is not None:
        assert t.knowledge_verification is not None and t.knowledge_verification.outcome == c.check, \
            (t.knowledge_verification, info)


def test_matrix_is_large_and_balanced():
    assert len(CASES) >= 40 and len({c.id for c in CASES}) == len(CASES)
    released = [c for c in CASES if c.outcome == "released"]
    held = [c for c in CASES if c.outcome == "held"]
    assert len(released) >= 15 and len(held) >= 20   # positive and negative controls
    assert len({c.group for c in CASES}) >= 9


def test_no_released_answer_contains_a_rejected_claim():
    """Across the matrix: a released compound answer never carries a part that coverage marked contradicted,
    missing or unsupported, and never an unrequested claim."""
    for c in CASES:
        t, _ = run_case(c)
        if t.status == "complete" and t.assessment.coverage is not None:
            cov = t.assessment.coverage
            assert cov.complete and not cov.unrequested, (c.id, cov)
            assert all(p.status in ("supported", "addressed") for p in cov.parts), (c.id, cov)
