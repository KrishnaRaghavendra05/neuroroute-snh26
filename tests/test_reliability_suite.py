"""Adversarial reliability suite (2026-12-07): compound attributes, dimension-aware comparisons, calculation vs
display precision. Fresh development cases only (no benchmark or held-out item).

Every API case runs the real POST /ask handler with SCRIPTED provider replies (no network):
  R = the reliable profile as shipped (deterministic completion on);
  M = the same knowledge checks with zero-call completion off, so a model draft is what gets checked.
Numerical expectations come from a SEPARATE reference calculation in this file (NIST SP 811 definitions written
out here as exact fractions), not from the unit registry the production code reads.
"""
import json
import re
from decimal import Decimal
from fractions import Fraction

import pytest

from test_evidence_coverage import NO_ZERO_CALL, run_with
from test_knowledge_aware_scenarios import Scripted, _api, ind


def answers(*xs):
    """The independent check's reply in parts mode (one answer per open part)."""
    return json.dumps({"answers": [{"answer": x, "certain": True} for x in xs]})


def released(t) -> bool:
    status = t["status"] if isinstance(t, dict) else t.status
    answer = t["answer"] if isinstance(t, dict) else t.answer
    return status == "complete" and bool(answer.strip())


# =============================================================== A. compound attributes (parts)

@pytest.mark.parametrize("q,parts", [
    # positive: one part per requested attribute or entity
    ("What is the symbol for gold and its melting point?", ["What is the symbol for gold", "its melting point"]),
    ("What is the atomic number of neon, and its boiling point?", ["What is the atomic number of neon", "its boiling point"]),
    ("What are the symbol and atomic number of gold?", ["What is the symbol of gold", "What is the atomic number of gold"]),
    ("What is the symbol, atomic number and melting point of iron?",
     ["What is the symbol of iron", "What is the atomic number of iron", "What is the melting point of iron"]),
    ("What are the capital and population of Peru?", ["What is the capital of Peru", "What is the population of Peru"]),
    ("What is the capital of Peru and its population?", ["What is the capital of Peru", "its population"]),
    ("What are the author and publication year of Emma?", ["What is the author of Emma", "What is the publication year of Emma"]),
    ("Who wrote Emma and when was it published?", ["Who wrote Emma", "when was it published"]),
    ("What are the symbols for copper and zinc?", ["What is the symbol for copper", "What is the symbol for zinc"]),
    ("What is the symbol for copper and zinc?", ["What is the symbol for copper", "What is the symbol for zinc"]),
    ("What are the capitals of Peru and Chile?", ["What is the capital of Peru", "What is the capital of Chile"]),
    ("What is copper's symbol and atomic number?", ["What is copper's symbol", "What is copper's atomic number"]),
    ("Name the symbol and atomic number of sodium.", ["Name the symbol of sodium", "Name the atomic number of sodium"]),
    ("What is the sum and product of 6 and 7?", ["What is the sum of 6 and 7", "What is the product of 6 and 7"]),
    # negative controls: one request with a conjunction inside it
    ("Who wrote War and Peace?", ["Who wrote War and Peace"]),
    ("What is the capital of Trinidad and Tobago?", ["What is the capital of Trinidad and Tobago"]),
    ("What is the population of Bosnia and Herzegovina?", ["What is the population of Bosnia and Herzegovina"]),
    ("What is the difference between Na and K?", ["What is the difference between Na and K"]),
    ("What is the ratio of cats and dogs in the survey?", ["What is the ratio of cats and dogs in the survey"]),
    ("How many integers from 1 to 50 are divisible by 3 or 5?", ["How many integers from 1 to 50 are divisible by 3 or 5"]),
    ("What is the price of bread and butter?", ["What is the price of bread and butter"]),
    ("Who is the author of Pride and Prejudice?", ["Who is the author of Pride and Prejudice"]),
])
def test_requested_attributes(q, parts):
    from neuroroute.parts import split_parts
    assert split_parts(q) == parts


def test_evidence_for_one_attribute_never_covers_another():
    from neuroroute import coverage
    for q in ("What is the symbol for gold and its melting point?", "What is gold's symbol and melting point?",
              "What is the symbol, atomic number and melting point of iron?",
              "Convert 5 kilograms to grams and pounds"):
        ps = coverage.question_parts(q)
        assert ps[-1].source is None and ps[-1].needs_evidence, (q, ps[-1])
        assert coverage.independent_parts(q) == [ps[-1].text]


GOLD = "What is the symbol for gold and its melting point?"


@pytest.mark.parametrize("q,draft,independent,ok", [
    (GOLD, "Au.", answers("1064 degrees Celsius"), False),                                     # incomplete
    (GOLD, "Au. Its melting point is 1064 degrees Celsius.", answers("1064 degrees Celsius"), True),
    (GOLD, "Au. Its melting point is 500 degrees Celsius.", answers("1064 degrees Celsius"), False),  # wrong part 2
    (GOLD, "Ag. Its melting point is 1064 degrees Celsius.", answers("1064 degrees Celsius"), False),  # wrong part 1
    (GOLD, "Au. It melts at about 1064 degrees Celsius.", answers("1064 degrees Celsius"), True),     # valid wording
    ("What is the symbol for gold and its discovery date?", "Au.", answers("prehistoric times"), False),
    ("What is gold's symbol and melting point?", "Au.", answers("1064 degrees Celsius"), False),
    ("What is the capital of Peru and its population?", "Lima.", answers("Lima", "about 34 million"), False),
    ("What are the author and publication year of Emma?", "Jane Austen.", answers("Jane Austen", "1815"), False),
    ("What are the author and publication year of Emma?", "Jane Austen wrote it; it was published in 1815.",
     answers("Jane Austen", "1815"), True),
    ("Convert 5 kilograms to grams and pounds", "5000 grams.", answers("about 11.02 pounds"), False),
    ("What is the capital of Peru and its population?", "Lima; about 34 million people.",
     answers("Lima", "about 34 million"), True),                                               # in the order asked
    ("What is the capital of Peru and its population?", "Lima; about 9 million people.",
     answers("Lima", "about 34 million"), False),
    ("Convert 5 kilograms to grams and pounds", "5000 grams, or about 11.0231 pounds.",
     answers("about 11.0231 pounds"), True),                                                   # one sentence, two parts
    ("Convert 5 kilograms to grams and pounds", "5000 grams, or about 12 pounds.", answers("about 11.0231 pounds"),
     False),
    ("What are the author and publication year of Emma?", "Jane Austen wrote it; it was published in 1816.",
     answers("Jane Austen", "1815"), False),                                                    # wrong year
    # answered out of order with no shared words: held (conservative; documented limitation)
    ("What are the author and publication year of Emma?", "It was published in 1815; Jane Austen wrote it.",
     answers("Jane Austen", "1815"), False),
])
def test_model_path_releases_only_complete_supported_answers(q, draft, independent, ok):
    t, _ = run_with(q, NO_ZERO_CALL, Scripted((draft,) * 4, (independent,) * 2))
    assert released(t) == ok, (t.status, t.answer, t.stop_reason)
    if ok:
        assert t.assessment.evidence in ("partial_evidence", "model_cross_check"), t.assessment.evidence


@pytest.mark.parametrize("q,expect", [
    ("What are the symbol and atomic number of gold?", ["Au (Gold", "79 (Gold"]),
    ("What are the symbols for copper and zinc?", ["Cu (Copper", "Zn (Zinc"]),
    ("What is copper's symbol and atomic number?", ["Cu (Copper", "29 (Copper"]),
])
def test_attributes_all_answered_locally_keep_zero_calls(q, expect, monkeypatch):
    prov = Scripted(("x",) * 4)
    t = _api(q, "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and prov.calls == [], (t["status"], t["answer"])
    assert all(e in t["answer"] for e in expect), t["answer"]


@pytest.mark.parametrize("draft,ok", [("Au and 79.", True), ("Au and 80.", False), ("Au.", False), ("Ag and 79.", False)])
def test_attribute_drafts_are_checked_per_attribute(draft, ok):
    t, _ = run_with("What are the symbol and atomic number of gold?", NO_ZERO_CALL, Scripted((draft,) * 4))
    assert released(t) == ok, (draft, t.status, t.answer)


# =============================================================== B. dimension-aware comparisons

@pytest.mark.parametrize("q,word", [
    ("Convert 1 kilogram to grams and is it hotter than 500 grams?", "hotter"),
    ("Convert 2 kilometers to meters and is it heavier than 1000 meters?", "heavier"),
    ("Convert 3 pounds to grams and is it colder than 1000 grams?", "colder"),
    ("Convert 5 miles to kilometers and is it warmer than 6 kilometers?", "warmer"),
    ("Convert 100 fahrenheit to celsius and is it heavier than 30 celsius?", "heavier"),
    ("Convert 100 fahrenheit to celsius and is it longer than 30 celsius?", "longer"),
    ("Convert 2 liters to milliliters and is it taller than 1500 milliliters?", "taller"),
    ("What is 23 times 17 and is it heavier than 400?", "heavier"),
    ("Convert 2 hours to minutes and is it hotter than 100 minutes?", "hotter"),
    ("Convert 1 kilogram to grams and is it more than 2 meters?", "length"),        # cross-dimensional
    ("Convert 1 liter to milliliters and is it less than 3 kilograms?", "mass"),     # cross-dimensional
    ("What is 12 times 12 and is it more than 100 grams?", "plain number"),         # unit vs dimensionless
    ("Convert 3 kilograms to pounds and is it heavier than 2 tons?", "short tons"),  # ambiguous unit
])
def test_meaningless_or_ambiguous_comparisons_are_clarified_without_a_call(q, word, monkeypatch):
    prov = Scripted(("Yes, it is.",) * 4, (ind("yes"),) * 2)
    t = _api(q, "reliable", prov, monkeypatch)
    assert t["status"] == "needs_clarification" and prov.calls == [], (t["status"], t["answer"])
    assert t["answer"] == "" and word in t["clarification"]["question"], t["clarification"]


@pytest.mark.parametrize("q,expect", [
    ("Convert 2 hours to minutes and is it longer than 100 minutes?", "2. Yes: 120 minutes is longer than 100 minutes."),
    ("Convert 3 kilometers to meters and is it shorter than 2500 meters?", "2. No: 3000 meters is not shorter than 2500"),
    ("Convert 2 kilograms to grams and is it heavier than 1500 grams?", "2. Yes: 2000 grams is heavier than 1500 grams."),
    ("Convert 100 fahrenheit to celsius and is it hotter than 30 celsius?", "2. Yes: ≈37.7778 degrees Celsius is hotter"),
    ("Convert 2 liters to milliliters and is it more than 1500 milliliters?", "2. Yes: 2000 milliliters is more than"),
    ("What is 23 times 17 and is it more than 400?", "2. No: 391 is not more than 400."),
    ("Convert 1 kilogram to grams and is it more than 900?", "(read as 900 grams)"),          # unit stated as read
    ("Convert 2 kilograms to grams and compare it with 3 pounds.", "3 pounds (= 1360.77711 grams) is less than 2000"),
])
def test_compatible_comparisons_are_answered_locally(q, expect, monkeypatch):
    prov = Scripted(("x",) * 4)
    t = _api(q, "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and prov.calls == [] and expect in t["answer"], t["answer"]


def test_an_unknown_unit_is_never_given_a_physical_reading(monkeypatch):
    from neuroroute import coverage
    q = "Convert 2 kilograms to grams and is it more than 3 bananas?"
    assert coverage.question_parts(q)[1].source is None          # no local answer; nothing assumed
    prov = Scripted(("2000 grams. Bananas are not a unit of mass, so they cannot be compared.",) * 4,
                    (answers("cannot compare grams with bananas"),) * 2)
    t = _api(q, "reliable", prov, monkeypatch)
    assert "Yes:" not in t["answer"] and "No:" not in t["answer"] and prov.calls, (t["status"], t["answer"])


def test_standard_profile_is_unchanged_by_the_dimension_rule(monkeypatch):
    prov = Scripted(("1000 grams. A mass has no temperature.",) * 4)
    t = _api("Convert 1 kilogram to grams and is it hotter than 500 grams?", "standard", prov, monkeypatch)
    assert t["status"] != "needs_clarification" and prov.calls, t["status"]


# =============================================================== C. calculation vs display precision

# Independent reference: SI / NIST SP 811 definitions written out here (not read from the registry).
LB, MILE, INCH, FOOT, YARD = Fraction("0.45359237"), Fraction("1.609344"), Fraction("2.54"), Fraction("0.3048"), Fraction("0.9144")
REF = {   # (from, to): exact factor (to-units per from-unit)
    ("kilogram", "pounds"): 1 / LB, ("pound", "kilograms"): LB, ("mile", "kilometers"): MILE,
    ("kilometer", "miles"): 1 / MILE, ("inch", "centimeters"): INCH, ("foot", "meters"): FOOT,
    ("yard", "meters"): YARD, ("meter", "feet"): 1 / FOOT, ("gram", "pounds"): 1 / (LB * 1000),
}


def reference(amount: str, frm: str, to: str) -> Fraction:
    a = Fraction(Decimal(amount))
    if (frm, to) == ("celsius", "fahrenheit"):
        return a * Fraction(9, 5) + 32
    if (frm, to) == ("fahrenheit", "celsius"):
        return (a - 32) * Fraction(5, 9)
    if (frm, to) == ("celsius", "kelvin"):
        return a + Fraction("273.15")
    return a * REF[(frm, to)]


def cut(v: Fraction, places: int, up: bool) -> str:
    d = Decimal(v.numerator) / Decimal(v.denominator)
    q = Decimal(1).scaleb(-places)
    return format(d.quantize(q, rounding="ROUND_CEILING" if up else "ROUND_FLOOR"), "f")


OPS = {"more than": lambda v, b: v > b, "less than": lambda v, b: v < b, "at least": lambda v, b: v >= b,
       "at most": lambda v, b: v <= b, "equal to": lambda v, b: v == b}
CONV = [("1", "kilogram", "pounds"), ("3", "pound", "kilograms"), ("7", "mile", "kilometers"),
        ("10", "kilometer", "miles"), ("5", "inch", "centimeters"), ("1", "gram", "pounds"),
        ("-40", "celsius", "fahrenheit"), ("98.6", "fahrenheit", "celsius"), ("-17", "fahrenheit", "celsius"),
        ("-273.15", "celsius", "kelvin"), ("2", "yard", "meters"), ("1", "meter", "feet")]
PRECISION_CASES = []
for amount, frm, to in CONV:
    v = reference(amount, frm, to)
    for places, up, op in ((5, False, "more than"), (5, True, "more than"), (7, True, "less than"),
                           (7, False, "at least"), (10, True, "at most")):
        PRECISION_CASES.append((amount, frm, to, op, cut(v, places, up)))
# exact equalities, both sides of a threshold
PRECISION_CASES += [("1", "inch", "centimeters", "equal to", "2.54"), ("1", "inch", "centimeters", "equal to", "2.5401"),
                    ("1", "mile", "kilometers", "at least", "1.609344"), ("1", "mile", "kilometers", "more than", "1.609344"),
                    ("-40", "celsius", "fahrenheit", "equal to", "-40"), ("1", "kilogram", "pounds", "more than", "2.20462"),
                    ("1", "kilogram", "pounds", "more than", "2.20463")]


@pytest.mark.parametrize("amount,frm,to,op,bound", PRECISION_CASES,
                         ids=[f"{a}{f[:3]}-{t[:3]}-{o.replace(' ', '_')}-{b}" for a, f, t, o, b in PRECISION_CASES])
def test_threshold_comparisons_match_an_independent_calculation(amount, frm, to, op, bound, monkeypatch):
    q = f"Convert {amount} {frm} to {to} and is it {op} {bound} {to}?"
    truth = OPS[op](reference(amount, frm, to), Fraction(Decimal(bound)))
    prov = Scripted(("x",) * 4)
    t = _api(q, "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and prov.calls == [], (q, t["status"], t["answer"])
    m = re.search(r"2\. (Yes|No): ≈?(-?[\d.]+) \S+(?: \S+)? is (not )?" + re.escape(op) + r" (-?[\d.]+)", t["answer"])
    assert m, t["answer"]
    assert (m.group(1) == "Yes") == truth, (q, t["answer"])
    shown, stated = Decimal(m.group(2)), Decimal(m.group(4))
    if op != "equal to":   # the displayed numbers order exactly as the decision says
        assert OPS[op](Fraction(shown), Fraction(stated)) == truth, (q, t["answer"])


@pytest.mark.parametrize("amount,frm,to,other", [("1", "kilogram", "pounds", "2.20462"), ("1", "kilogram", "pounds", "2.20463"),
                                                 ("1", "foot", "meters", "0.3048"), ("3", "pound", "kilograms", "1.36078")])
def test_compare_with_states_the_right_relation(amount, frm, to, other, monkeypatch):
    v, o = reference(amount, frm, to), Fraction(Decimal(other))
    rel = "more than" if o > v else "less than" if o < v else "equal to"
    prov = Scripted(("x",) * 4)
    t = _api(f"Convert {amount} {frm} to {to} and compare it with {other} {to}.", "reliable", prov, monkeypatch)
    assert f"{other} {to} is {rel}" in t["answer"], t["answer"]


@pytest.mark.parametrize("draft,ok", [("1 kilogram is about 2.2046 pounds, so yes, it is more than 2.20462 pounds.", True),
                                      ("1 kilogram is 2.20462 pounds, so no, it is not more than 2.20462 pounds.", False),
                                      ("No.", False), ("Yes, 2.2046 pounds.", True)])
def test_model_path_precision_drafts(draft, ok):
    t, _ = run_with("Convert 1 kilogram to pounds and is it more than 2.20462 pounds?", NO_ZERO_CALL, Scripted((draft,) * 4))
    assert released(t) == ok, (draft, t.status, t.answer, t.stop_reason)


def test_a_draft_with_wrong_extra_digits_does_not_agree():
    from neuroroute.confidence import reference_agreement
    from neuroroute.tools import facts
    ev = facts.lookup("Convert 1 kilogram to pounds").evidence
    assert reference_agreement(ev, "It is 2.2046226 pounds.")[0] == "agrees"
    assert reference_agreement(ev, "It is 2.204624 pounds.")[0] == "contradicts"   # rounds to the display, but wrong


def test_a_comparison_inside_the_sources_own_rounding_is_not_decided():
    from neuroroute import coverage
    # the ounce factor is rounded to 7 significant digits in the source table
    assert coverage.question_parts("Convert 1 ounce to grams and is it more than 28.3495 grams?")[1].source is None


def test_calculator_approximations_are_compared_as_intervals():
    from neuroroute import coverage
    assert coverage.question_parts("What is 10 divided by 3 and is it more than 3.3333333333?")[1].source is None
    p = coverage.question_parts("What is 7 divided by 3 and is it more than 2.33?")[1]
    assert p.truth is True and p.calc_output.startswith("Yes")


def test_a_wrong_deterministic_comparison_is_never_released_on_the_records_authority(monkeypatch):
    """Flip the comparison's answer as if the comparison code were wrong: the independent recheck refuses the
    zero-call answer even though every trusted record involved is valid."""
    from neuroroute import coverage
    real = coverage._decide
    monkeypatch.setattr(coverage, "_decide", lambda *a: (lambda r: None if r is None else not r)(real(*a)))
    coverage.question_parts.cache_clear()
    try:
        prov = Scripted(("1 kilogram is about 2.2046 pounds, so yes, it is more than 2.20462 pounds.",) * 4)
        t = _api("Convert 1 kilogram to pounds and is it more than 2.20462 pounds?", "reliable", prov, monkeypatch)
        assert not t.get("completion"), t.get("completion")
        assert "2. No:" not in t["answer"]
    finally:
        coverage.question_parts.cache_clear()


# =============================================================== live development findings (first pass)

@pytest.mark.parametrize("q,draft,answer,outcome", [
    # live L03: a non-breaking hyphen (U+2011) in the draft's "Moby-Dick" made the title read as a rival name
    ("Who wrote Moby-Dick and in what year was it published? Who wrote Moby-Dick",
     "**Moby‑Dick** was written by **Herman Melville** and was first published in **1851**.",
     "Herman Melville", "agree"),
    # live L20 / L21: yes/no and premise-denying answers are compared by polarity.
    # CHANGED 2026-12-07 (factual-consistency milestone): a bare "No" establishes the direct answer only, so the
    # extra facts ("known for thousands of years", "died in 1727") are unverified detail, not agreement (was
    # "agree"); "Newton won ... in 1705" asserts the denied premise, a conflict (was "inconclusive").
    ("Is it true that Albert Einstein discovered the element iron?",
     "No. Albert Einstein did not discover iron. Iron has been known for thousands of years.", "No",
     "unverified_detail"),
    ("Is it true that Albert Einstein discovered the element iron?",
     "No. Albert Einstein did not discover iron.", "No", "agree"),
    ("Is it true that Albert Einstein discovered the element iron?", "Yes, Einstein discovered iron in 1905.", "No",
     "conflict"),
    ("In what year did Isaac Newton win the Nobel Prize?",
     "Isaac Newton never received a Nobel Prize. He died in 1727.", "He never won a Nobel Prize",
     "unverified_detail"),
    # CHANGED (checkpoint M2): "received" is not the question's "win"; the paraphrase is unverified (concise re-draft)
    ("In what year did Isaac Newton win the Nobel Prize?",
     "Isaac Newton never received a Nobel Prize.", "He never won a Nobel Prize", "unverified_detail"),
    ("In what year did Isaac Newton win the Nobel Prize?", "Newton won the Nobel Prize in 1705.",
     "He never won a Nobel Prize", "conflict"),
    ("Is the Earth flat?", "It depends on the scale.", "No", "inconclusive"),
    ("Is water wet?", "Yes, but it is not wet in every sense.", "Yes", "inconclusive"),   # affirms and denies
])
def test_live_findings_hyphen_variants_and_polarity(q, draft, answer, outcome):
    from neuroroute import factcheck
    got = factcheck.compare(q, draft, factcheck.parse(json.dumps({"answer": answer, "certain": True})))
    assert got[0] == outcome, got
