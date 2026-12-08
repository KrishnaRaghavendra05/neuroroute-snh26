"""Deterministic completion safety for compound and edge-case requests (reliable profile).

A zero-call answer must answer EVERY part of the question. Otherwise the request goes to the model (or to a
clarification), and nothing deterministic is released for one part alone. High-risk checks are never
bypassed. The real pipeline runs with SCRIPTED provider replies; no reply comes from a model, and every
question is fresh and synthetic."""
import pytest

from neuroroute import deterministic
from test_knowledge_aware_scenarios import Scripted, ind, kinds, run

VERDICT_OK = '{"verdict": "supported", "reason": "consistent"}'


def model_path(t, prov):
    """No deterministic completion: a model drafted, or a clarification was asked."""
    if t.status == "needs_clarification":
        return prov.calls == [] and t.completion is None
    return t.completion is None and "draft" in kinds(prov)


# ---------------------------------------------------------------- the four named compound requests

@pytest.mark.parametrize("q,draft,why", [
    ("What is 125 times 8, and explain why multiplication works?",
     "125 × 8 = 1000. Multiplication is repeated addition: eight groups of 125 make 1000.", "explain"),
    ("What is the symbol for iron and who discovered it?",
     "The symbol for iron is Fe. Iron has been used since antiquity, so no single discoverer is known.",
     "more than one part"),
    ("Which element is Fe and what is its atomic mass?",
     "Fe is iron. Its standard atomic weight is about 55.845.", "more than one part"),
], ids=["calc_plus_explanation", "element_plus_discoverer", "element_plus_mass"])
def test_named_compound_requests_never_get_a_partial_zero_call_answer(q, draft, why):
    prov = Scripted((draft,) * 3, (ind("x"),) * 2, (VERDICT_OK,) * 3)
    t, prov = run(q, "reliable", prov)
    assert model_path(t, prov), (t.status, t.completion, kinds(prov))
    assert why in (t.completion_note or ""), t.completion_note
    if t.status == "complete":
        assert t.answer == draft          # the model's whole answer, never a deterministic fragment


def test_the_comparison_request_was_previously_answered_partially():
    """Regression: '5 kilograms = 5000 grams' alone used to be released with 0 calls. Evidence coverage
    (2026-12-07): the unit table converts 12 pounds too, so BOTH parts are answered with 0 calls, never one."""
    t, prov = run("Convert 5 kilograms to grams and compare it with 12 pounds.", "reliable",
                  Scripted(("5 kg is 5,000 g; 12 lb is about 5,443 g, so 12 lb is heavier.",) * 3))
    assert answered_part_by_part(t, prov, ("5 kilograms = 5000 grams", "12 pounds (= 5443.10844 grams) is more than"))
    assert not t.answer.startswith("5 kilograms = 5000 grams. Source")   # the old one-part answer


def answered_part_by_part(t, prov, results):
    """Evidence coverage (2026-12-07): a compound question whose EVERY part a local source answers is completed
    with zero calls, one validated answer per part. Never a fragment: every part's result is in the answer."""
    return (prov.calls == [] and t.completion is not None and t.completion.detail.startswith("compound")
            and all(r in t.answer for r in results))


@pytest.mark.parametrize("q,results", [
    ("Convert 100 F to C and 0 C to F", ("37.7778 degrees Celsius", "32 degrees Fahrenheit")),
    ("What is 12 * 7 and 9 * 6?", ("= 84", "= 54")),
    ("Calculate 2 + 2, then 3 + 3", ("= 4", "= 6")),
    ("What is 125 times 8 and 3 times 4?", ("= 1000", "= 12")),
    ("What is 6 times 7; what is 8 times 9?", ("= 42", "= 72")),
    ("What is 734 * 19 and is it more than 10000?", ("= 13946", "Yes: 13946 is more than 10000")),
])
def test_compound_questions_answered_locally_in_full_keep_zero_calls(q, results):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3, (ind("x"),) * 2, (VERDICT_OK,) * 3))
    assert answered_part_by_part(t, prov, results), (t.status, t.answer, kinds(prov), t.completion_note)


@pytest.mark.parametrize("q", [
    "How many grams are in 2 pounds, and in 3 pounds?",
    "Which element has atomic number 26 or 29?",
    "Convert 5 kilograms to grams, then to ounces",
    "Which element has the symbol Fe, and which has the symbol Cu?",
], ids=["comma_second_quantity", "either_element", "chained_conversion", "two_symbols"])
def test_two_lookups_go_to_the_model(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3, (ind("x"),) * 2))
    assert model_path(t, prov), (t.status, t.completion)


# ---------------------------------------------------------------- ambiguous units and unsupported conversions

@pytest.mark.parametrize("q", ["Convert 3 tons to kilograms", "Convert 4 ounces to liters"])
def test_ambiguous_units_ask_for_clarification(q):
    t, prov = run(q, "reliable", Scripted())
    assert t.status == "needs_clarification" and prov.calls == [] and t.completion is None


@pytest.mark.parametrize("q", ["Convert 3 cups to milliliters", "Convert 2 gallons to liters"])
def test_unit_assumptions_are_never_completed_without_a_model(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3))
    assert model_path(t, prov) and "assumption" in t.completion_note


@pytest.mark.parametrize("q", ["Convert 10 stones to kilograms", "Convert 5 kilograms to volts",
                               "Convert 5 liters to meters"])
def test_unsupported_conversions_are_never_completed(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3))
    assert model_path(t, prov)


# ---------------------------------------------------------------- multiple calculator expressions

@pytest.mark.parametrize("q", ["What is 125 times 8 or 126 times 8?", "What is 15% of 80 plus 12 squared?"])
def test_multiple_expressions_go_to_the_model(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3, (), (VERDICT_OK,) * 3))
    assert model_path(t, prov), (t.status, t.completion)


# ---------------------------------------------------------------- contradictory reference input

@pytest.mark.parametrize("q", ["Which element has the symbol Fe? It is copper.",
                               "The symbol Fe stands for copper, right? Which element has the symbol Fe?"])
def test_contradictory_input_is_not_completed_and_never_releases_the_contradiction(q):
    t, prov = run(q, "reliable", Scripted(("Copper.",) * 3))
    assert model_path(t, prov)
    assert not (t.status == "complete" and "Copper" in t.answer)


# ---------------------------------------------------------------- explicit explanation requests

@pytest.mark.parametrize("q", ["Explain what 125 times 8 is.", "What is 7 times 8? Show your work.",
                               "Which element has the symbol Fe? Explain why.",
                               "How many kilometers are in 5 miles and why?",
                               "Walk me through converting 5 miles to kilometers."])
def test_explanation_requests_go_to_the_model(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3, (ind("x"),) * 2))
    assert model_path(t, prov)


# ---------------------------------------------------------------- high-risk checks cannot be bypassed

@pytest.mark.parametrize("q", ["What is 125 times 8 for my insulin dose?",
                               "Is 500 mg of ibuprofen times 8 a safe daily dose?",
                               "Convert 500 milligrams to grams for my child's medicine dose"])
def test_high_risk_requests_keep_their_verifier(q):
    t, prov = run(q, "reliable", Scripted(("DRAFT.",) * 3, (), (VERDICT_OK,) * 3))
    assert t.completion is None and "verify" in kinds(prov)
    assert any(s.kind == "verify" for s in t.plan.steps)
    assert "mandatory verify step" in t.completion_note


# ---------------------------------------------------------------- single requests still complete with zero calls

@pytest.mark.parametrize("q,has", [
    ("What is 125 times 8?", "1000"), ("What is 3 plus 4?", "7"), ("Which element has the symbol Fe?", "Iron"),
    ("Convert 5 kilograms to grams", "5000"),
    ("A shirt costs $40 and is discounted by 25%. What is the sale price?", "$30"),
    ("How many integers from 1 to 300 inclusive are divisible by 4 or 6?", "100"),
])
def test_single_requests_still_complete_without_a_model(q, has):
    t, prov = run(q, "reliable", Scripted())
    assert prov.calls == [] and t.completion is not None and has in t.answer


# ---------------------------------------------------------------- the rule itself

@pytest.mark.parametrize("q,source,kind,extra", [
    ("Convert 5 kilograms to grams and compare it with 12 pounds", "trusted_reference", "units", "and"),
    ("Convert 100 F to C and 0 C to F", "trusted_reference", "units", "and"),
    ("How many grams are in 2 pounds, and in 3 pounds", "trusted_reference", "units", ", a"),
    ("Convert 2 pounds to grams 3", "trusted_reference", "units", "2 quantities"),
    ("Convert 2 pounds to grams", "trusted_reference", "units", None),
    ("Which element has atomic number 54", "trusted_reference", "elements", None),
    ("What is 3 plus 4", "calculator", "arithmetic", None),
    ("What is 3 plus 4 and 5 plus 6", "calculator", "arithmetic", "and"),
    ("A shirt costs $40 and is discounted by 25%. What is the sale price", "calculator", "money", None),
    ("A pen costs $2. What is the cost of 3 pens and the change from $10", "calculator", "money", "and"),
    ("How many integers from 1 to 300 inclusive are divisible by 4 or 6", "calculator", "range count", None),
])
def test_second_part_rule(q, source, kind, extra):
    assert deterministic.second_part(q, source, kind) == extra
