"""Knowledge-aware adaptive inference: unit tests for the pieces (no provider is called anywhere here).

  neuroroute.knowledge       typed knowledge-dependency estimate (general rules; no evaluation questions)
  neuroroute.tools.facts     trusted local references: elements (PubChem) and unit conversions (NIST SP 811)
  neuroroute.tools.calculator  opt-in word operators (deterministic completion only)
  neuroroute.deterministic   eligibility and independent validation of zero-call answers
  neuroroute.factcheck       independent-answer parsing and conservative comparison

Every question is a fresh synthetic one written for these tests."""
import json
import socket
from pathlib import Path

import pytest

from neuroroute import deterministic, factcheck, knowledge
from neuroroute.estimator import estimate
from neuroroute.schemas import ReferenceEvidence
from neuroroute.tools import facts
from neuroroute.tools.calculator import calculate, word_expression

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- knowledge dependency

@pytest.mark.parametrize("q,kind,route", [
    ("Which element has the symbol Fe?", "scientific_technical", "trusted_reference"),
    ("What is the chemical symbol for sodium?", "scientific_technical", "trusted_reference"),
    ("What is the symbol of potassium?", "scientific_technical", "trusted_reference"),
    ("How many kilometers are in 5 miles?", "computable", "trusted_reference"),
    ("What is 125 times 8?", "computable", "tool"),
    ("What is 2 to the power of 10?", "computable", "tool"),
    ("How many integers from 1 to 300 inclusive are divisible by 4 or 6?", "computable", "tool"),
    ("In what year did the Berlin Wall fall?", "historical", "cross_check"),
    ("Who wrote the novel Persuasion?", "named_entity", "cross_check"),
    ("What is the tallest mountain on Earth?", "stable_fact", "cross_check"),
    ("Which planet is closest to the Sun?", "scientific_technical", "cross_check"),
    ("Who is the current CEO of Tesla?", "time_sensitive", "unavailable"),
    ("What is the weather in Oslo right now?", "external_evidence", "unavailable"),
    ("Who is the prime minister?", "ambiguous_factual", "clarification"),
    ("What does the function len([1, 2, 3]) return?", "supplied_context", "supplied_context"),
    ("Write a short poem about rain.", "open_ended", "none"),
])
def test_knowledge_kinds(q, kind, route):
    k = estimate(q).knowledge
    assert (k.kind, k.evidence_route) == (kind, route), k.signals
    assert k.reason and k.signals  # the routing reason and the rule hits are recorded


def test_reasoning_dependency_uncertainty_and_risk_are_separate_axes():
    """An easy question can still need strong factual evidence (the Fe example)."""
    e = estimate("Which element has the symbol Fe?")
    assert e.level == "easy" and e.risk == 0.0
    assert e.knowledge.evidence_required and e.knowledge.reference_domain == "elements"
    risky = estimate("Is it safe to take 3000 mg of acetaminophen a day?")
    assert risky.risk >= 0.5 and risky.knowledge.kind != "open_ended"


def test_explanation_of_a_fact_is_open_ended_with_a_factual_secondary():
    k = estimate("Explain which gas makes up most of the air we breathe.").knowledge
    assert k.kind == "open_ended" and "scientific_technical" in k.secondary
    assert estimate("Why do leaves change colour in autumn?").knowledge.kind == "open_ended"


def test_ambiguous_role_asks_a_specific_question():
    k = estimate("Who is the president?").knowledge
    assert k.kind == "ambiguous_factual" and "president" in k.clarification_question


def test_assessment_is_deterministic_and_rule_based():
    q = "Who painted the ceiling of the Sistine Chapel?"
    assert estimate(q).knowledge == estimate(q).knowledge
    src = (ROOT / "neuroroute" / "knowledge.py").read_text(encoding="utf-8")
    assert "Sistine" not in src and "Berlin" not in src  # general rules only, no question-specific entries


def test_knowledge_is_recorded_in_the_estimate_but_omitted_when_unset():
    from neuroroute.schemas import Estimate
    assert "knowledge" in estimate("Who wrote Emma?").model_dump()
    assert "knowledge" not in Estimate(difficulty=0.1).model_dump()


# ---------------------------------------------------------------- trusted references

def test_element_collection_is_complete_and_has_provenance():
    data = json.loads((ROOT / "data" / "references" / "elements.json").read_text(encoding="utf-8"))
    assert [e["number"] for e in data["elements"]] == list(range(1, 119))
    src = data["source"]
    assert src["url"] and src["data_url"] and src["retrieved"] and src.get("reuse")


def test_unit_collection_has_provenance_and_exactness_flags():
    data = json.loads((ROOT / "data" / "references" / "units.json").read_text(encoding="utf-8"))
    assert data["source"]["urls"] and data["source"]["retrieved"]
    by_id = {u["id"]: u for u in data["units"]}
    assert by_id["mile"]["exact"] and by_id["pound"]["exact"] and not by_id["us_gallon"]["exact"]


@pytest.mark.parametrize("q,answer", [
    ("Which element has the symbol Fe?", "Iron"),
    ("Which element has the symbol Cu?", "Copper"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("What is the symbol of potassium?", "K"),
    ("Which element has atomic number 79?", "Gold"),
    ("What is the atomic number of oxygen?", "8"),
    ("Gold's atomic number?", "79"),
])
def test_forward_and_reverse_element_lookups(q, answer):
    r = facts.lookup(q)
    assert r.status == "matched" and r.evidence.answer.startswith(answer)
    assert r.evidence.complete and r.evidence.source_urls and r.evidence.retrieved


def test_normalised_symbol_match_is_marked_as_an_assumption():
    r = facts.lookup("Which element has the symbol fe?")
    assert r.status == "matched" and not r.evidence.complete and r.evidence.assumptions


@pytest.mark.parametrize("q,status", [
    ("What element is CO?", "ambiguous"),            # a formula (C + O) or the symbol Co
    ("Which element has the symbol Qz?", "not_found"),
    ("Convert 3 tons to kilograms", "ambiguous"),     # short or metric ton
    ("Convert 4 ounces to liters", "ambiguous"),      # fluid or weight ounce
    ("Convert 5 kilograms to meters", "not_found"),   # incompatible dimensions
    ("What is the symbol for love?", "none"),         # not about a collection at all
])
def test_ambiguous_unsupported_and_unrecognised(q, status):
    assert facts.lookup(q).status == status


@pytest.mark.parametrize("q,value,exact", [
    ("How many kilometers are in 5 miles?", "8.04672", True),
    ("Convert 98.6 °F to Celsius", "37", True),
    ("Convert 100 °C to Fahrenheit", "212", True),
    ("Convert 10 kilograms to pounds", "22.0462", False),
    ("How many meters are in 3 feet?", "0.9144", True),
])
def test_unit_conversions(q, value, exact):
    ev = facts.lookup(q).evidence
    assert (ev.value, ev.exact) == (value, exact)


def test_reference_tool_contract():
    ok = facts.reference_tool("Which element has the symbol Fe?", [], domain="elements")
    assert ok.status == "ok" and ok.evidence.record_id == "elements.json#26"
    amb = facts.reference_tool("What element is CO?", [])
    assert amb.status == "error" and amb.error_kind == "ambiguous" and amb.clarification
    na = facts.reference_tool("Which element has the symbol Qz?", [])
    assert na.status == "not_applicable" and na.evidence is None


def test_references_work_offline(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("the trusted references must not touch the network")
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    assert facts.lookup("Which element has atomic number 26?").status == "matched"


@pytest.mark.parametrize("draft,outcome", [
    ("Iron.", "agrees"),
    ("The element with symbol Fe is iron.", "agrees"),
    ("Copper.", "contradicts"),
    ("It is not copper; it is iron.", "agrees"),       # a negated mention does not decide
    ("I am not sure which element that is.", "unclear"),
])
def test_entity_check_against_the_reference(draft, outcome):
    ev = facts.lookup("Which element has the symbol Fe?").evidence
    assert facts.check_entity(ev, draft)[0] == outcome


def test_symbol_check_is_case_sensitive():
    ev = facts.lookup("What is the chemical symbol for iron?").evidence
    assert facts.check_entity(ev, "The symbol is Fe.")[0] == "agrees"
    assert facts.check_entity(ev, "The symbol is Cu.")[0] == "contradicts"


# ---------------------------------------------------------------- word operators

@pytest.mark.parametrize("q,out", [
    ("What is 125 times 8?", "125 × 8 = 1000"),
    ("What is 18% of 250?", "18% of 250 = 45"),
    ("What is 12 squared?", "12 × 12 = 144"),
    ("What is 2 cubed?", "2 × 2 × 2 = 8"),
    ("Calculate 7 plus 5 minus 2", "7 + 5 - 2 = 10"),
    ("What is 1,250 multiplied by 4?", "1,250 × 4 = 5000"),
])
def test_word_operators(q, out):
    assert calculate(q, [], word_operators=True).output == out


@pytest.mark.parametrize("q", ["What is 3 times the age of my dog?", "What is 125 times 8 apples?",
                               "What is 125 times 8, and who invented the abacus?"])
def test_word_operators_never_read_a_fragment(q):
    assert word_expression(q) is None


def test_default_calculator_behaviour_is_unchanged():
    assert calculate("What is 125 times 8?", []).status == "not_applicable"


# ---------------------------------------------------------------- deterministic validation

@pytest.mark.parametrize("out,ok", [
    ("125 × 8 = 1000", True), ("125 × 8 = 1001", False), ("22 ÷ 7 ≈ 3.1428571429", True),
    ("22 ÷ 7 ≈ 3.15", False), ("(12 + 8) × 3 = 60", True), ("18% of 250 = 45", True), ("18% of 250 = 46", False),
])
def test_arithmetic_validation_detects_mismatches(out, ok):
    assert deterministic._validate_arithmetic(out)[0] is ok


@pytest.mark.parametrize("out,ok", [
    ("count = 100 (integers from 1 to 300 inclusive, 300 checked; counted if divisible by 4 or by 6 (once if by both))", True),
    ("count = 101 (integers from 1 to 300 inclusive, 300 checked; counted if divisible by 4 or by 6 (once if by both))", False),
    ("count = 19 (integers from 1 to 99 inclusive, 99 checked; counted if the digit 7 appears at least once in the decimal "
     "representation (each integer counts once))", True),
])
def test_count_validation_recounts_independently(out, ok):
    assert deterministic._validate_count(out)[0] is ok


@pytest.mark.parametrize("out,ok", [
    ("change = $28.90 (6 pens × $1.25 = $7.50; 4 notebooks × $3.40 = $13.60; total $21.10; paid $50)", True),
    ("change = $28.00 (6 pens × $1.25 = $7.50; 4 notebooks × $3.40 = $13.60; total $21.10; paid $50)", False),
    ("change = $28.90 (6 pens × $1.25 = $7.60; 4 notebooks × $3.40 = $13.60; total $21.20; paid $50)", False),
    ("sale price = $30 (price $40; − 25% of $40 = − $10)", True),
])
def test_money_validation_recomputes_every_step(out, ok):
    assert deterministic._validate_money(out)[0] is ok


def test_reference_validation_round_trips():
    ev = facts.lookup("How many kilometers are in 5 miles?").evidence
    assert all(ok for ok, _ in deterministic._validate_reference(ev))
    bad = ev.model_copy(update={"value": "8.1"})
    assert not all(ok for ok, _ in deterministic._validate_reference(bad))
    el = facts.lookup("Which element has the symbol Fe?").evidence
    assert all(ok for ok, _ in deterministic._validate_reference(el))
    wrong = el.model_copy(update={"answer": "Copper (symbol Cu, atomic number 29)"})
    assert not all(ok for ok, _ in deterministic._validate_reference(wrong))


def test_reference_without_provenance_fails_validation():
    ev = ReferenceEvidence(collection="elements", record_id="elements.json#26", question="x",
                           answer="Iron (symbol Fe, atomic number 26)", answer_kind="entity")
    assert not deterministic._validate_reference(ev)[0][0]


# ---------------------------------------------------------------- independent answers

@pytest.mark.parametrize("text", ['{"answer": "Canberra", "certain": true}', '```json\n{"answer": "1989", "certain": false}\n```'])
def test_independent_answer_parses(text):
    assert factcheck.parse(text).answer


@pytest.mark.parametrize("text", ["Canberra", '{"answer": "", "certain": true}', '{"answer": "x"}', '{"a": 1} extra'])
def test_malformed_independent_answers_are_rejected(text):
    with pytest.raises(factcheck.MalformedAnswer):
        factcheck.parse(text)


def test_independent_prompt_never_contains_a_draft():
    msgs = factcheck.messages("Which river flows through Vienna?")
    assert len(msgs) == 2 and msgs[1].content == "Question: Which river flows through Vienna?"


@pytest.mark.parametrize("q,draft,ans,certain,outcome", [
    ("In what year did the Berlin Wall fall?", "It fell in 1989.", "1989", True, "agree"),
    ("In what year did the Berlin Wall fall?", "It fell in 1991.", "1989", True, "conflict"),
    ("How many legs does a spider have?", "A spider has eight legs.", "8", True, "agree"),
    ("Which planet is closest to the Sun?", "Venus is the closest planet.", "Mercury", True, "conflict"),
    ("Who wrote the novel Persuasion?", "Jane Austen wrote it.", "Jane Austen", True, "agree"),
    ("Who wrote the novel Persuasion?", "Jane Austen wrote it.", "not sure", False, "unsupported"),
    # 2026-12-07: a place qualifying the name ("in the Himalayas") is no longer a rival answer (the draft is right);
    # a coordinated alternative still leaves the conclusion unclear.
    ("What is the tallest mountain on Earth?", "Mount Everest, in the Himalayas.", "Everest (Chomolungma)", True,
     "agree"),
    ("What is the tallest mountain on Earth?", "Mount Everest or K2, in the Himalayas.", "Everest (Chomolungma)", True,
     "inconclusive"),
])
def test_conservative_comparison(q, draft, ans, certain, outcome):
    assert factcheck.compare(q, draft, factcheck.IndependentAnswer(ans, certain))[0] == outcome
