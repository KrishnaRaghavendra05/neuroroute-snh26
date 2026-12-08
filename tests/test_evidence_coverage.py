"""Evidence coverage for compound questions (independent review, 2026-12-07).

A trusted record that answers ONE part of a question must never validate the rest of the draft: a missing
part, or an unsupported claim beside the supported one, keeps the draft from release. Every case runs the
real pipeline (POST /ask or estimator -> planner -> executor -> confidence) with SCRIPTED provider replies."""
import pytest

from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway
from neuroroute.planning import plan_request
from test_knowledge_aware_scenarios import PROFILES, S, TOOLS, Scripted, _api, ind, kinds, run

# Knowledge checks with zero-call completion off: every question reaches a model draft (the coverage checks).
NO_ZERO_CALL = PROFILES["reliable"].__class__(**{**PROFILES["reliable"].__dict__, "completion_policy": "model"})


def run_with(q, policies, prov):
    est = estimate(q)
    plan = plan_request(est, "auto", lambda t: S.tiers[t], policies)
    return execute(Gateway(prov, S), q, plan, tools=TOOLS, estimate=est), prov

IRON = "What is the symbol for iron and who discovered it?"
KG = "Convert 5 kilograms to grams and compare it with 12 pounds."


# ---------------------------------------------------------------- M1: the reproduced production defects

@pytest.mark.parametrize("draft", ["Fe.", "Fe. It was discovered by Albert Einstein."],
                         ids=["draft_a_symbol_only", "draft_b_unsupported_discoverer"])
def test_api_symbol_evidence_does_not_validate_the_whole_answer(draft, monkeypatch):
    prov = Scripted((draft,) * 4, (ind("No single discoverer; iron was known in antiquity"),) * 2)
    t = _api(IRON, "reliable", prov, monkeypatch)
    assert t["status"] != "complete" and t["answer"] == "", (t["status"], t["answer"], t["assessment"])
    assert (t.get("assessment") or {}).get("evidence") != "retrieved_evidence"


def test_api_conversion_without_the_comparison_is_not_released(monkeypatch):
    """The reliable profile now answers BOTH parts locally with zero calls (the unit table converts 12 pounds); the
    one-part answer is never what is released."""
    prov = Scripted(("5 kilograms is 5000 grams.",) * 4, (ind("12 pounds is heavier"),) * 2)
    t = _api(KG, "reliable", prov, monkeypatch)
    assert t["answer"] != "5 kilograms is 5000 grams." and prov.calls == [], (t["status"], t["answer"])
    assert t["status"] == "complete" and "5000 grams" in t["answer"] and "12 pounds" in t["answer"]


def test_conversion_draft_without_the_comparison_is_not_released_on_the_model_path():
    """The original defect path (a model draft answering part 1 only), with zero-call completion off."""
    t, prov = run_with(KG, NO_ZERO_CALL, Scripted(("5 kilograms is 5000 grams.",) * 4))
    assert t.status != "complete" and t.answer == "", (t.status, t.answer)
    assert "incomplete answer: part 2" in t.stop_reason


# ---------------------------------------------------------------- M2: the parts and the coverage rules

@pytest.mark.parametrize("q,parts", [
    (IRON, ["What is the symbol for iron", "who discovered it"]),
    (KG, ["Convert 5 kilograms to grams", "compare it with 12 pounds"]),
    ("Convert 100 F to C and 0 C to F", ["Convert 100 F to C", "0 C to F"]),
    ("What is the symbol for gold and the symbol for silver?", ["What is the symbol for gold", "the symbol for silver"]),
    ("What is the capital of France? And what is its population?",
     ["What is the capital of France", "what is its population"]),
    ("Who wrote Pride and Prejudice?", ["Who wrote Pride and Prejudice"]),
    ("What is the difference between Fe and Cu?", ["What is the difference between Fe and Cu"]),
    ("How many numbers from 1 to 100 are divisible by 4 or 6?", ["How many numbers from 1 to 100 are divisible by 4 or 6"]),
    ("A shirt costs $20 and is 25% off. What is the sale price?", ["What is the sale price"]),
    ("Which element has the symbol Fe? It is copper.", ["Which element has the symbol Fe"]),
    ("How many grams are in 2 pounds, and in 3 pounds?", ["How many grams are in 2 pounds", "in 3 pounds"]),
])
def test_requested_parts(q, parts):
    from neuroroute.parts import split_parts
    assert split_parts(q) == parts


def test_independent_parts_prompt_lists_only_the_parts_without_local_evidence():
    from neuroroute import coverage, factcheck
    assert coverage.independent_parts(IRON) == ["who discovered it"]
    assert coverage.independent_parts("Convert 100 F to C and 0 C to F") == []
    msgs = factcheck.messages_parts(IRON, ["who discovered it"])
    assert msgs[0].content == factcheck.INDEPENDENT_PARTS_SYSTEM and "1. who discovered it" in msgs[1].content
    assert "draft" not in msgs[1].content.lower()


def test_parse_parts_needs_one_answer_per_part():
    from neuroroute import factcheck
    two = '{"answers": [{"answer": "A", "certain": true}, {"answer": "B", "certain": false}]}'
    assert [a.answer for a in factcheck.parse_parts(two, 2)] == ["A", "B"]
    assert factcheck.parse_parts('{"answer": "A", "certain": true}', 1)[0].answer == "A"
    for bad, n in ((two, 3), ('{"answer": "A", "certain": true}', 2), ("A and B", 2), ('{"answers": [1, 2]}', 2)):
        with pytest.raises(factcheck.MalformedAnswer):
            factcheck.parse_parts(bad, n)


# ---------------------------------------------------------------- M4: performance and behaviour protected

@pytest.mark.parametrize("profile", ["standard", "optimized"])
def test_standard_and_optimized_do_not_act_on_coverage(profile):
    """These profiles never ran the trusted reference or the knowledge check (knowledge_aware is a no-op), so the
    defect's false 'retrieved_evidence' label never arose there: their routes, calls and labels are unchanged."""
    t, prov = run(IRON, profile, Scripted(("Fe. It was discovered by Albert Einstein.",) * 3, (), ()))
    assert t.plan.knowledge_check is None and t.assessment.coverage is None
    assert not any(s.step.tool == "trusted_reference" for s in t.steps if s.step.kind == "tool")
    assert t.assessment.evidence != "retrieved_evidence"


def test_the_compound_check_is_budgeted_explicitly_and_only_when_needed():
    base = PROFILES["optimized"]

    def plan(q, policies):
        return plan_request(estimate(q), "auto", lambda t: S.tiers[t], policies)
    # a factual part with no local answer: the one independent call is added to the plan's own budget
    for q in ("Convert 5 kilograms to grams, and who defined the kilogram?",
              "Name the largest planet and give its number of moons."):
        p = plan(q, NO_ZERO_CALL)
        assert p.knowledge_check == "independent_answer"
        assert p.budget.max_model_calls == plan(q, base).budget.max_model_calls + 1
    # every part answered locally (or open-ended): no extra call is planned
    for q in ("Convert 3 miles to kilometers and 20 C to F.", "What is 125 times 8? Explain your steps.", KG):
        p = plan(q, NO_ZERO_CALL)
        assert p.knowledge_check is None and p.budget.max_model_calls == plan(q, base).budget.max_model_calls


def test_calls_never_exceed_the_plan_budget():
    for q, drafts in ((IRON, ("Fe.",) * 5), (KG, ("5 kilograms is 5000 grams.",) * 5),
                      ("Who wrote Hamlet and when was it first performed?", ("Shakespeare.",) * 5)):
        t, prov = run_with(q, NO_ZERO_CALL, Scripted(drafts, (ind("x"),) * 3))
        assert len(prov.calls) == t.budget.model_calls_used <= t.budget.limits.max_model_calls


def test_open_ended_compound_from_live_ask_is_cross_checked_part_by_part():
    """A saved Live Ask development question that the splitter treats as compound (the only one in ~100)."""
    q = "Why does the sky look blue during the day? Name the type of scattering involved."
    draft = ("The sky looks blue because air molecules scatter short blue wavelengths more strongly than red ones. "
             "This is Rayleigh scattering.")
    t, prov = run(q, "reliable", Scripted((draft,), (ind("Rayleigh scattering"),)))
    assert t.status == "complete" and t.answer == draft and kinds(prov) == ["draft", "independent"]
    assert [p.status for p in t.assessment.coverage.parts] == ["addressed", "addressed"]
    t, _ = run(q, "reliable", Scripted((draft.replace("Rayleigh", "Mie"),), (ind("Rayleigh scattering"),)))
    assert t.status != "complete"


def test_high_risk_compound_keeps_its_verifier_and_no_extra_check():
    q = "Is it safe to take ibuprofen with warfarin? Explain the risk."
    draft = "Not without medical advice: ibuprofen raises the bleeding risk of warfarin. Ask your clinician."
    t, prov = run(q, "reliable", Scripted((draft,), (), ('{"verdict": "supported", "reason": "consistent"}',)))
    assert "independent" not in kinds(prov) and t.plan.knowledge_check is None
    assert t.status == "complete", (t.status, t.stop_reason)


def test_live_ask_explains_a_withheld_compound_answer():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_view
    t, _ = run_with(IRON, NO_ZERO_CALL, Scripted(("Fe. It was discovered by Albert Einstein.",),
                                                 (ind("No single discoverer"),)))
    row = live_view.coverage_row(t.model_dump())
    assert row[0] == "Evidence coverage" and row[1].startswith("incomplete")
    assert "answered and backed by trusted reference elements.json#26" in row[1]
    assert "who discovered it': answered; independent check: conflict" in row[1]
    rows = dict(live_view.knowledge_rows(t.model_dump()))
    assert rows["Evidence coverage"] == row[1]
    t, _ = run_with(IRON, NO_ZERO_CALL, Scripted(("Fe.",) * 3, (ind("No single discoverer"),)))
    assert "who discovered it': NOT ANSWERED" in live_view.coverage_row(t.model_dump())[1]
    assert live_view.EVIDENCE_TEXT["partial_evidence"].startswith("Partly supported")


# ---------------------------------------------------------------- live development finding (2026-12-07)

POTASSIUM = "What is the symbol for potassium and what is its atomic number?"


def test_a_later_part_referring_back_with_its_uses_the_first_parts_element(monkeypatch):
    """Live: part 2 ("what is its atomic number") was cross-checked by a second model although the element table
    answers it once "its" is read as potassium. Now both parts are source-backed and answered with zero calls."""
    from neuroroute import coverage
    ps = coverage.question_parts(POTASSIUM)
    assert [p.source for p in ps] == ["trusted_reference"] * 2 and ps[1].text == "what is its atomic number"
    assert ps[1].evidence.answer.startswith("19 ") and coverage.independent_parts(POTASSIUM) == []
    prov = Scripted(("K, atomic number 19.",) * 4)
    t = _api(POTASSIUM, "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and prov.calls == [], (t["status"], t["answer"])
    assert "K (Potassium" in t["answer"] and "19 (Potassium" in t["answer"]


@pytest.mark.parametrize("q,draft", [(POTASSIUM, "K. Its atomic number is 20."),
                                     (POTASSIUM, "K."),
                                     ("What is the atomic number of potassium and what is its symbol?",
                                      "19. Its symbol is Ka.")])
def test_resolved_part_still_checks_the_draft(q, draft):
    t, _ = run_with(q, NO_ZERO_CALL, Scripted((draft,) * 4))
    assert t.status != "complete" and t.answer == "", (t.status, t.answer)


@pytest.mark.parametrize("q", ["What is the symbol for iron and who discovered it?",
                               "Which element has the symbol Sn, and what is it commonly used for?",
                               "What is the symbol for potassium and what is its melting point?",
                               "What is the capital of France? And what is its population?"])
def test_pronoun_resolution_never_invents_evidence(q):
    from neuroroute import coverage
    assert coverage.question_parts(q)[1].source is None


@pytest.mark.parametrize("q,parts", [
    ("Who painted the Mona Lisa and in which museum is it displayed?",
     ["Who painted the Mona Lisa", "in which museum is it displayed"]),
    ("What is the boiling point of water and at what temperature does it freeze?",
     ["What is the boiling point of water", "at what temperature does it freeze"]),
    ("In which year did the Second World War end?", ["In which year did the Second World War end"]),
    ("I want tea with milk and with sugar.", ["I want tea with milk and with sugar"]),
])
def test_a_follow_up_request_may_start_with_a_preposition(q, parts):
    """Live: "... and in which museum is it displayed?" was read as ONE request, so the two-part independent
    answer only "roughly matched" the draft and a correct answer was withheld."""
    from neuroroute.parts import split_parts
    assert split_parts(q) == parts


SODIUM = "Which element has the symbol Na and who first isolated it?"


def test_the_element_it_refers_to_is_not_a_rival_candidate():
    """Live: "Sodium was first isolated by Sir Humphry Davy" was inconclusive ("more than one candidate: Davy,
    Sodium") because part 2 names sodium only as "it"."""
    good = "The symbol Na belongs to sodium (atomic number 11). Sodium was first isolated by Sir Humphry Davy in 1807."
    t, _ = run_with(SODIUM, NO_ZERO_CALL, Scripted((good,) * 4, (ind("Sir Humphry Davy"),) * 2))
    assert t.status == "complete" and t.assessment.evidence == "partial_evidence", t.assessment.reasons
    bad = "Sodium. Sodium was first isolated by Marie Curie."
    t, _ = run_with(SODIUM, NO_ZERO_CALL, Scripted((bad,) * 4, (ind("Sir Humphry Davy"),) * 2))
    assert t.status != "complete" and t.answer == ""


MUSEUM = "Who painted the Mona Lisa and in which museum is it displayed?"
DAVY = "Which element has the symbol Na and who first isolated it? who first isolated Sodium"


@pytest.mark.parametrize("q,draft,answer,outcome", [
    # live: correct drafts withheld because a place or a title beside the name counted as a rival answer
    (MUSEUM, "it is on display at the **Louvre Museum** in Paris.", "Louvre Museum", "agree"),
    (DAVY, "Sodium was first isolated by the English chemist **Sir Humphry Davy** in 1807.", "Sir Humphry Davy",
     "agree"),
    ("Who invented the telephone?", "It was invented by the Scottish inventor Alexander Graham Bell.",
     "Alexander Graham Bell", "agree"),
    # still competing: coordinated, rejected, unrelated or further apart
    (MUSEUM, "it is on display at the Louvre in Paris or the Prado in Madrid.", "Louvre Museum", "inconclusive"),
    (MUSEUM, "it is on display at the Prado in Madrid.", "Louvre Museum", "conflict"),
    (DAVY, "Sodium was first isolated by Faraday and Sir Humphry Davy in 1807.", "Sir Humphry Davy", "conflict"),
    (DAVY, "Sodium was first isolated by Faraday, not Sir Humphry Davy.", "Sir Humphry Davy", "conflict"),
    ("Who invented the telephone?", "The Edison company hired Bell.", "Alexander Graham Bell", "inconclusive"),
    ("Who invented the telephone?", "Gray beat Bell to the patent office.", "Alexander Graham Bell", "inconclusive"),
    ("Who invented the telephone?", "It was invented by Antonio Meucci in Florence.", "Alexander Graham Bell",
     "conflict"),
])
def test_a_place_or_title_qualifying_the_name_is_not_a_rival(q, draft, answer, outcome):
    from neuroroute import factcheck
    got = factcheck.compare(q, draft, factcheck.parse('{"answer": "%s", "certain": true}' % answer))
    assert got[0] == outcome, got
