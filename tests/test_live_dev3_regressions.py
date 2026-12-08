"""Defects found by the 2026-12-07 M6 live first pass (factual-consistency milestone), fixed generically, with
paired controls. The live texts are reproduced verbatim where they exposed the defect.

1. PREMISE DENIAL (a false-release vulnerability). The independent answerer is told "If the question assumes
   something false, say so"; it did: "The premise is false; Bell invented telephone in 1876." That meta-level
   denial was not read as denying the question's proposition, so the numbers path matched the year and accepted
   a draft that ASSUMED the false premise ("Thomas Edison invented the telephone in 1876."). Now a premise denial
   is a denial of P; the rest of its clause is read on (its complement, "the false premise THAT ...", is not).
2. RELATIONAL PHRASE (unnecessary withholding). "No. ... he lived long before the discovery of penicillin" was read
   as asserting the discovery, so a correct "No" draft "contradicted itself". Only a clause's main part can state P.
3. PREDICATE HEAD (unnecessary withholding). "Edison worked on telephone improvements" shares only the object of
   "did Edison invent the telephone"; it does not state P. A statement of P must include the predicate's head.
4. PRECISION (unnecessary withholding). "approximately 299,792 km/s" against "299,792.458 km/s" was "approximate".
   A whole number that is the correct rounding of the precise value (within 0.1%) now agrees; two whole numbers
   (years, counts) must still match exactly.

    py -m pytest -q -p no:cacheprovider tests/test_live_dev3_regressions.py
"""
import pytest

from neuroroute import factcheck
from neuroroute.factcheck import IndependentAnswer
from test_factual_reliability_suite import ask
from test_knowledge_aware_scenarios import ind

EDISON_WH = "In which year did Thomas Edison invent the telephone?"
EINSTEIN_WH = "When did Albert Einstein win the Nobel Prize for his theory of relativity?"
EDISON_YN = "Did Thomas Edison invent the telephone?"
NEWTON = "Did Isaac Newton discover penicillin?"
GANDHI = "Did Mahatma Gandhi win a Nobel Prize?"
LIGHT = "What is the speed of light in a vacuum in kilometres per second?"
MERCURY = "What is the boiling point of mercury in Celsius?"
PREMISE_FALSE = "The premise is false; Bell invented telephone in 1876."
LIVE_F2 = ("Thomas Edison did **not** invent the telephone. The telephone was invented by Alexander Graham Bell in "
           "**1876**. Edison worked on telephone improvements and related technologies, but the original invention "
           "is credited to Bell.")
LIVE_Y1 = ("No. Isaac Newton (1643-1727) was a physicist and mathematician, and he lived long before the discovery of "
           "penicillin. Penicillin was first identified by Alexander Fleming in 1928, well over 150 years after "
           "Newton's death.")

CASES = [
    # (id, question, draft, independent answer, expected outcome)
    # 1. premise denial: drafts that assume the premise are conflicts, whatever the independent phrasing
    ("pd01", EDISON_WH, "Thomas Edison invented the telephone in 1876.", PREMISE_FALSE, "conflict"),
    ("pd02", EDISON_WH, "Edison invented it in 1876.", PREMISE_FALSE, "conflict"),
    ("pd03", EDISON_WH, "1876.", PREMISE_FALSE, "conflict"),
    ("pd04", EDISON_WH, "Thomas Edison invented the telephone in 1876.",
     "False premise: Bell invented it in 1876.", "conflict"),
    ("pd05", EDISON_WH, "Thomas Edison invented the telephone in 1876.",
     "The question assumes something false; Bell, 1876.", "conflict"),
    ("pd06", EINSTEIN_WH, "Einstein won the Nobel Prize for relativity in 1921.",
     "The premise is false: he won in 1921 for the photoelectric effect.", "conflict"),
    ("pd07", EINSTEIN_WH, "In 1921.", "The premise is false: he won in 1921 for the photoelectric effect.",
     "conflict"),
    # ... paired controls: drafts that deny the premise agree, or are re-drafted when they add unchecked detail
    ("pd08", EDISON_WH, "Edison did not invent the telephone.", PREMISE_FALSE, "agree"),
    ("pd09", EINSTEIN_WH, "He did not win it for relativity.",
     "The premise is false: he won in 1921 for the photoelectric effect.", "agree"),
    ("pd10", EDISON_WH, LIVE_F2, PREMISE_FALSE, "unverified_detail"),
    ("pd11", GANDHI, "No; the question rests on the false premise that he won it.", "No.", "agree"),
    ("pd12", GANDHI, "No. It is a common myth that he won it.", "No.", "agree"),
    # 2. relational phrase
    ("rp01", NEWTON, LIVE_Y1, "No, penicillin was discovered by Alexander Fleming.", "unverified_detail"),
    ("rp02", NEWTON, "No. He lived long before the discovery of penicillin.",
     "No, he lived long before the discovery of penicillin.", "agree"),
    ("rp03", NEWTON, "No. He discovered penicillin before 1700.", "No.", "conflict"),       # control: main clause
    ("rp04", NEWTON, "Yes. He lived long before the discovery of penicillin.", "No.", "conflict"),
    # 3. predicate head
    ("ph01", EDISON_YN, "No. Edison worked on telephone improvements.", "No, Bell invented it.", "unverified_detail"),
    ("ph02", EDISON_YN, "No. Edison invented the telephone in 1876.", "No, Bell invented it.", "conflict"),
    ("ph03", EDISON_YN, "Yes. Edison worked on telephone improvements.", "No, Bell invented it.", "conflict"),
    # 4. precision
    ("nu01", LIGHT, "The speed of light in a vacuum is approximately **299,792 kilometres per second**.",
     "299,792.458 km/s", "agree"),
    ("nu02", MERCURY, "Mercury boils at 357 °C.", "356.73 °C", "agree"),
    ("nu03", MERCURY, "Mercury boils at about 357.7 °C.", "356.73 °C", "inconclusive"),    # live C1: wrong value
    ("nu04", LIGHT, "About 299,800 km/s.", "299,792.458 km/s", "inconclusive"),
    ("nu05", "In which year did Einstein receive the Nobel Prize?", "In 1922.", "1921", "conflict"),
    ("nu06", "What is the pH of human blood?", "About 7.", "7.4", "conflict"),       # unchanged: 5% off
]


@pytest.mark.parametrize("cid,q,draft,ans,want", CASES, ids=[c[0] for c in CASES])
def test_live_dev3_comparison(cid, q, draft, ans, want):
    got, how = factcheck.compare(q, draft, IndependentAnswer(ans, True))
    assert got == want, how


def test_the_vulnerability_end_to_end_through_post_ask(monkeypatch):
    """The false-premise draft is never released, whatever the draft retries say."""
    t, prov = ask(EDISON_WH, ("Thomas Edison invented the telephone in 1876.",) * 3, (ind(PREMISE_FALSE),),
                  monkeypatch)
    assert t["status"] != "complete" and not t.get("answer")
    assert (t.get("knowledge_verification") or {}).get("outcome") == "conflict"
    assert len(prov.calls) <= 3


def test_a_premise_denying_draft_is_released_concisely(monkeypatch):
    """The live F2 draft adds unchecked detail: it is re-drafted, and the concise denial is released."""
    t, prov = ask(EDISON_WH, (LIVE_F2, "Thomas Edison did not invent the telephone."), (ind(PREMISE_FALSE),),
                  monkeypatch)
    assert t["status"] == "complete" and "not invent" in t["answer"] and "improvements" not in t["answer"]
    assert t["knowledge_verification"]["outcome"] == "agree" and len(prov.calls) <= 3


def test_the_newton_yes_no_explanation_is_not_a_contradiction(monkeypatch):
    t, prov = ask(NEWTON, (LIVE_Y1, "No."), (ind("No, penicillin was discovered by Alexander Fleming."),),
                  monkeypatch)
    assert t["status"] == "complete" and t["answer"].strip().startswith("No")
    assert len(prov.calls) <= 3
