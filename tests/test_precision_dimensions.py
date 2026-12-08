"""Compound attributes, dimension-aware comparisons and calculation vs display precision (2026-12-07, second
independent review). Every API case runs the real POST /ask handler, reliable profile, SCRIPTED provider replies.

M1 reproduced the reviewer's findings before any production change (neuroroute_eval_logs/precision-dimensions/
m1_before.json):
  A  "What is the symbol for gold and its melting point?" + draft "Au."  -> complete, retrieved_evidence, 1 call
  B  "Convert 1 kilogram to grams and is it hotter than 500 grams?"    -> "Yes: 1000 grams is hotter ...", 0 calls
  C  "Convert 1 kilogram to pounds and is it more than 2.20462 pounds?" -> "No" (1 kg = 2.2046226218... lb)
"""
import pytest

from test_knowledge_aware_scenarios import Scripted, _api, ind

# ---------------------------------------------------------------- M1: the reviewer's findings


@pytest.mark.parametrize("q", ["What is the symbol for gold and its melting point?",
                               "What is the symbol for gold and its discovery date?"])
def test_defect_a_symbol_evidence_does_not_cover_a_second_attribute(q, monkeypatch):
    prov = Scripted(("Au.",) * 4, (ind("1064 degrees Celsius"),) * 2)
    t = _api(q, "reliable", prov, monkeypatch)
    assert not (t["status"] == "complete" and t["answer"].strip() == "Au."), (t["status"], t["answer"])
    assert (t.get("assessment") or {}).get("evidence") != "retrieved_evidence"
    parts = [c["part"] for c in ((t.get("assessment") or {}).get("coverage") or {}).get("parts", [])]
    assert len(parts) == 2, parts


@pytest.mark.parametrize("q,word", [("Convert 1 kilogram to grams and is it hotter than 500 grams?", "hotter"),
                                    ("Convert 2 kilometers to meters and is it heavier than 1000 meters?", "heavier")])
def test_defect_b_a_comparison_of_the_wrong_dimension_is_never_answered(q, word, monkeypatch):
    prov = Scripted(("Yes.",) * 4, (ind("yes"),) * 2)
    t = _api(q, "reliable", prov, monkeypatch)
    assert word not in t["answer"] and "Yes" not in t["answer"], t["answer"]
    assert t["status"] == "needs_clarification" and prov.calls == [], (t["status"], prov.calls)
    assert word in (t.get("clarification") or {}).get("question", "")


def test_defect_c_more_than_uses_the_exact_conversion(monkeypatch):
    prov = Scripted(("x",) * 4)
    t = _api("Convert 1 kilogram to pounds and is it more than 2.20462 pounds?", "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and prov.calls == [], (t["status"], t["answer"])
    assert "2. Yes:" in t["answer"] and "2.2046226" in t["answer"], t["answer"]


def test_defect_c_compare_with_is_not_equal(monkeypatch):
    prov = Scripted(("x",) * 4)
    t = _api("Convert 1 kilogram to pounds and compare it with 2.20462 pounds.", "reliable", prov, monkeypatch)
    assert t["status"] == "complete" and "equal" not in t["answer"], t["answer"]
    assert "2.20462 pounds is less than" in t["answer"] and "2.2046226" in t["answer"], t["answer"]
