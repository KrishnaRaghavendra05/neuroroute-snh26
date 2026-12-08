"""Regression tests for false cross-check agreement (independent review, 2026-12-07).

A draft that names the independent answer only as a REJECTED alternative ("1991, not 1989") must never count as
agreement. Every case runs the real reliable-profile pipeline (estimator, planner, executor, confidence) with
SCRIPTED provider replies; no reply comes from a model."""
import pytest

from test_knowledge_aware_scenarios import Scripted, ind, kinds, run

BERLIN = "In what year did the Berlin Wall fall?"
BUDAPEST = "Which river flows through Budapest?"


@pytest.mark.parametrize("q,draft,answer", [
    (BERLIN, "It fell in 1991, not 1989.", "1989"),
    (BUDAPEST, "It is the Rhine, not the Danube.", "Danube"),
], ids=["berlin_rejected_alternative", "budapest_rejected_alternative"])
def test_rejected_alternative_is_not_agreement(q, draft, answer):
    t, prov = run(q, "reliable", Scripted((draft,), (ind(answer),)))
    assert kinds(prov) == ["draft", "independent"]
    assert t.status != "complete" and t.answer == "", (t.status, t.answer, t.assessment.reasons)
    assert t.assessment.evidence != "model_cross_check"
    assert any("independent check conflict" in r for r in t.assessment.reasons), t.assessment.reasons


@pytest.mark.parametrize("q,draft,answer", [
    (BERLIN, "It fell in 1989, not 1991.", "1989"),
    (BUDAPEST, "It is the Danube, not the Rhine.", "Danube"),
], ids=["berlin_inverse_control", "budapest_inverse_control"])
def test_inverse_control_agrees(q, draft, answer):
    t, prov = run(q, "reliable", Scripted((draft,), (ind(answer),)))
    assert kinds(prov) == ["draft", "independent"]
    assert t.status == "complete" and t.answer == draft
    assert t.assessment.evidence == "model_cross_check"
