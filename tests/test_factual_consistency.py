"""Factual-answer consistency (reliable profile): agreement on yes/no settles the DIRECT answer only.

The reviewer's findings (2026-12-07): with the independent answer "No." (or "Yes."), the polarity fallback read only
the draft's first sentence, so "No. He won it in 1920." and "Yes. It is in Germany." were released as
cross-checked. Every case here runs the real POST /ask handler, reliable profile, scripted provider and the real
independent-verification pipeline (no network). The draft is offered again on every attempt, so a re-draft repeats it.

    py -m pytest -q -p no:cacheprovider tests/test_factual_consistency.py
"""
import pytest

from test_knowledge_aware_scenarios import Scripted, _api, ind

GANDHI = "Did Mahatma Gandhi win a Nobel Prize?"
PARIS = "Is Paris the capital of France?"


def ask(q, draft, answer, monkeypatch, drafts=None):
    prov = Scripted(drafts or (draft,) * 4, (ind(answer),) * 2)
    t = _api(q, "reliable", prov, monkeypatch)
    return t, prov


# ---- M1: the reviewer's cases ----------------------------------------------------------------------------------

@pytest.mark.parametrize("draft", ["No. He never won a Nobel Prize."])
def test_a_consistent_denial_is_released(draft, monkeypatch):
    t, prov = ask(GANDHI, draft, "No.", monkeypatch)
    assert t["status"] == "complete" and t["answer"] == draft
    assert t["assessment"]["evidence"] == "model_cross_check" and len(prov.calls) == 2


@pytest.mark.parametrize("draft", ["No. He won it in 1920.", "No. He won it twice.", "No, he won it in 1920."])
def test_a_no_followed_by_a_contradicting_claim_is_never_released(draft, monkeypatch):
    t, prov = ask(GANDHI, draft, "No.", monkeypatch)
    assert t["status"] != "complete" and not t.get("answer")
    assert t["knowledge_verification"]["outcome"] == "conflict"
    assert "contradict" in t["knowledge_verification"]["detail"]


def test_a_bare_yes_is_released(monkeypatch):
    t, prov = ask(PARIS, "Yes.", "Yes.", monkeypatch)
    assert t["status"] == "complete" and t["answer"] == "Yes."
    assert t["assessment"]["evidence"] == "model_cross_check"


def test_yes_with_a_contradicting_restatement_is_never_released(monkeypatch):
    """CHANGED (checkpoint M2): still never released, but reported as an unverified claim rather than as a denial of
    "Paris is the capital of France" (sharing its words does not make it one)."""
    t, prov = ask(PARIS, "Yes. It is not in France.", "Yes.", monkeypatch)
    assert t["status"] != "complete" and not t.get("answer")
    assert t["knowledge_verification"]["outcome"] == "unverified_detail"


def test_yes_with_an_unverified_extra_claim_is_never_released_as_verified(monkeypatch):
    """'It is in Germany' is not established by a bare 'Yes.': it is unverified detail, not a contradiction. The
    reliable profile asks once for a concise answer within the budget; a draft that repeats it is withheld."""
    t, prov = ask(PARIS, "Yes. It is in Germany.", "Yes.", monkeypatch)
    assert t["status"] != "complete" and not t.get("answer")
    assert t["knowledge_verification"]["outcome"] == "unverified_detail"
    assert sum(k == "draft" for k, _ in prov.calls) == 2           # the first draft and one concise re-draft


def test_an_unverified_detail_is_dropped_by_a_concise_redraft(monkeypatch):
    t, prov = ask(PARIS, None, "Yes.", monkeypatch, drafts=("Yes. It is in Germany.", "Yes, Paris is the capital of France."))
    assert t["status"] == "complete" and t["answer"] == "Yes, Paris is the capital of France."
    assert t["assessment"]["evidence"] == "model_cross_check"
    assert [k for k, _ in prov.calls] == ["draft", "independent", "draft"]
