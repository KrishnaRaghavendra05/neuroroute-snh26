"""Shared vocabulary is not agreement (reviewer reproductions, 2026-12-07 final checkpoint).

Through the real POST /ask pipeline (reliable profile, scripted provider). Before the fix, A1, A2 and B1 were
released as complete model_cross_check answers: a supporting statement counted as established when its words were
a subset of the independent answer's words ("France is in Paris" vs "Paris is in France"), and a clause made only
of the question's words counted as a restatement of the question. Now a supporting statement is established only
by an independent statement with the same words IN THE SAME ORDER (passive "X was invented by Y" read as "Y
invented X") and the same negation; the same statement negated is a conflict. Anything else is unverified detail:
never certified, re-drafted to the concise answer within the budget, or withheld.

    py -m pytest -q -p no:cacheprovider tests/test_semantic_agreement.py
"""
import pytest

from neuroroute import factcheck
from neuroroute.factcheck import IndependentAnswer
from test_factual_reliability_suite import ask
from test_knowledge_aware_scenarios import ind

PARIS = "Is Paris the capital of France?"
EDISON = "Did Thomas Edison invent the telephone?"

REPRO = [
    # (id, question, draft, independent, outcome, released when every draft is this one)
    ("A1", PARIS, "Yes. France is in Paris.", "Yes. Paris is in France.", "unverified_detail", False),
    ("A2", PARIS, "Yes. France is the capital of Paris.", "Yes. Paris is the capital of France.", "unverified_detail",
     False),
    ("A3", PARIS, "Yes. Paris is in France.", "Yes. Paris is in France.", "agree", True),
    ("B1", EDISON, "No. Alexander Graham Bell did not invent the telephone.",
     "No. Alexander Graham Bell invented the telephone.", "conflict", False),
    ("B2", EDISON, "No. Thomas Edison invented the telephone.", "No. Alexander Graham Bell invented the telephone.",
     "conflict", False),
]


@pytest.mark.parametrize("rid,q,draft,ans,outcome,released", REPRO, ids=[r[0] for r in REPRO])
def test_comparator(rid, q, draft, ans, outcome, released):
    got, how = factcheck.compare(q, draft, IndependentAnswer(ans, True))
    assert got == outcome, how


@pytest.mark.parametrize("rid,q,draft,ans,outcome,released", REPRO, ids=[r[0] for r in REPRO])
def test_post_ask_never_releases_the_reversed_or_negated_detail(rid, q, draft, ans, outcome, released, monkeypatch):
    t, prov = ask(q, (draft,) * 3, (ind(ans),), monkeypatch)
    assert (t["status"] == "complete") == released, (t["status"], t.get("stop_reason"))
    kv = t.get("knowledge_verification") or {}
    if released:
        assert t["answer"] == draft and kv.get("outcome") == "agree"
        assert t["assessment"]["evidence"] == "model_cross_check"
    else:
        assert not t.get("answer") and kv.get("outcome") == outcome
    assert len(prov.calls) <= 4                       # the reliable budget: 3 calls + the independent check


@pytest.mark.parametrize("rid,q,draft,ans,concise", [
    ("A1", PARIS, "Yes. France is in Paris.", "Yes. Paris is in France.", "Yes."),
    ("A2", PARIS, "Yes. France is the capital of Paris.", "Yes. Paris is the capital of France.", "Yes."),
])
def test_an_unverified_detail_is_re_drafted_to_the_concise_answer(rid, q, draft, ans, concise, monkeypatch):
    """The existing, recorded re-draft mechanism: the draft is never edited; a new concise draft is checked."""
    t, prov = ask(q, (draft, concise), (ind(ans),), monkeypatch)
    assert t["status"] == "complete" and t["answer"] == concise
    retry = [s for s in t["steps"] if "unverified" in (s.get("trigger") or "") or "does not establish"
             in (s.get("trigger") or "")]
    assert retry, "the re-draft and its reason are recorded in the trace"
