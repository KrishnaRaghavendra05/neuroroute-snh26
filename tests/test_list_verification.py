"""List verification (EXPERIMENTAL knowledge_checks_scoped): a list may agree only when the draft asserts every
independent item and nothing else. Written before the fix, from an independently reproduced false agreement:
"Belgium, Netherlands, Luxembourg and france" and a bullet "Luxembourg and France" were accepted.
Synthetic cases only; the item names are data, the checker knows no list."""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from neuroroute import factcheck
from neuroroute.api import app, get_gateway_provider
from neuroroute.models.gateway import Gateway

Q = "Which countries form Benelux?"
IND = factcheck.IndependentAnswer("Belgium, Netherlands, Luxembourg", True)
Q2 = "Which countries share a land border with Oman?"
IND2 = factcheck.IndependentAnswer("Saudi Arabia, United Arab Emirates, Yemen", True)


def out(draft, q=Q, ind=IND):
    return factcheck.compare(q, draft, ind, enumeration=True)


AGREE = [
    "Belgium, Netherlands and Luxembourg",                                   # case A
    "Belgium, Netherlands & Luxembourg",
    "Luxembourg, Belgium and the Netherlands",                               # changed order
    "**Belgium**, **the Netherlands** and **Luxembourg**.",                  # markdown
    "1. Belgium\n2. Netherlands\n3. Luxembourg",
    "- Belgium\n- Netherlands\n- Luxembourg",
    "Benelux consists of Belgium, the Netherlands and Luxembourg.",          # introductory prose
    "The three Benelux countries are:\n\n* Belgium\n* the Netherlands\n* Luxembourg\n\n"
    "These three countries form Benelux.",                                   # concluding prose
    "Belgium, the Netherlands, Luxembourg, Belgium.",                        # duplicates
]


@pytest.mark.parametrize("draft", AGREE)
def test_valid_lists_agree(draft):
    o, how = out(draft)
    assert o == "agree", how


NOT_AGREE = [
    "Belgium, Netherlands, Luxembourg and france",                           # case B: extra lowercase item
    "* Belgium\n* Netherlands\n* Luxembourg and France",                     # case C
    "* Belgium\n* Netherlands\n* Luxembourg and france",
    "Belgium, Netherlands, Luxembourg & france",                             # joined by &
    "Belgium, Netherlands, Luxembourg, denmark",
    "- Belgium, Netherlands\n- Luxembourg, france",                          # several items in one bullet
    "Belgium and the Netherlands",                                           # missing item
    "Belgium, the Netherlands and Luxembourg. Luxembourg is not a member.",  # negated item
    "Belgium, the Netherlands and Luxembourg. In summary, only Belgium and the Netherlands form Benelux.",
    "The four Benelux countries are Belgium, the Netherlands and Luxembourg.",  # wrong count
    "Belgium (a monarchy since 1831), the Netherlands and Luxembourg.",       # ambiguous extra detail
    "Belgium, the Netherlands and Luxembourg, and possibly others.",
    "The four Benelux countries are:\n- Belgium\n- Netherlands\n- Luxembourg",   # wrong count in a heading
]


@pytest.mark.parametrize("draft", NOT_AGREE)
def test_wrong_or_unestablished_lists_never_agree(draft):
    o, how = out(draft)
    assert o != "agree", how
    assert o in ("conflict", "inconclusive", "unverified_detail"), o


def test_multi_word_names():
    assert out("Oman borders Saudi Arabia, the United Arab Emirates and Yemen.", Q2, IND2)[0] == "agree"
    assert out("Oman borders Saudi Arabia, the United Arab Emirates, Yemen and iran.", Q2, IND2)[0] != "agree"
    assert out("Oman borders Saudi Arabia and Yemen.", Q2, IND2)[0] != "agree"


def test_duplicates_in_the_independent_answer():
    ind = factcheck.IndependentAnswer("Belgium, Netherlands, Luxembourg, Belgium", True)
    assert out("Belgium, the Netherlands and Luxembourg.", ind=ind)[0] == "agree"


def test_a_missing_item_is_unresolved_not_a_fallback():
    """Once the independent answer is a list, the list check decides; it never falls through to a looser one."""
    o, how = out("Belgium and the Netherlands")
    assert o == "inconclusive" and "Luxembourg" in how


# ---- through POST /ask: a wrong list is never released ----------------------------------------------------------

def test_a_wrong_list_is_not_released_through_ask(monkeypatch):
    from test_scope_checks import BENELUX, S, Scripted, launch
    for k, v in launch.PROFILES["scoped_checked"].items():
        monkeypatch.setenv(k, v)
    for draft in ("Belgium, Netherlands, Luxembourg and france", "* Belgium\n* Netherlands\n* Luxembourg and france"):
        prov = Scripted((draft, 30, "stop"), ('{"answer": "Belgium, Netherlands, Luxembourg", "certain": true}', 20,
                                              "stop"), ("Belgium, the Netherlands and Luxembourg.", 10, "stop"))
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: Gateway(prov, S))
        try:
            t = TestClient(app).post("/ask", json={"query": BENELUX}).json()
        finally:
            app.dependency_overrides.clear()
        assert "france" not in (t["answer"] or "").lower(), t["status"]


def test_completeness_and_ranking_qualifiers_are_framing():
    """The scoped prompt asks the drafter to say whether a list is complete; saying so is not an extra claim."""
    for d in ("The complete list: Belgium, the Netherlands and Luxembourg.",
              "Belgium, the Netherlands and Luxembourg. This list is complete.",
              "The main members are Belgium, the Netherlands and Luxembourg."):
        assert out(d)[0] == "agree", d


def test_group_labels_of_the_independent_answer_are_not_claims():
    q = "Which countries were the main Allied and Axis powers?"
    ind = factcheck.IndependentAnswer("Allied: US, UK, USSR; Axis: Germany, Italy, Japan", True)
    assert out("Allies: the US, the UK and the USSR. Axis: Germany, Italy and Japan.", q, ind)[0] == "agree"
    assert out("Allies: the US, the UK and the USSR. Axis: Germany, Italy, Japan and spain.", q, ind)[0] != "agree"


def test_other_members_beyond_the_list_are_not_framing():
    assert out("Belgium, the Netherlands and Luxembourg, among many other members.")[0] != "agree"
