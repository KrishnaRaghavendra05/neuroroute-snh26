"""EXPERIMENTAL knowledge_checks_scoped: a 512-token independent-check allowance for enumeration questions.

Evidence: in the bounded live check the list-form independent answer for a broad enumeration used 254 of its 256
tokens on reasoning and was cut off (single-answer checks peaked at 213). Only the list-form check of an
enumeration question under knowledge_checks_scoped gets 512; every other check keeps 256; call ceilings are
unchanged; a cut-off check is still never accepted. Synthetic questions; scripted FIXTURE replies."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_scope_checks import (BENELUX, CHECKED, CUT, LIST_JSON, NUMBERED, POL, ask, plan)  # noqa: E402,F401

FACT = "In which year did the Berlin Wall fall?"


def test_enumeration_check_gets_512_with_a_reason():
    p = plan(BENELUX, CHECKED)
    b = p.budget
    assert p.knowledge_check == "independent_answer"
    assert b.max_tokens_per_verify_call == 512 and "enumeration" in p.verify_cap_reason
    assert b.max_model_calls == 3                                         # ceiling unchanged
    assert b.max_output_tokens == 1024 + 2048 + 512                       # draft + retry + check


def test_other_scopes_keep_256_and_no_reason():
    for q in (FACT, "Who painted the Mona Lisa?"):
        p = plan(q, CHECKED)
        if p.knowledge_check:
            assert p.budget.max_tokens_per_verify_call == 256, q
        assert p.verify_cap_reason is None, q


@pytest.mark.parametrize("name", ["standard", "optimized", "reliable", "scoped"])
def test_other_profiles_are_unchanged(name):
    p = plan(BENELUX, POL[name])
    assert p.verify_cap_reason is None
    assert p.budget.max_tokens_per_verify_call in (None, 256)
    assert "verify_cap_reason" not in p.model_dump()                       # serialized exactly as before


def test_the_512_allowance_reaches_the_provider_and_the_budget_holds(ask):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), LIST_JSON)
    assert [c["max_tokens"] for c in prov.calls] == [1024, 512]
    assert t["status"] == "complete"
    assert "enumeration" in t["plan"]["verify_cap_reason"]
    led = t["budget"]
    assert led["output_tokens_charged"] == 30 + 20 <= led["limits"]["max_output_tokens"]
    assert led["model_calls_used"] == 2 <= led["limits"]["max_model_calls"]


def test_cut_off_draft_retry_then_512_check_stays_within_budget(ask):
    t, prov = ask(BENELUX, CUT, (NUMBERED, 30, "stop"), LIST_JSON)
    assert [c["max_tokens"] for c in prov.calls] == [1024, 2048, 512]
    led = t["budget"]
    assert led["output_tokens_charged"] == 1024 + 30 + 20 <= led["limits"]["max_output_tokens"]
    assert t["status"] == "complete"


def test_a_cut_off_check_is_never_accepted(ask):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), ('{"answer": "Belgium, Nether', None, "length"))
    assert prov.calls[1]["max_tokens"] == 512
    assert t["status"] != "complete" and t["answer"] == ""
    assert t["knowledge_verification"]["outcome"] == "truncated"


def test_a_single_answer_check_still_gets_256(ask):
    t, prov = ask(FACT, ("The Berlin Wall fell in 1989.", 10, "stop"), ('{"answer": "1989", "certain": true}', 10, "stop"))
    verify = [c for c in prov.calls[1:]]
    assert all(c["max_tokens"] == 256 for c in verify)
    assert "verify_cap_reason" not in t["plan"]


def test_dashboard_inspector_shows_the_allowance_and_reason():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_view
    p = plan(BENELUX, CHECKED).model_dump(mode="json")
    rows = {r["budget item"]: r["value"] for r in live_view.budget_rows("auto", {"plan": p, "budget": {"limits": p["budget"]}})}
    assert rows["Verification cap"].startswith("512 tokens per independent check") and "enumeration" in rows["Verification cap"]
    p2 = plan(FACT, CHECKED).model_dump(mode="json")
    rows2 = {r["budget item"]: r["value"] for r in live_view.budget_rows("auto", {"plan": p2, "budget": {"limits": p2["budget"]}})}
    if p2.get("knowledge_check"):
        assert rows2["Verification cap"].startswith("256 tokens per independent check")
