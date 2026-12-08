"""EXPERIMENTAL NR_FACT_POLICY=knowledge_checks_scoped (launcher profile `scoped_checked`).

Written before the fix, from failures seen in the 2026-12-08 paired live development check (reliable vs scoped):
  * a correct closed list ("China, France, ...") was withheld because the independent answer, also a list, was
    compared as if it were one name ("only partly or approximately matches");
  * the independent answerer, asked for "the shortest answer, at most 12 words", answered a "which ... all" question
    with a vague phrase ("Allied and Axis powers, including major nations") that nothing can be compared with;
  * an answer-scope draft cut off at its 1,024-token cap could not be retried (the regeneration cap was not larger),
    and the independent check was spent on the cut-off draft.
All cases below are synthetic (none of the live questions or answers); model replies are scripted FIXTURES.
Reliable, Standard, Optimized and Scoped must be unchanged.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute import factcheck
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.planning import Policies, plan_request

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("launch_sc", ROOT / "scripts" / "launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
IA = factcheck.IndependentAnswer

BENELUX = "Which countries make up the Benelux?"
NUMBERED = "The three Benelux countries are:\n\n1. Belgium\n2. the Netherlands\n3. Luxembourg"


def ind(answer):
    return IA(answer, True)


# ---- the list comparison -------------------------------------------------------------------------------------

def test_closed_numbered_list_agrees():
    out, how = factcheck.compare(BENELUX, NUMBERED, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out == "agree", how


def test_closed_inline_list_with_aliases_agrees():
    q = "Which countries were the main Allied powers in World War 2?"
    draft = "The main Allied powers were the United States, Britain, the Soviet Union and China."
    out, how = factcheck.compare(q, draft, ind("US, UK, USSR, China"), enumeration=True)
    assert out == "agree", how


def test_labelled_groups_in_the_independent_answer_are_items():
    q = "Which countries were the main Allied and Axis powers?"
    draft = ("Allies:\n- United States\n- United Kingdom\n- Soviet Union\n\nAxis:\n- Germany\n- Italy\n- Japan")
    out, how = factcheck.compare(q, draft, ind("Allied: US, UK, USSR; Axis: Germany, Italy, Japan"), enumeration=True)
    assert out == "agree", how


def test_a_missing_item_never_agrees():
    draft = "The Benelux countries are:\n1. Belgium\n2. the Netherlands"
    out, _ = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out != "agree"


def test_an_extra_item_is_unverified_detail_not_agreement():
    draft = NUMBERED + "\n4. Denmark"
    out, how = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out == "unverified_detail" and "Denmark" in how


def test_a_negated_item_never_agrees():
    draft = "The Benelux countries are Belgium and the Netherlands. Luxembourg is not part of it."
    out, _ = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out != "agree"


def test_long_prose_beyond_the_list_is_unverified_detail():
    draft = (NUMBERED + "\n\nThe union was formed in 1944 by governments in exile in London and became a customs "
             "union in 1948.")
    out, _ = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out == "unverified_detail"


def test_a_list_body_with_a_summary_conclusion_is_compared():
    """A closing "In summary, ..." sentence that names no item must not hide the list above it (it is prose, so
    the outcome is unverified_detail, never agree)."""
    draft = NUMBERED + "\n\nIn summary, the Benelux is a close regional partnership of small states."
    out, how = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out == "unverified_detail", how


def test_a_conclusion_that_drops_an_item_never_agrees():
    draft = ("Belgium, the Netherlands and Luxembourg are often discussed together. In summary, the Benelux "
             "countries are Belgium and the Netherlands.")
    out, _ = factcheck.compare(BENELUX, draft, ind("Belgium, Netherlands, Luxembourg"), enumeration=True)
    assert out not in ("agree", "unverified_detail")


def test_a_single_name_answer_keeps_the_existing_comparison():
    q = "Which country is the largest in the Benelux?"
    draft = "The largest Benelux country by area is the Netherlands."
    assert factcheck.compare(q, draft, ind("Netherlands"), enumeration=True) == \
        factcheck.compare(q, draft, ind("Netherlands"))


def test_default_comparison_is_unchanged():
    """Without the flag the existing comparison runs (it does not read lists; that is the reliable profile)."""
    out, _ = factcheck.compare(BENELUX, NUMBERED, ind("Belgium, Netherlands, Luxembourg"))
    assert out != "agree"


def test_enumeration_prompt_asks_for_a_list():
    plain = factcheck.messages(BENELUX)
    lst = factcheck.messages(BENELUX, enumeration=True)
    assert plain[0].content == factcheck.INDEPENDENT_SYSTEM
    assert "comma-separated" in lst[0].content and "JSON" in lst[0].content
    assert lst[-1].content == plain[-1].content


# ---- plans ---------------------------------------------------------------------------------------------------

POL = {p: Policies(*[launch.PROFILES[p][k] for k in launch.POLICY_VARS])
       for p in ("standard", "optimized", "reliable", "scoped")}
CHECKED = Policies("same_model_larger_cap", "price_dominant", "answer_scope", "knowledge_checks_scoped",
                   "deterministic")


def plan(q, pol):
    return plan_request(estimate(q), "auto", S.tiers.__getitem__, pol)


def test_scoped_checked_profile():
    p = launch.PROFILES["scoped_checked"]
    assert p == {**launch.PROFILES["scoped"], "NR_FACT_POLICY": "knowledge_checks_scoped"}
    assert "EXPERIMENTAL" in launch.LABELS["scoped_checked"]


def test_large_scope_gets_a_larger_same_model_retry():
    b = plan(BENELUX, CHECKED).budget
    assert b.max_tokens_per_call == 1024 and b.max_tokens_per_truncation_retry == 2048
    assert b.max_model_calls == 3                                          # the call ceiling is unchanged
    assert b.max_output_tokens == 1024 + 2048 + b.max_tokens_per_verify_call


def test_short_explanation_gets_a_larger_retry_too():
    """The scope retry is not list-specific: a cut-off short explanation (512) gets one 1,024 retry."""
    p = plan("Why does ice float on water?", CHECKED)
    assert p.answer_scope is not None and p.answer_scope.scope == "short_explanation"
    assert (p.budget.max_tokens_per_call, p.budget.max_tokens_per_truncation_retry) == (512, 1024)


def test_detailed_scope_has_no_larger_retry_above_the_detailed_cap():
    b = plan("Explain in detail how glaciers carve valleys.", CHECKED).budget
    assert b.max_tokens_per_call == 2048 and b.max_tokens_per_truncation_retry is None


@pytest.mark.parametrize("name", ["standard", "optimized", "reliable", "scoped"])
def test_other_profiles_plans_are_unchanged(name):
    for q in (BENELUX, "Explain in detail how glaciers carve valleys.", "In which year did the Berlin Wall fall?"):
        p = plan(q, POL[name])
        assert p.fact_policy != "knowledge_checks_scoped"
        if name == "scoped":
            assert p.budget.max_tokens_per_truncation_retry in (None, 512)


# ---- through POST /ask -----------------------------------------------------------------------------------------

class Scripted:
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens, "system": messages[0].content})
        if not self.script:
            raise AssertionError("unexpected extra call")
        text, out, finish = self.script.pop(0)
        return ProviderReply(text, 40, max_tokens if out is None else out, finish_reason=finish)


@pytest.fixture
def ask(monkeypatch):
    client = TestClient(app)

    def _ask(query, *script, profile="scoped_checked"):
        for k in launch.POLICY_VARS:
            monkeypatch.delenv(k, raising=False)
        for k, v in launch.PROFILES[profile].items():
            monkeypatch.setenv(k, v)
        prov = Scripted(*script)
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
        return client.post("/ask", json={"query": query}).json(), prov

    yield _ask
    app.dependency_overrides.clear()


CUT = ("The Benelux is a union of three neighbouring states in western Europe. Its members", None, "length")
LIST_JSON = ('{"answer": "Belgium, Netherlands, Luxembourg", "certain": true}', 20, "stop")


def test_cut_off_draft_gets_a_larger_retry_then_the_check_then_release(ask):
    t, prov = ask(BENELUX, CUT, (NUMBERED, 30, "stop"), LIST_JSON)
    assert [c["max_tokens"] for c in prov.calls] == [1024, 2048, 512]   # 512: the list-form check (test_verify_cap)
    assert [c["model"] for c in prov.calls] == [SMALL, SMALL, LARGE]
    kinds = [(s["step"]["kind"], s.get("attempt")) for s in t["steps"] if s["step"]["kind"] in ("model", "verify")]
    assert kinds == [("model", 0), ("model", 1), ("verify", 0)]   # the check ran on the retried draft
    assert t["status"] == "complete" and t["answer"] == NUMBERED
    assert "comma-separated" in prov.calls[2]["system"]


def test_complete_first_draft_is_checked_once_and_released(ask):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), LIST_JSON)
    assert [c["max_tokens"] for c in prov.calls] == [1024, 512]
    assert t["status"] == "complete"


def test_a_list_conflict_is_still_withheld(ask):
    t, prov = ask(BENELUX, ("The Benelux countries are:\n1. Belgium\n2. Denmark\n3. Luxembourg", 30, "stop"),
                  LIST_JSON)
    assert t["status"] != "complete" and t["answer"] == ""


def test_reliable_profile_is_unchanged(ask):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), ('{"answer": "Belgium, Netherlands, Luxembourg", '
                                                    '"certain": true}', 20, "stop"), profile="reliable")
    assert [c["max_tokens"] for c in prov.calls] == [128, 256]
    assert prov.calls[1]["system"] == factcheck.INDEPENDENT_SYSTEM
    assert t["status"] == "failed" and t["stop_code"] == "answer_withheld"   # the known reliable limitation


def test_scoped_profile_is_unchanged_on_a_cut_off_draft(ask):
    t, prov = ask(BENELUX, CUT, LIST_JSON, profile="scoped")
    assert [c["max_tokens"] for c in prov.calls] == [1024, 256]     # check spent on the cut-off draft, no retry
    assert t["status"] == "budget_exhausted"


# ---- dashboard naming --------------------------------------------------------------------------------------------

def test_dashboard_names_the_scoped_checked_profile():
    import sys
    sys.path.insert(0, str(ROOT / "dashboard"))
    import live_view, pathway_graph  # noqa: E401
    p = plan(BENELUX, CHECKED).model_dump(mode="json")
    assert pathway_graph.policy_match(p)[0] == "scoped_checked (EXPERIMENTAL)"
    assert live_view.policy_view(p).startswith("scoped_checked profile")
    s = plan(BENELUX, POL["scoped"]).model_dump(mode="json")
    assert pathway_graph.policy_match(s)[0] == "scoped"


# ---- scope guidance in the answer prompt ---------------------------------------------------------------------------

def test_enumeration_prompt_guides_scope(ask):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), LIST_JSON)
    sys_ = prov.calls[0]["system"]
    assert "Start with the answer" in sys_ and "representative" in sys_ and "complete" in sys_
    assert "never present a partial list as complete" in sys_


def test_overview_and_comparison_prompts_skip_preamble(ask):
    for q in ("Give an overview of the history of the Hanseatic League.", "Compare lakes and reservoirs."):
        t, prov = ask(q, ("An answer.", 10, "stop"), ("An answer.", 10, "stop"), ("An answer.", 10, "stop"))
        assert "Start with the answer" in prov.calls[0]["system"], q


def test_simple_fact_and_explicit_length_get_no_scope_guidance(ask, monkeypatch):
    t, prov = ask("In which year did the Berlin Wall fall?", ("1989.", 5, "stop"),
                  ('{"answer": "1989", "certain": true}', 10, "stop"))
    assert "Start with the answer" not in prov.calls[0]["system"]


@pytest.mark.parametrize("profile", ["scoped", "reliable"])
def test_other_profiles_get_no_scope_guidance(ask, profile):
    t, prov = ask(BENELUX, (NUMBERED, 30, "stop"), LIST_JSON, ("x", 1, "stop"), profile=profile)
    assert "Start with the answer" not in prov.calls[0]["system"]
