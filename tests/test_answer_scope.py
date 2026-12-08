"""Answer scope (neuroroute.answer_scope) and the EXPERIMENTAL token policy NR_TOKEN_POLICY=answer_scope.

Offline only: every model reply is a scripted FIXTURE. Questions are paired so that two short questions of
similar length ask for very different answers ("What year did WW2 end?" vs "Who all were involved in WW2?").
Every other token policy must ignore the scope: their plans are compared byte for byte with the scope removed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute import answer_scope, router
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.planning import Policies, plan_request
from neuroroute.router import BUDGETS, route
from neuroroute.schemas import Estimate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import live_view  # noqa: E402
import pathway_graph  # noqa: E402

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
SCOPED_ENV = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
              "NR_TOKEN_POLICY": "answer_scope"}
POLICY_VARS = ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY", "NR_COMPLETION_POLICY")

# (question, expected scope, expected cap): the classifier on its own
SCOPES = [
    ("What year did WW2 end?", "simple_fact", 256),
    ("Who all were involved in WW2?", "enumeration", 1024),
    ("Which river flows through Cairo?", "simple_fact", 256),
    ("Which countries border Egypt?", "enumeration", 1024),
    ("List the planets in the solar system.", "enumeration", 1024),
    ("Name three noble gases.", "enumeration", 1024),
    ("What are the main causes of inflation?", "enumeration", 1024),
    ("Why did WW2 start?", "short_explanation", 512),
    ("How does a vaccine work?", "short_explanation", 512),
    ("What is the difference between weather and climate?", "short_explanation", 512),
    ("Give me an overview of the Roman Empire.", "overview", 1024),
    ("Tell me about the history of the printing press.", "overview", 1024),
    ("Summarize the French Revolution.", "overview", 1024),
    ("Compare TCP and UDP.", "comparison", 1536),
    ("What are the differences between mitosis and meiosis?", "comparison", 1536),
    ("Python vs Java for beginners?", "comparison", 1536),
    ("Explain photosynthesis in detail.", "detailed_explanation", 2048),
    ("Give a comprehensive account of the Cold War.", "detailed_explanation", 2048),
    ("What is the symbol for gold and the symbol for silver?", "multi_part", 512),
    ("What is 125 times 8?", "simple_fact", 256),
    ("What is the capital of Japan?", "simple_fact", 256),
]

# Pairs of similar length: the first asks for one fact, the second for much more.
PAIRS = [
    ("What year did WW2 end?", "Who all were involved in WW2?"),
    ("When did the Roman Empire fall?", "Give an overview of the Roman Empire."),
    ("What is the boiling point of water?", "Compare the boiling points of water and ethanol."),
    ("Who wrote Hamlet?", "List the plays Shakespeare wrote."),
    ("What is the capital of France?", "Explain the French Revolution in detail."),
    ("Which planet is largest?", "Which planets have rings?"),
]


# ---- the classifier ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("q,scope,cap", SCOPES)
def test_scope_and_cap(q, scope, cap):
    e = estimate(q)
    assert (e.answer_scope.scope, e.answer_scope.cap) == (scope, cap), e.answer_scope.explanation


@pytest.mark.parametrize("short,long_", PAIRS)
def test_similar_length_questions_get_different_scopes(short, long_):
    a, b = estimate(short).answer_scope, estimate(long_).answer_scope
    assert a.scope == "simple_fact" and a.cap == 256
    assert b.scope != "simple_fact" and b.cap >= 1024 or b.scope == "short_explanation"
    assert b.cap > a.cap


def test_the_ww2_pair_from_the_brief():
    year, involved = estimate("What year did WW2 end?"), estimate("Who all were involved in WW2?")
    assert year.level == involved.level == "easy"           # difficulty alone cannot tell them apart
    assert (year.answer_scope.cap, involved.answer_scope.cap) == (256, 1024)
    assert involved.answer_scope.cues == ["enumeration: Who all"]


@pytest.mark.parametrize("q", ["Briefly, why is the sky blue?", "Compare TCP and UDP in one sentence.",
                               "List the planets, short answer please.", "Explain gravity in a few words."])
def test_brevity_request_lowers_the_cap(q):
    s = estimate(q).answer_scope
    assert s.cap <= answer_scope.BRIEF_REQUEST_CAP and any("brevity requested" in c for c in s.cues)


def test_brevity_never_raises_a_small_cap():
    s = estimate("What year did WW2 end? Just the year.").answer_scope
    assert s.cap == 256


def test_largest_cue_wins_and_every_cue_is_recorded():
    s = estimate("Explain in detail and compare the causes of WW1 and WW2.").answer_scope
    assert s.scope == "detailed_explanation" and s.cap == 2048
    kinds = " ".join(s.cues)
    assert "detailed explanation" in kinds and "comparison" in kinds


def test_hard_route_is_complex_reasoning_at_2048_not_4096():
    q = ("Five runners finish a race. Ava beats Ben, Cal finishes after Dee but before Ben, Eli is not last, exactly "
         "one runner finishes between Ava and Cal, and Dee is faster than Ava but slower than Eli. Who finishes "
         "last, and who is fastest?")
    e = estimate(q)
    assert e.level == "hard" and e.answer_scope.cap == 2048 and max(answer_scope.CAPS.values()) == 2048


def test_multi_part_scales_per_part_within_bounds():
    s = answer_scope.classify("What is the symbol for gold, what is the symbol for silver and what is the symbol "
                              "for iron and who discovered oxygen?", level="medium")
    assert s.scope == "multi_part" and answer_scope.MULTI_PART_MIN <= s.cap <= answer_scope.CAPS["multi_part"]


@pytest.mark.parametrize("q", ["Which is heavier, gold or lead?", "How many legs does a spider have?",
                               "How old is the Eiffel Tower?", "Is a tomato a fruit?", "Who painted the Mona Lisa?"])
def test_lookups_stay_simple_facts(q):
    assert estimate(q).answer_scope.scope == "simple_fact"


def test_scope_never_changes_difficulty_tier_tools_or_risk():
    for q, *_ in SCOPES:
        e = estimate(q)
        bare = e.model_copy(update={"answer_scope": None})
        assert route(e).steps == route(bare).steps
        assert (e.level, e.difficulty, e.risk, e.needs_tools) == (bare.level, bare.difficulty, bare.risk,
                                                                   bare.needs_tools)


def test_classifier_is_deterministic_and_fast_on_long_input():
    q = "word " * 4000 + "?"
    assert answer_scope.classify(q, level="easy") == answer_scope.classify(q, level="easy")


# ---- every other policy ignores the scope -----------------------------------------------------------------

@pytest.mark.parametrize("policy", ["route_cap", "adaptive_first_call", "knowledge_adaptive"])
@pytest.mark.parametrize("length", ["brief", "auto", "detailed"])
def test_other_policies_are_unchanged_by_the_scope(policy, length):
    for q, *_ in SCOPES + [(p, None, None) for pair in PAIRS for p in pair]:
        e = estimate(q)
        bare = e.model_copy(update={"answer_scope": None})
        a = route(e, length, "same_model_larger_cap", policy)
        b = route(bare, length, "same_model_larger_cap", policy)
        assert a.model_dump_json() == b.model_dump_json()
        assert "answer_scope" not in json.loads(a.model_dump_json())


def test_default_estimate_serialization_omits_an_unset_scope():
    e = Estimate(difficulty=0.2)
    assert "answer_scope" not in e.model_dump()


# ---- the answer_scope policy ------------------------------------------------------------------------------

def scoped(q, length="auto", retry="escalate"):
    return route(estimate(q), length, retry, "answer_scope")


@pytest.mark.parametrize("q,scope,cap", SCOPES)
def test_auto_cap_is_the_scope_cap_never_below_the_route_cap(q, scope, cap):
    e = estimate(q)
    plan = scoped(q)
    level_cap = BUDGETS["hard" if e.risk >= 0.5 else router.level_of(e)].max_tokens_per_call
    assert plan.budget.max_tokens_per_call == max(cap, level_cap)
    assert plan.answer_scope == e.answer_scope and plan.token_policy == "answer_scope"


def test_ww2_pair_budgets():
    year, involved = scoped("What year did WW2 end?"), scoped("Who all were involved in WW2?")
    assert (year.budget.max_tokens_per_call, year.budget.max_output_tokens) == (256, 512)
    assert (involved.budget.max_tokens_per_call, involved.budget.max_output_tokens) == (1024, 2048)
    assert year.budget.max_model_calls == involved.budget.max_model_calls == 2   # the call ceiling never changes


@pytest.mark.parametrize("length,cap", [("brief", 128), ("detailed", 2048)])
def test_explicit_length_wins_over_the_scope(length, cap):
    for q in ("What year did WW2 end?", "Who all were involved in WW2?", "Compare TCP and UDP."):
        plan = scoped(q, length)
        assert plan.budget.max_tokens_per_call == cap and plan.answer_scope is None


def test_older_estimate_without_a_scope_keeps_the_long_form_rule():
    e = estimate("Why does ice float?").model_copy(update={"answer_scope": None})
    plan = route(e, "auto", "escalate", "answer_scope")
    assert plan.budget.max_tokens_per_call == router.LONG_FORM_MIN_CAP and plan.answer_scope is None


def test_simple_fact_keeps_the_same_model_truncation_retry():
    plan = scoped("What year did WW2 end?", retry="same_model_larger_cap")
    assert plan.budget.max_tokens_per_call == 256 and plan.budget.max_tokens_per_truncation_retry == 512
    assert plan.budget.max_output_tokens == 256 + 512


def test_large_scope_has_no_smaller_truncation_retry():
    plan = scoped("Who all were involved in WW2?", retry="same_model_larger_cap")
    assert plan.budget.max_tokens_per_truncation_retry is None


def test_high_risk_route_keeps_its_verifier_cap():
    plan = scoped("Is it safe to take ibuprofen with warfarin? Explain in detail.")
    b = plan.budget
    assert any(s.kind == "verify" for s in plan.steps)
    assert b.max_tokens_per_call == 2048 and b.max_tokens_per_verify_call == BUDGETS["hard"].max_tokens_per_call


def test_planning_reads_the_policy_like_the_api():
    plan = plan_request(estimate("Who all were involved in WW2?"), "auto", S.tiers.__getitem__,
                        Policies("same_model_larger_cap", "price_dominant", "answer_scope"))
    assert plan.budget.max_tokens_per_call == 1024 and plan.answer_scope.scope == "enumeration"


# ---- through POST /ask (offline FIXTURE provider) ---------------------------------------------------------

class Scripted:
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens})
        if not self.script:
            raise AssertionError("unexpected extra call")
        text, out, finish = self.script.pop(0)
        return ProviderReply(text, 50, max_tokens if out is None else out, finish_reason=finish)


@pytest.fixture
def ask(monkeypatch):
    client = TestClient(app)

    def _ask(query, *script, env=SCOPED_ENV):
        for k in POLICY_VARS:
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        prov = Scripted(*script)
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
        return client.post("/ask", json={"query": query}).json(), prov

    yield _ask
    app.dependency_overrides.clear()


def test_api_sends_the_scope_cap(ask):
    t, prov = ask("What year did WW2 end?", ("WW2 ended in 1945.", 8, "stop"))
    assert [c["max_tokens"] for c in prov.calls] == [256] and t["status"] == "complete"
    t, prov = ask("Who all were involved in WW2?",
                  ("The Allies (UK, USSR, USA, China, France) fought the Axis (Germany, Italy, Japan).", 40, "stop"))
    assert [c["max_tokens"] for c in prov.calls] == [1024] and t["status"] == "complete"
    assert t["plan"]["answer_scope"]["scope"] == "enumeration" and t["estimate"]["answer_scope"]["cap"] == 1024


def test_api_standard_profile_is_unchanged(ask):
    t, prov = ask("Who all were involved in WW2?", ("The Allies and the Axis.", 8, "stop"), env={})
    assert [c["max_tokens"] for c in prov.calls] == [128]
    assert "answer_scope" not in t["plan"] and "token_policy" not in t["plan"]


def test_api_cut_off_scope_call_is_not_followed_by_an_equal_cap(ask):
    t, prov = ask("Who all were involved in WW2?", ("The Allies were", None, "length"))
    assert [c["max_tokens"] for c in prov.calls] == [1024]      # no second 1,024-token call after a cut-off
    assert t["status"] == "budget_exhausted" and t["answer"] == ""


# ---- launcher and dashboard -------------------------------------------------------------------------------

def _launch():
    spec = importlib.util.spec_from_file_location("launch_under_test", ROOT / "scripts" / "launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scoped_launcher_profile():
    launch = _launch()
    p = launch.PROFILES["scoped"]
    assert p == {**launch.PROFILES["reliable"], "NR_TOKEN_POLICY": "answer_scope"}
    assert launch.PROFILES["standard"]["NR_TOKEN_POLICY"] == "route_cap"   # production default unchanged
    assert "EXPERIMENTAL" in launch.LABELS["scoped"]


def _trace(query="Who all were involved in WW2?"):
    plan = plan_request(estimate(query), "auto", S.tiers.__getitem__,
                        Policies("same_model_larger_cap", "price_dominant", "answer_scope", "knowledge_checks",
                                 "deterministic"))
    return {"query": query, "estimate": json.loads(estimate(query).model_dump_json()),
            "plan": json.loads(plan.model_dump_json()), "steps": []}


def test_dashboard_names_the_scoped_profile():
    plan = _trace()["plan"]
    assert pathway_graph.policy_match(plan)[0] == "scoped"
    assert live_view.policy_view(plan).startswith("scoped profile")


def test_live_view_budget_rows_show_the_scope():
    rows = {r["budget item"]: r["value"] for r in live_view.budget_rows("auto", _trace())}
    assert rows["Answer scope"].startswith("enumeration: 1,024 tokens")


def test_pathway_shows_the_scope_on_the_estimator_and_router():
    g = pathway_graph.build(_trace(), provenance="new_live")
    facts = {n["id"]: dict(n["facts"]) for n in g["nodes"] if n["id"] in ("estimator", "router")}
    assert facts["estimator"]["Answer scope"].startswith("enumeration (enumeration: Who all): 1,024 tokens")
    assert facts["router"]["Answer-scope sizing"].startswith("enumeration")


def test_pathway_without_the_policy_says_not_applied():
    t = _trace()
    t["plan"].pop("answer_scope")
    g = pathway_graph.build(t, provenance="new_live")
    router_facts = dict(next(n for n in g["nodes"] if n["id"] == "router")["facts"])
    assert router_facts["Answer-scope sizing"].startswith("not applied")


# False positives found by probing (2026-12-08): nouns that only look like requests stay single facts.
@pytest.mark.parametrize("q", ["Name the capital of Peru.", "What is the list price of the new iPhone?",
                               "What is the overview effect?", "What is the timeline for a passport renewal?",
                               "What was the summary judgment in Roe v Wade?"])
def test_request_words_used_as_nouns_stay_simple_facts(q):
    assert estimate(q).answer_scope.scope == "simple_fact"


@pytest.mark.parametrize("q", ["Who was part of the Manhattan Project?", "Please list three fruits.",
                               "Can you list the Great Lakes?", "Name the seven continents.", "Name the planets.",
                               "Give a summary of Hamlet.", "Give a timeline of the space race."])
def test_request_forms_are_recognised(q):
    assert estimate(q).answer_scope.scope in ("enumeration", "overview")
