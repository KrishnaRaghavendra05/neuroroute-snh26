"""EXPERIMENTAL NR_TOKEN_POLICY=knowledge_adaptive (opt-in; no profile or default uses it).

adaptive_first_call plus ONE knowledge-derived workload: a compound question where a trusted local record answers
one part and the model must supply another ("the symbol for silver and who discovered it") gets the multi-step
first-call allowance. The call ceiling and the request's output-token total never change; every other plan is
identical to adaptive_first_call's.

    py -m pytest -q -p no:cacheprovider tests/test_knowledge_adaptive_budget.py
"""
import importlib.util
from pathlib import Path

import pytest

from neuroroute.config import get_settings
from neuroroute.estimator import estimate
from neuroroute.planning import Policies, plan_request
from neuroroute.router import MULTI_STEP_FIRST_CAP

RELIABLE = dict(truncation_retry="same_model_larger_cap", fact_policy="knowledge_checks",
                completion_policy="deterministic")


def plan(q, token_policy):
    s = get_settings()
    return plan_request(estimate(q), "auto", lambda t: s.tiers[t], Policies(token_policy=token_policy, **RELIABLE))


@pytest.mark.parametrize("q", [
    "What is the symbol for silver and who discovered it?",
    "What is the chemical symbol for mercury and its boiling point?",
    "Give the symbol for potassium and the year it was isolated.",
])
def test_mixed_evidence_compound_questions_get_the_multi_step_first_call(q):
    base, cand = plan(q, "adaptive_first_call"), plan(q, "knowledge_adaptive")
    assert cand.first_call.workload == "mixed_evidence" and cand.budget.max_tokens_first_call == MULTI_STEP_FIRST_CAP
    assert cand.budget.max_model_calls == base.budget.max_model_calls
    assert cand.budget.max_output_tokens == base.budget.max_output_tokens
    assert cand.budget.max_tokens_per_truncation_retry is None      # a retry would not be larger than the first call


@pytest.mark.parametrize("q", [
    "What are the symbols for nickel and tin?",                     # every part local: zero-call anyway
    "What is the capital of Peru and its population?",              # no part local
    "What is the atomic number of neon and why is it used in signs?",  # the other part is open-ended
    "Convert 3 miles to kilometers and is it heavier than 4 kilometers?",  # clarified before any call
    "Did Mahatma Gandhi win a Nobel Prize?",
    "Who wrote Moby-Dick?",
    "A shop sells pens at $2 each and notebooks at $5 each. How much do 3 pens and 4 notebooks cost?",
])
def test_every_other_plan_is_unchanged(q):
    base, cand = plan(q, "adaptive_first_call"), plan(q, "knowledge_adaptive")
    assert base.budget == cand.budget and base.first_call.workload == cand.first_call.workload


def test_no_profile_or_default_uses_the_candidate():
    spec = importlib.util.spec_from_file_location("launch", Path(__file__).resolve().parent.parent / "scripts" / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    assert all(p.get("NR_TOKEN_POLICY") != "knowledge_adaptive" for p in launch.PROFILES.values())
    assert Policies().token_policy == "route_cap"
