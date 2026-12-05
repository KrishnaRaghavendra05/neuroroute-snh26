"""Offline router tests: direct Estimate -> Plan, plus real estimate() -> route()."""
import subprocess
import sys
from pathlib import Path

import pytest

from neuroroute.estimator import estimate
from neuroroute.router import (
    HARD_MIN_DIFFICULTY,
    MEDIUM_MIN_DIFFICULTY,
    UnsupportedToolError,
    level_of,
    route,
)
from neuroroute.schemas import Estimate


def path(plan):
    """Compact view: ['retrieval', 'tool:calculator', 'model:small', 'verify']."""
    out = []
    for s in plan.steps:
        if s.kind == "model":
            out.append(f"model:{s.tier}")
        elif s.kind == "tool":
            out.append(f"tool:{s.tool}")
        else:
            out.append(s.kind)
    return out


def est(level="easy", **kw):
    return Estimate(difficulty=kw.pop("difficulty", 0.15), level=level, **kw)


# ---- direct Estimate -> Plan ---------------------------------------------------

@pytest.mark.parametrize(
    "estimate_, expected",
    [
        (est("easy"), ["model:small"]),
        (est("medium", difficulty=0.45), ["model:medium"]),
        (est("hard", difficulty=0.9), ["model:large"]),
        (est(needs_tools=["calculator"]), ["tool:calculator", "model:small"]),
        (est(needs_retrieval=True), ["retrieval", "model:small"]),
        (
            est("medium", difficulty=0.6, needs_retrieval=True, needs_tools=["calculator"]),
            ["retrieval", "tool:calculator", "model:medium"],
        ),
        # high risk: tier -> large, verify appended, capabilities kept
        (est(risk=0.8, needs_retrieval=True), ["retrieval", "model:large", "verify"]),
        (est("medium", difficulty=0.5, risk=0.8), ["model:large", "verify"]),
        (est(risk=0.49), ["model:small"]),  # below threshold
        (est(risk=0.5), ["model:large", "verify"]),  # at threshold
        (est(needs_tools=["calculator", "calculator"]), ["tool:calculator", "model:small"]),
    ],
)
def test_direct_mapping(estimate_, expected):
    assert path(route(estimate_)) == expected


def test_exactly_one_model_step_and_verify_follows_it():
    plan = route(est(risk=0.8, needs_retrieval=True, needs_tools=["calculator"]))
    kinds = [s.kind for s in plan.steps]
    assert kinds.count("model") == 1
    assert kinds.index("verify") == kinds.index("model") + 1 == len(kinds) - 1


def test_no_fabricated_args_or_budgets():
    plan = route(est(risk=0.8, needs_retrieval=True, needs_tools=["calculator"]))
    assert all(s.args == {} for s in plan.steps)
    assert plan.budget_ms is None and plan.budget_usd is None
    verify = plan.steps[-1]
    assert verify.kind == "verify" and verify.tier is None


# ---- missing level -> numeric fallback -------------------------------------------

def test_fallback_boundaries_match_estimator():
    assert (MEDIUM_MIN_DIFFICULTY, HARD_MIN_DIFFICULTY) == (0.45, 0.75)


@pytest.mark.parametrize(
    "difficulty, level, tier",
    [
        (0.0, "easy", "small"),
        (0.15, "easy", "small"),
        (0.3, "easy", "small"),
        (0.44, "easy", "small"),
        (0.45, "medium", "medium"),
        (0.6, "medium", "medium"),
        (0.74, "medium", "medium"),
        (0.75, "hard", "large"),
        (1.0, "hard", "large"),
    ],
)
def test_missing_level_uses_difficulty(difficulty, level, tier):
    e = Estimate(difficulty=difficulty)  # old-style estimate, level=None
    assert e.level is None
    assert level_of(e) == level
    assert path(route(e)) == [f"model:{tier}"]


def test_typed_level_wins_over_difficulty():
    assert path(route(Estimate(difficulty=0.9, level="easy"))) == ["model:small"]


# ---- unsupported tools -------------------------------------------------------------

def test_unsupported_tool_raises_explicitly():
    with pytest.raises(UnsupportedToolError) as info:
        route(est(needs_tools=["calculator", "web_search", "web_search"]))
    assert info.value.tools == ["web_search"]
    assert isinstance(info.value, ValueError)


# ---- determinism and purity ---------------------------------------------------------

def test_repeat_calls_equal_and_input_unchanged():
    e = est(risk=0.8, needs_retrieval=True, needs_tools=["calculator", "calculator"])
    before = e.model_dump()
    first, second = route(e), route(e)
    assert first == second
    assert first is not second
    assert e.model_dump() == before


def test_router_import_has_no_provider_or_network():
    code = (
        "import os, sys; os.environ.pop('GROQ_API_KEY', None); "
        "from neuroroute.router import route; from neuroroute.schemas import Estimate; "
        "route(Estimate(difficulty=0.15, level='easy')); "
        "assert not {'httpx', 'fastapi', 'neuroroute.models.groq_provider'} & set(sys.modules)"
    )
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


# ---- integration: real estimate() -> route() ----------------------------------------

@pytest.mark.parametrize(
    "query, expected",
    [
        ("Who painted the Mona Lisa?", ["model:small"]),
        ("What is 17-8?", ["tool:calculator", "model:small"]),
        (
            "According to the campus handbook, when does the library close on Friday?",
            ["retrieval", "model:small"],
        ),
        (
            "Using the parking fee in the campus handbook, what would four months cost?",
            ["retrieval", "tool:calculator", "model:small"],
        ),
        (
            "A bike costs $240 and is 15% off this week. After the discount, "
            "is it within my $210 budget?",
            ["tool:calculator", "model:medium"],
        ),
        (
            "Book a meeting room for 12 people that must have a projector, is free for at "
            "least 2 hours on Tuesday but not before 10am, costs under $50, and is the "
            "closest of the four rooms to the cafeteria.",
            ["tool:calculator", "model:large"],
        ),
        (
            "According to the campus handbook, is it safe to take 400 mg of ibuprofen "
            "before the fitness test?",
            ["retrieval", "model:large", "verify"],
        ),
    ],
)
def test_estimate_then_route(query, expected):
    assert path(route(estimate(query))) == expected


def test_two_easy_questions_take_different_paths():
    a = estimate("Who painted the Mona Lisa?")
    b = estimate("According to the campus handbook, when does the library close on Friday?")
    assert a.level == b.level == "easy"
    assert path(route(a)) != path(route(b))
