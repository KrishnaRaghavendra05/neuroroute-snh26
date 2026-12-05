"""Offline estimator tests. Fresh examples; never reads data/questions.jsonl."""
import subprocess
import sys
from pathlib import Path

import pytest

from neuroroute.estimator import estimate

RANK = {"easy": 0, "medium": 1, "hard": 2}

CAPITAL = "What is the capital of Japan?"
ARITH = "What is 18 × 7?"
HANDBOOK = "According to the campus handbook, when does the library close on Friday?"
DORM = "Using the dorm fee in the campus handbook, what would three semesters cost?"
DISCOUNT_BUDGET = (
    "A bike costs $240 and is 15% off this week. After the discount, "
    "is it within my $210 budget?"
)
HARD_CONSTRAINTS = (
    "Book a meeting room for 12 people that must have a projector, is free for at "
    "least 2 hours on Tuesday but not before 10am, costs under $50, and is the "
    "closest of the four rooms to the cafeteria."
)
VERBOSE_CAPITAL = (
    "Hi! I'm putting together a geography quiz for the students in my evening "
    "class, and a couple of them got into a friendly argument about this item "
    "during our last session. I'd like to settle it with a clear answer before I "
    "print the handouts tomorrow morning, so I'm asking here rather than digging "
    "through old textbooks on my shelf at home. What is the capital of Japan?"
)


def tags(e):
    """Reason categories, ignoring exact wording/punctuation."""
    return [r.split(":", 1)[0] for r in e.reasons]


def reason_text(e):
    return " ".join(e.reasons).lower()


# 1-4, 7: level and capability hints are independent
@pytest.mark.parametrize(
    "query, level, retrieval, tools",
    [
        (CAPITAL, "easy", False, []),                    # 1 direct fact
        (ARITH, "easy", False, ["calculator"]),          # 2 one operation
        (HANDBOOK, "easy", True, []),                    # 3 one lookup
        (DORM, "easy", True, ["calculator"]),            # 4 lookup + operation
        (VERBOSE_CAPITAL, "easy", False, []),            # 7 long preamble
        ("In what year did the Berlin Wall fall, and was it after 1985?", None, False, []),
        ("Who led the first ascent of Everest in 1953?", "easy", False, []),
        ("How many students attended the 2019 orientation?", "easy", False, []),
        ("Which floor is room 204 on?", "easy", False, []),
        ("Who wrote the book Dune?", "easy", False, []),
        ("What does the word podcast mean?", "easy", False, []),
        ("How many wheels do 7 tricycles have?", "easy", False, ["calculator"]),
    ],
)
def test_level_and_capabilities(query, level, retrieval, tools):
    e = estimate(query)
    if level:
        assert e.level == level
    assert e.needs_retrieval is retrieval
    assert e.needs_tools == tools


def test_equally_easy_questions_take_different_paths():
    paths = [estimate(q) for q in (CAPITAL, ARITH, HANDBOOK)]
    assert {e.level for e in paths} == {"easy"}
    assert len({(e.needs_retrieval, tuple(e.needs_tools)) for e in paths}) == 3


def test_capability_reasons_are_grounded_in_request():
    assert "18 × 7" in reason_text(estimate(ARITH))
    assert "campus handbook" in reason_text(estimate(HANDBOOK))
    dorm = estimate(DORM)
    assert tags(dorm)[:2] == ["retrieval", "calculator"]
    assert "campus handbook" in reason_text(dorm)
    assert "cost" in reason_text(dorm) and "three" in reason_text(dorm)


# 5: medium anchor
def test_discount_then_budget_is_medium():
    e = estimate(DISCOUNT_BUDGET)
    assert e.level == "medium"
    assert e.needs_tools == ["calculator"]
    assert "dependent step" in reason_text(e) and "constraint" in reason_text(e)


# 6: hard anchor with reasons naming the extra work
def test_interacting_constraints_are_hard_with_reasons():
    e = estimate(HARD_CONSTRAINTS)
    assert e.level == "hard"
    assert e.difficulty > estimate(DISCOUNT_BUDGET).difficulty
    text = reason_text(e)
    assert "constraint" in text and "comparison" in text


def test_boundary_extra_comparison_moves_easy_to_medium():
    base, harder = estimate(ARITH), estimate("What is 18 × 7, and is that more than 120?")
    assert (base.level, harder.level) == ("easy", "medium")
    assert "comparison" in reason_text(harder)


def test_boundary_extra_constraints_move_medium_to_hard():
    harder = estimate(
        DISCOUNT_BUDGET[:-1] + " if shipping must stay under $15, and which of two shops is cheaper?"
    )
    assert (estimate(DISCOUNT_BUDGET).level, harder.level) == ("medium", "hard")


# 7: length alone never raises difficulty
def test_verbose_preamble_does_not_raise_difficulty():
    assert estimate(VERBOSE_CAPITAL).difficulty == estimate(CAPITAL).difficulty


def test_risk_is_independent_of_difficulty():
    risky = estimate("Is it safe to take 400 mg of ibuprofen with coffee?")
    assert risky.level == "easy" and risky.risk >= 0.5
    assert "risk" in tags(risky)
    assert estimate(HARD_CONSTRAINTS).risk == 0.0


# 8: validation and determinism
@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_blank_input_rejected(blank):
    with pytest.raises(ValueError):
        estimate(blank)


@pytest.mark.parametrize("query", [DORM, HARD_CONSTRAINTS, VERBOSE_CAPITAL])
def test_repeated_calls_identical_including_order(query):
    first = estimate(query).model_dump()
    for _ in range(3):
        assert estimate(query).model_dump() == first


# 9: attachments unsupported (request is a plain str) -> text mentions add nothing
def test_text_mention_of_media_adds_no_capability():
    e = estimate("In the photo from the podcast episode, who is the host?")
    assert e.needs_tools == [] and not e.needs_retrieval


# Regressions from independent testing at 6e04cc2 (fresh examples).
@pytest.mark.parametrize(
    "query, tools",
    [
        # genuine arithmetic: compact or spaced, all operators
        ("What is 42-15?", ["calculator"]),
        ("Calculate 300-45 for me.", ["calculator"]),
        ("What is 42 - 15?", ["calculator"]),
        ("What is 81/9?", ["calculator"]),
        ("What is 81 / 9?", ["calculator"]),
        ("What is 2000-1500?", ["calculator"]),  # year-like operands, still math
        ("What is 6 times 7?", ["calculator"]),
        # dates, clock times and round-the-clock hours are not division/subtraction
        ("Is the midterm on 11/03/2025?", []),
        ("Who registered first on 2025-03-14?", []),
        ("Hand in the lab report by 9/15 at the main desk.", []),
        ("Does campus security operate 24/7?", []),
        ("Is the shuttle at 7:45 or 8:15?", []),
        ("Which labs are open 9-5 on Saturday?", []),
        # "times" as in schedule, not multiplication
        ("What times are the 3 shuttle departures?", []),
    ],
)
def test_arithmetic_vs_dates_and_times(query, tools):
    assert estimate(query).needs_tools == tools


# An explicit math request beats the "24/7" opening-hours reading.
@pytest.mark.parametrize(
    "query, tools",
    [
        ("What is 24 / 7?", ["calculator"]),
        ("Calculate 24/7.", ["calculator"]),
        ("Compute 24/365 to two decimals.", ["calculator"]),
        ("Is the help desk open 24/7?", []),
        ("Is the reading room staffed 24 / 7?", []),
        ("What is 04/05/2024 written out in words?", []),  # still a date
    ],
)
def test_explicit_math_cue_overrides_hours_masking(query, tools):
    assert estimate(query).needs_tools == tools


@pytest.mark.parametrize(
    "query, risky",
    [
        ("What is human-computer interaction?", False),
        ("How should players interact with the 2 bosses in level one?", False),
        ("Explain the interaction between supply and demand.", False),
        ("Can I mix aspirin and warfarin, or do they interact?", True),
        ("Does metoprolol interact with alcohol?", True),
        ("Are there drug interactions between my two prescriptions?", True),
    ],
)
def test_interaction_risk_needs_medical_context(query, risky):
    assert (estimate(query).risk > 0) is risky


def test_fresh_process_imports_without_key_or_fastapi():
    code = (
        "import os, sys; os.environ.pop('GROQ_API_KEY', None); "
        "from neuroroute.estimator import estimate; estimate('What is 18 × 7?'); "
        "assert 'fastapi' not in sys.modules and 'httpx' not in sys.modules"
    )
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
