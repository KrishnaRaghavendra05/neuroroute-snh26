"""Calculator: counting integers in a bounded, inclusive range (divisibility or a digit).

Every question here is a fresh example written for these tests (not from the evaluation set). The
two worked examples were checked independently: 20..59 divisible by 3 or 5 but not by 7 -> 16
(21 24 25 27 30 33 36 39 40 45 48 50 51 54 55 57); 40..89 containing the digit 4 -> 14 (40-49 and
54 64 74 84; 44 counts once). Model replies are FIXTURE data; nothing leaves the process.
"""
import re
import time

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate, is_range_count
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route
from neuroroute.schemas import Passage
from neuroroute.tools.calculator import MAX_COUNT_RANGE, calculate

DIVISIBLE_Q = "How many integers from 20 to 59 inclusive are divisible by 3 or 5 but not by 7?"
DIGIT_Q = "How many integers from 40 to 89 inclusive contain the digit 4 at least once?"
S = Settings(groq_api_key="offline-fixture", tiers={"small": spec_for("openai/gpt-oss-20b"),
                                                    "medium": spec_for("qwen/qwen3.8-27b"),
                                                    "large": spec_for("openai/gpt-oss-120b")})


def count_of(query):
    r = calculate(query, [])
    assert r.status == "ok", r.detail
    m = re.fullmatch(r"count = ([\d,]+) \((.+)\)", r.output)
    assert m, r.output
    return int(m.group(1).replace(",", "")), m.group(2)


def brute(lo, hi, pred):
    return sum(1 for n in range(lo, hi + 1) if pred(n))


# ---- the two supported question types ---------------------------------------------------------

def test_divisible_by_a_or_b_but_not_c():
    n, why = count_of(DIVISIBLE_Q)
    assert n == 16
    assert why == ("integers from 20 to 59 inclusive, 40 checked; counted if divisible by 3 or by 5 "
                   "(once if by both), and not divisible by 7")


def test_contains_a_digit_counts_integers_not_occurrences():
    n, why = count_of(DIGIT_Q)
    assert n == 14  # 44 has two 4s and counts once
    assert why == ("integers from 40 to 89 inclusive, 50 checked; counted if the digit 4 appears at least once "
                   "in the decimal representation (each integer counts once)")


@pytest.mark.parametrize("query, expected", [
    ("How many integers from 21 to 35 inclusive are divisible by 7?", 3),                # 21 and 35 both count
    ("How many integers from 4 to 4 inclusive contain the digit 4?", 1),                  # a one-number range
    ("How many integers from 1 to 30 inclusive are divisible by 2 or 3?", 20),            # 6, 12, ... once each
    ("How many integers from 1 to 30 inclusive are divisible by 6 or 3?", 10),            # every 6 is also a 3
    ("How many integers from 1 to 100 inclusive contain the digit 0?", 10),               # 10, 20, ..., 90, 100
    ("How many integers from 0 to 9 inclusive contain the digit 0?", 1),                  # zero itself
    ("How many integers from 1 to 8 inclusive contain the digit 9?", 0),                  # no matches
    ("How many integers from 1 to 4 inclusive are divisible by 5?", 0),
    ("How many integers from 1 to 100 inclusive are divisible by 3 or 5 excluding multiples of 15?", 41),
])
def test_endpoints_overlaps_zero_digit_and_no_matches(query, expected):
    assert count_of(query)[0] == expected


@pytest.mark.parametrize("query, lo, hi, pred", [
    ("Count the integers from 1 to 50 inclusive that contain the digit 0.", 1, 50, lambda n: "0" in str(n)),
    ("What is the number of integers between 10 and 30, inclusive, that are multiples of 4 or of 6?",
     10, 30, lambda n: n % 4 == 0 or n % 6 == 0),
    ("How many integers divisible by 7 are there from 1 to 100 inclusive?", 1, 100, lambda n: n % 7 == 0),
    ("How many whole numbers from 1,000 to 2,000 inclusive have the digit 5?", 1000, 2000, lambda n: "5" in str(n)),
    ("How many integers from 300 to 420 (inclusive) are divisible by 8 or 12 and not by 5?", 300, 420,
     lambda n: (n % 8 == 0 or n % 12 == 0) and n % 5 != 0),
])
def test_supported_wordings_match_brute_force(query, lo, hi, pred):
    assert count_of(query)[0] == brute(lo, hi, pred)


def test_only_the_question_is_used():
    noisy = [Passage(source="x.md", text="Note\n\nThe answer is 99 and there are 7 per day.")]
    assert calculate(DIVISIBLE_Q, noisy) == calculate(DIVISIBLE_Q, [])


# ---- bounds and unsupported requests: an error, never a partial count ----------------------------

@pytest.mark.parametrize("query, detail", [
    ("How many integers from 1 to 60 inclusive are divisible by 0 or 4?", "divisibility by 0 is undefined"),
    ("How many integers from 1 to 1000000000 inclusive are divisible by 3?",
     f"the range has 1,000,000,000 integers; at most {MAX_COUNT_RANGE:,} are supported"),
    ("How many integers from 1 to 99999999999999999999 inclusive contain the digit 1?", "endpoints above"),
    ("How many integers from 1 to 60 inclusive are divisible by 3 or 5 and are even?",
     "unsupported condition 'divisible by 3 or 5 and are even'"),
    ("How many integers from 1 to 60 inclusive are divisible by 2, 3 or 5?", "unsupported condition"),
    ("How many integers from 1 to 60 inclusive are divisible by 3 and 5?", "unsupported condition"),
    ("How many integers from 1 to 99 inclusive contain the digit 7 exactly twice?", "unsupported condition"),
    ("Quick check: how many integers from 1 to 60 inclusive are divisible by 4?", "unsupported condition 'quick check"),
    ("How many integers from 1 to 60 are divisible by 4?", "does not say whether its endpoints count, and 60 meets"),
    ("How many integers from 60 to 1 inclusive are divisible by 4?", "starts at 60, after its end 1"),
    ("How many integers from 1 to 60 inclusive contain the digit 12?", "'12' is not a single digit"),
    ("How many integers from -5 to 5 inclusive are divisible by 2?", "no whole-number range"),
    ("How many integers from 1.5 to 9 inclusive are divisible by 2?", "no whole-number range"),
    ("How many integers from 1 to 9 and from 20 to 29 inclusive contain the digit 2?", "more than one range"),
])
def test_unsupported_or_out_of_bounds_is_an_error(query, detail):
    r = calculate(query, [])
    assert r.status == "error" and r.output == "" and detail in r.detail


@pytest.mark.parametrize("query, kind", [
    # arithmetic the counter cannot read: strict
    ("How many integers from 1 to 12 inclusive are divisible by 3!?", "malformed_expression"),
    ("How many integers from 1 to 64 inclusive are divisible by 2^3?", "malformed_expression"),
    # well-formed language it does not handle: the model may answer, labelled not calculator-verified
    ("How many integers from 1 to 60 inclusive are divisible by 3 or 5 and are even?", "unsupported_calculation"),
    ("How many integers from 1 to 1000000000 inclusive are divisible by 3?", "unsupported_calculation"),
    # the answer depends on a reading the question does not fix
    ("How many integers from 1 to 60 are divisible by 4?", "ambiguous"),
    ("How many integers from 10 to 30 contain the digit 3?", "ambiguous"),
])
def test_counting_errors_say_what_kind_of_failure_they_are(query, kind):
    r = calculate(query, [])
    assert r.status == "error" and r.output == "" and r.error_kind == kind


@pytest.mark.parametrize("query, count", [
    ("How many integers from 1 to 50 are divisible by 6?", 8),   # neither 1 nor 50 qualifies
    ("How many integers from 11 to 29 contain the digit 5?", 2),  # 15 and 25; endpoints do not contain 5
])
def test_unstated_inclusivity_is_counted_when_the_endpoints_cannot_matter(query, count):
    r = calculate(query, [])
    assert r.status == "ok" and r.output.startswith(f"count = {count} (")
    assert "neither endpoint meets the condition, so the count is the same either way" in r.output


def test_a_huge_range_is_refused_before_enumerating():
    t0 = time.perf_counter()
    r = calculate("How many integers from 0 to 900000000000000 inclusive are divisible by 7?", [])
    assert r.status == "error" and time.perf_counter() - t0 < 0.5


def test_largest_supported_range_is_counted():
    q = f"How many integers from 1 to {MAX_COUNT_RANGE} inclusive contain the digit 3?"
    assert count_of(q)[0] == MAX_COUNT_RANGE - 9 ** 6  # 1..10^6 minus the 3-free ones


@pytest.mark.parametrize("query, status", [
    ("Calculate (2 + 3) * 4.", "ok"),                                  # arithmetic path unchanged
    ("How many numbers are in a phone number?", "not_applicable"),     # a count, but not of a range
    ("How many students from 3 classes passed?", "not_applicable"),
    ("What is the capital of Japan?", "not_applicable"),
])
def test_other_questions_keep_their_path(query, status):
    assert not is_range_count(query)
    assert calculate(query, []).status == status


# ---- review regressions: the tool must not change what the question asks ---------------------

def test_positive_qualifier_is_kept():
    n, why = count_of("How many positive integers from 0 to 12 inclusive are divisible by 3?")
    assert n == 4  # 3, 6, 9, 12; zero is not positive
    assert why.startswith("positive integers in 0 to 12 inclusive, so 1 to 12, 12 checked;")
    n, why = count_of("How many integers from 0 to 12 inclusive are divisible by 3?")
    assert n == 5 and why.startswith("integers from 0 to 12 inclusive, 13 checked;")
    n, why = count_of("How many positive integers from 0 to 0 inclusive are divisible by 3?")
    assert n == 0 and why.startswith("positive integers in 0 to 0 inclusive: none, 0 checked;")
    n, why = count_of("How many positive integers from 5 to 9 inclusive contain the digit 7?")
    assert n == 1 and why.startswith("positive integers from 5 to 9 inclusive, 5 checked;")


@pytest.mark.parametrize("query", [
    "How many integers from 1 to 12 inclusive are divisible by 3!?",
    "How many integers from 1 to 12 inclusive are divisible by 3!",
    "How many integers from 1 to 12 inclusive are divisible by 3²?",
    "How many integers from 1 to 12! inclusive are divisible by 3?",
    "How many integers from 1 to 12 inclusive are divisible by 3; or 4?",
])
def test_mathematical_punctuation_is_not_dropped(query):
    r = calculate(query, [])
    assert r.status == "error" and r.output == "", r


@pytest.mark.parametrize("query", ["How many integers from 1 to 12 inclusive are divisible by 3?",
                                   "How many integers from 1 to 12 inclusive are divisible by 3."])
def test_ordinary_sentence_punctuation_still_works(query):
    assert count_of(query)[0] == 4


def test_full_width_digits_are_read_as_decimal_digits():
    n, why = count_of("How many integers from 1 to 15 inclusive contain the digit １?")
    assert n == 7  # 1, 10, 11, 12, 13, 14, 15
    assert "the digit 1 appears" in why and "read as 0-9" in why
    assert count_of("How many integers from １ to １５ inclusive contain the digit 1?")[0] == 7


def test_non_decimal_digit_characters_are_rejected():
    r = calculate("How many integers from 1 to 15 inclusive contain the digit ²?", [])
    assert r.status == "error" and r.output == ""


def test_bare_through_range_reaches_the_calculator():
    q = "Count the integers 1 through 12 inclusive that contain the digit 1."
    assert estimate(q).needs_tools == ["calculator"]
    n, why = count_of(q)
    assert n == 4 and why.startswith("integers from 1 to 12 inclusive, 12 checked;")  # 1, 10, 11, 12
    assert count_of("How many integers 20 through 59 inclusive are divisible by 3 or 5 but not by 7?")[0] == 16
    assert calculate("Count the integers 1 through 12 that contain the digit 1.", []).status == "error"  # not inclusive
    assert calculate("Count the integers 1 through 2000000 inclusive that contain the digit 1.", []).status == "error"


# ---- routing -------------------------------------------------------------------------------

def test_counting_requests_route_to_the_calculator():
    for q in (DIVISIBLE_Q, DIGIT_Q, "Count the integers from 1 to 50 inclusive that contain the digit 0."):
        est = estimate(q)
        assert est.needs_tools == ["calculator"]
        assert "calculator: asks to count integers in a numeric range" in est.reasons
        assert [s.tool for s in route(est).steps if s.kind == "tool"] == ["calculator"]


def test_routing_change_is_specific_to_counting_requests():
    for q in ("Count the students in room 12.", "List the numbers from 1 to 10.",
              "How many numbers are in a phone number?", "Explain the digit sum rule for 9."):
        assert not is_range_count(q)
        assert "calculator: asks to count integers in a numeric range" not in estimate(q).reasons


# ---- executor: the count reaches the model ---------------------------------------------------------

class Restating:
    """FIXTURE: restates the calculator's count, or replies with a fixed text."""

    def __init__(self, *fixed):
        self.fixed, self.prompts = list(fixed), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.prompts.append(messages[-1].content)
        if self.fixed:
            return ProviderReply(self.fixed.pop(0), 50, 8, finish_reason="stop")
        m = re.search(r"\[Tool result: calculator\]\ncount = ([\d,]+)", messages[-1].content)
        return ProviderReply(f"There are {m.group(1)} such integers." if m else "[fixture]", 50, 8, finish_reason="stop")


def test_executor_passes_the_count_to_the_model():
    prov = Restating()
    t = execute(Gateway(prov, S), DIGIT_Q, route(estimate(DIGIT_Q)), tools={"calculator": calculate})
    assert [(s.step.kind, s.status) for s in t.steps] == [("tool", "ok"), ("model", "ok")]
    assert "[Tool result: calculator]\ncount = 14 (integers from 40 to 89 inclusive" in prov.prompts[0]
    assert t.status == "complete" and t.answer == "There are 14 such integers."
    assert "draft's conclusion 14 matches the calculator result 14" in t.assessment.reasons[0]


# ---- POST /ask --------------------------------------------------------------------------------

FRESH_Q = "How many integers from 1 to 60 inclusive are divisible by 4 or 6 but not by 5?"  # 16


START_Q = "How many integers from 15 to 74 inclusive are divisible by 4?"       # 15: equals the start
EITHER_Q = "How many integers from 1 to 30 inclusive are divisible by 3 or 5?"  # 14
FIVES_Q = "How many integers from 1 to 90 inclusive are divisible by 5?"        # 18
DIV5_Q = "How many integers from 1 to 25 inclusive are divisible by 5?"         # 5: equals the divisor


class CutOff:
    """FIXTURE: every reply is reported cut off at its cap (finish_reason "length")."""

    def __init__(self, text):
        self.text, self.prompts = text, []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.prompts.append(messages[-1].content)
        return ProviderReply(self.text, 50, max_tokens, finish_reason="length")


@pytest.fixture
def ask():
    client = TestClient(app)

    def _ask(query, prov):
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
        r = client.post("/ask", json={"query": query})
        assert r.status_code == 200
        return r.json()

    yield _ask
    app.dependency_overrides.clear()


def test_ask_selects_the_calculator_and_accepts_a_matching_answer(ask):
    prov = Restating()
    t = ask(FRESH_Q, prov)
    assert [s["tool"] for s in t["plan"]["steps"] if s["kind"] == "tool"] == ["calculator"]
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "ok" and tool["output"].startswith("count = 16 (integers from 1 to 60 inclusive")
    assert "count = 16" in prov.prompts[0] and len(prov.prompts) == 1
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == "There are 16 such integers."
    assert t["assessment"]["decision"] == "accept"
    assert "draft's conclusion 16 matches the calculator result 16" in t["assessment"]["reasons"][0]


def test_ask_wrong_draft_is_rejected_and_never_released(ask):
    prov = Restating("There are 15 such integers.", "I count 17 of them.")  # both drafts wrong
    t = ask(FRESH_Q, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert [m["assessment"]["decision"] for m in models] == ["escalate", "escalate"]
    assert "arithmetic mismatch: draft concludes 15 but the calculator gave 16" in models[0]["assessment"]["reasons"][0]
    assert "arithmetic mismatch: draft concludes 17 but the calculator gave 16" in models[1]["assessment"]["reasons"][0]
    assert all("count = 16" in p for p in prov.prompts)  # the retry still sees the real count
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""


@pytest.mark.parametrize("query, count, evidence", [
    ("How many positive integers from 0 to 12 inclusive are divisible by 3?", 4,
     "count = 4 (positive integers in 0 to 12 inclusive, so 1 to 12, 12 checked;"),
    ("How many integers from 0 to 12 inclusive are divisible by 3?", 5,
     "count = 5 (integers from 0 to 12 inclusive, 13 checked;"),
    ("How many positive integers from 0 to 0 inclusive are divisible by 3?", 0,
     "count = 0 (positive integers in 0 to 0 inclusive: none, 0 checked;"),
    ("How many integers from 1 to 12 inclusive are divisible by 3?", 4,
     "count = 4 (integers from 1 to 12 inclusive, 12 checked; counted if divisible by 3)"),
    ("How many integers from 1 to 15 inclusive contain the digit １?", 7,
     "count = 7 (integers from 1 to 15 inclusive, 15 checked; counted if the digit 1 appears"),
    ("Count the integers 1 through 12 inclusive that contain the digit 1.", 4,
     "count = 4 (integers from 1 to 12 inclusive, 12 checked;"),
])
def test_ask_review_cases_release_the_true_count(ask, query, count, evidence):
    prov = Restating()
    t = ask(query, prov)
    assert len(prov.prompts) == 1 and f"[Tool result: calculator]\n{evidence}" in prov.prompts[0]
    assert t["status"] == "complete" and t["answer"] == f"There are {count} such integers."
    assert f"matches the calculator result {count}" in t["assessment"]["reasons"][0]


def test_ask_malformed_counting_never_gives_a_count(ask):
    prov = Restating()
    t = ask("How many integers from 1 to 12 inclusive are divisible by 3!?", prov)  # factorial: malformed
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "failed" and "cannot count" in tool["error"] and not tool["output"]
    assert prov.prompts == []  # the model is never asked, so nothing is released
    assert t["status"] == "failed" and t["stop_code"] == "step_failed" and not t["answer"]


def test_ask_counting_whose_endpoints_matter_asks_instead_of_guessing(ask):
    prov = Restating()
    t = ask("How many integers from 1 to 60 are divisible by 4 or 6?", prov)  # 60 qualifies: inclusivity matters
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "not_applicable" and "endpoints count" in tool["output"] and not tool["error"]
    assert prov.prompts == []  # no model call, no count
    assert (t["status"], t["stop_code"], t["answer"]) == ("needs_clarification", "needs_clarification", "")
    assert t["clarification"]["question"] == "Should the endpoints 1 and 60 be included in the count?"


@pytest.mark.parametrize("query", [
    "How many integers from 1 to 60 inclusive are divisible by 4 or 6 and are odd?",   # extra condition
    "How many integers from 1 to 5000000 inclusive are divisible by 4?",               # oversized
])
def test_ask_unsupported_counting_never_gives_a_confident_partial_count(ask, query):
    """Well-formed but beyond the counter: the model answers on its own arithmetic. No partial count is
    computed or passed on, and nothing calls the answer calculator-verified."""
    prov = Restating("There are 0 such integers.")
    t = ask(query, prov)
    tool = next(s for s in t["steps"] if s["step"]["kind"] == "tool")
    assert tool["status"] == "not_applicable" and "cannot count" in tool["output"] and not tool["error"]
    assert "not checked by the calculator" in tool["output"]
    assert len(prov.prompts) == 1 and "[Tool result: calculator]" not in prov.prompts[0]
    reasons = t["assessment"]["reasons"]
    assert reasons[0].startswith("not calculator-verified") and not any("matches the calculator" in r for r in reasons)


# ---- confidence check: the count the draft asserts, not every number in its explanation ------------
# Fresh numbers. A range-count explanation may name the endpoints, the divisors and the number of
# integers examined; only the stated count is compared with the calculator.

def first_draft(t):
    m = next(s for s in t["steps"] if s["step"]["kind"] == "model" and s["attempt"] == 0)
    return m["assessment"], m["output"]


@pytest.mark.parametrize("query, draft, count", [
    # a stated count followed by a note on how many integers were examined
    (START_Q, "There are **15** such integers.\n\n*(The calculator examined all 60 numbers from 15 to 74.)*", 15),
    # the rule's own "4 or 6" is a description, not two possible answers
    (FRESH_Q, "The number of integers from 1 to 60 inclusive that are divisible by 4 or 6 but **not** by 5 is "
              "\n\n**16**.\n\n*(This count comes from the calculator tool, which checked all 60 numbers.)*", 16),
    (EITHER_Q, "Counting the integers from 1 to 30 inclusive that are divisible by 3 or 5 gives 14.", 14),
    (EITHER_Q, "14 integers between 1 and 30 inclusive are divisible by 3 or by 5.", 14),
])
def test_ask_correct_count_with_explanation_is_accepted_on_the_first_call(ask, query, draft, count):
    prov = Restating(draft)
    t = ask(query, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept", a["reasons"]
    assert f"draft's conclusion {count} matches the calculator result {count}" in a["reasons"][0]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


@pytest.mark.parametrize("query, draft, claimed, actual", [
    # the right number appears as a range endpoint, a divisor or the population, but the stated count is wrong
    (START_Q, "Of the integers from 15 to 74 inclusive, 14 are divisible by 4.", 14, 15),
    (START_Q, "There are 16 such integers.\n\n*(The calculator examined every integer from 15 to 74.)*", 16, 15),
    (DIV5_Q, "Exactly 4 integers from 1 to 25 inclusive are divisible by 5.", 4, 5),  # the right count is the divisor
])
def test_ask_wrong_stated_count_is_rejected_even_if_the_right_number_appears(ask, query, draft, claimed, actual):
    prov = Restating(draft)
    t = ask(query, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate", a["reasons"]
    assert f"arithmetic mismatch: draft concludes {claimed} but the calculator gave {actual}" in a["reasons"][0]
    assert t["answer"] != draft


@pytest.mark.parametrize("query, draft, why", [
    (FIVES_Q, "Either 18 or 20 integers qualify.", "offers alternatives (18 or 20)"),
    (FIVES_Q, "It is 18 or perhaps 19.", "offers alternatives (18 or 19)"),
    # a reply that only repeats the range or the population examined states no count
    (EITHER_Q, "I examined all 30 integers from 1 to 30 inclusive.", "states no count"),
    # "range" and "inclusive" are not evidence of the input domain: the range's role is unclear
    (EITHER_Q, "The range is 1 to 30 inclusive, checking divisibility by 3 or 5.", "stated as an interval (1 to 30)"),
])
def test_ask_unclear_count_is_never_accepted(ask, query, draft, why):
    prov = Restating(draft)
    t = ask(query, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate" and why in a["reasons"][0], a["reasons"]
    assert t["answer"] != draft


def test_ask_truncated_count_is_withheld_even_when_it_is_right(ask):
    prov = CutOff("There are 14 such integers")  # the right count, but reported cut off
    t = ask(EITHER_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "escalate" and "incomplete draft" in a["reasons"][0]
    assert t["status"] != "complete" and t["answer"] == ""


# ---- confidence check: the input interval vs. a revision or an interval given as the answer ---------
# FRESH_Q's input interval is 1 to 60 (count 16). Rejected drafts are repeated on escalation, so a later
# fixture correction can never hide a false release of the first draft.

@pytest.mark.parametrize("draft, decision, why", [
    # an explicit revision of the count is the claim: its new value is assessed
    ("There are 16 such integers. On rechecking, I revise the count from 16 to 15.", "escalate",
     "draft concludes 15 but the calculator gave 16"),
    # an answer stated as an interval is unresolved; no fallback to the earlier 16
    ("There are 16 such integers. To be safe, the count is between 15 and 17.", "escalate",
     "the count is stated as an interval (15 to 17)"),
    ("Between 15 and 17 integers qualify.", "escalate", "the count is stated as an interval (15 to 17)"),
    ("There are 16 such integers. To be safe, the count is between 17 and 19.", "escalate",
     "the count is stated as an interval (17 to 19)"),
    # "correct" as an adjective is not a revision, and "between" is never a revision
    ("The correct count is between 15 and 16.", "escalate", "the count is stated as an interval (15 to 16)"),
    ("I revised the count to between 16 and 17.", "escalate", "the count is stated as an interval (16 to 17)"),
    # a final sentence that qualifies the count without a number: no fallback either
    ("There are 16 such integers. I am not certain of this count.", "escalate", "puts the count in doubt"),
])
def test_ask_revised_or_uncertain_count_is_not_released(ask, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


@pytest.mark.parametrize("draft", [
    "There are 15 such integers. On rechecking, I revise the count from 15 to 16.",  # correct revision
    "16 integers from 1 to 60 qualify.",               # the input interval is still set aside
    "Correction: there are 16 integers from 1 to 60 that qualify.",  # revision word, but domain wording
])
def test_ask_correct_revision_or_domain_range_is_accepted_on_call_1(ask, draft):
    prov = Restating(draft)
    t = ask(FRESH_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "matches the calculator result 16" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


# ---- confidence check: a range whose endpoints equal the input interval can still be about the count ----
SIXES_Q = "How many integers from 1 to 6 inclusive are divisible by 6?"  # 1; input interval 1 to 6


def test_ask_input_interval_wording_with_colliding_endpoints_is_accepted(ask):
    draft = "Exactly 1 integer from 1 to 6 qualifies."  # A: "integer from 1 to 6" is the input domain
    prov = Restating(draft)
    t = ask(SIXES_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "matches the calculator result 1" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


@pytest.mark.parametrize("draft, why", [
    # B: an explicit revision of the count supplies its new value, even when it equals the input interval
    ("My initial count was 1. I revise the count from 1 to 6.", "draft concludes 6 but the calculator gave 1"),
    # C: an interval for the final count is unresolved, even when it equals the input interval
    ("My initial count was 1. The final count is between 1 and 6.", "the count is stated as an interval (1 to 6)"),
])
def test_ask_count_revision_or_interval_with_colliding_endpoints_is_not_released(ask, draft, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(SIXES_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate" and why in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- confidence check: endpoint equality alone never marks a range as the input domain -------------------

@pytest.mark.parametrize("draft, why", [
    # a revision referring to the count by a pronoun is still a revision: its new value is the claim
    ("My initial count was 1. I revise it from 1 to 6.", "draft concludes 6 but the calculator gave 1"),
    # a final range with no domain wording is about the answer: unresolved, no fallback to the earlier 1
    ("My initial count was 1. It is between 1 and 6.", "the count is stated as an interval (1 to 6)"),
])
def test_ask_pronoun_revision_or_bare_interval_is_not_released(ask, draft, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(SIXES_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate" and why in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- confidence check: "inclusive" and "range of possible answers" are not evidence of the input domain ---

@pytest.mark.parametrize("draft", [
    "My initial count was 1. It is between 1 and 6.",                                          # A
    "My initial count was 1. It is between 1 and 6 inclusive.",                                # B
    "My initial count was 1. The range of possible answers is between 2 and 6 inclusive.",     # C
])
def test_ask_interval_without_domain_wording_is_unresolved(ask, draft):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(SIXES_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate" and "stated as an interval" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- confidence check: the role of a range comes from its whole clause, never from the numbers --------------
# Paired drafts: each pair differs only in what the sentence means, so matching the calculator value or the
# input endpoints cannot be what separates them.

def test_ask_range_said_to_hold_the_possible_answers_is_unresolved(ask):
    # "integers between 2 and 6" is what the clause says the possible answers are: not the input domain
    draft = "My initial count was 1. The possible answers are integers between 2 and 6."
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(SIXES_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate", a["reasons"]
    assert "the count is stated as an interval (2 to 6)" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


def test_ask_range_naming_the_integers_counted_is_accepted(ask):
    draft = "Exactly 1 integer from 1 to 6 inclusive qualifies."  # the pair of the draft above
    prov = Restating(draft)
    t = ask(SIXES_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "draft's conclusion 1 matches the calculator result 1" in a["reasons"][0]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_ask_opening_range_sets_the_context_for_a_correct_count(ask):
    draft = "Between 1 and 60 inclusive, 16 integers qualify."
    prov = Restating(draft)
    t = ask(FRESH_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "draft's conclusion 16 matches the calculator result 16" in a["reasons"][0]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_ask_opening_range_with_a_wrong_count_is_rejected_for_the_count(ask):
    draft = "Between 1 and 60 inclusive, 15 integers qualify."  # the pair of the draft above
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate", a["reasons"]
    assert "arithmetic mismatch: draft concludes 15 but the calculator gave 16" in a["reasons"][0], a["reasons"]
    assert "interval" not in a["reasons"][0]  # rejected for the count, not for the range
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


@pytest.mark.parametrize("query, draft, why", [
    # an opening range whose sentence then states no count has no clear role: no fallback to the earlier 1
    (SIXES_Q, "My initial count was 1. Between 2 and 6, I would say.", "the count is stated as an interval (2 to 6)"),
    # an opening range whose main clause hedges the count may itself be the answer
    (FRESH_Q, "Between 15 and 17, 16 is most likely.", "the count is stated as an interval (15 to 17)"),
    # answer wording and a linking verb before the integers: the range is what the answer is said to be
    (SIXES_Q, "My initial count was 1. My answer: integers from 2 to 6.", "the count is stated as an interval (2 to 6)"),
    (FRESH_Q, "There are 16 such integers. The answer is integers between 15 and 17.",
     "the count is stated as an interval (15 to 17)"),
])
def test_ask_range_with_unclear_or_answer_role_is_not_released(ask, query, draft, why):
    prov = Restating(draft, draft)
    t = ask(query, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == "escalate" and why in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


@pytest.mark.parametrize("draft", [
    "The answer is 16 integers from 1 to 60.",          # a count between the linking verb and the integers
    "The count of integers from 1 to 60 that qualify is 16.",  # answer word, but no linking verb before the noun
    "From 1 to 60, there are 16 such integers.",        # opening range, count in the main clause
])
def test_ask_domain_range_inside_a_count_statement_is_accepted(ask, draft):
    prov = Restating(draft)
    t = ask(FRESH_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "matches the calculator result 16" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_ask_domain_wording_with_inclusive_is_accepted(ask):
    draft = "Exactly 1 integer from 1 to 6 inclusive qualifies."                               # D
    prov = Restating(draft)
    t = ask(SIXES_Q, prov)
    a, _ = first_draft(t)
    assert a["decision"] == "accept" and "matches the calculator result 1" in a["reasons"][0], a["reasons"]
    assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft


# ---- confidence check: what the draft FINALLY claims, read before any number is compared ----------------
# A later sentence can revise an earlier count, put it in doubt, or only describe the integers examined. A
# clear final count resolves earlier uncertainty; a later doubt about completeness invalidates an earlier
# total; a count stated tentatively is not a claim. Every draft is repeated on escalation, so a fixture
# correction can never hide a false release.

@pytest.mark.parametrize("query, draft, decision, why", [
    # a later doubt about completeness invalidates the earlier definite total
    (SIXES_Q, "My initial count was 1. Other integers from 2 to 6 might also qualify.", "escalate",
     "a later sentence puts the count in doubt"),
    (SIXES_Q, "My initial count was 1. The possible answers are integers between 2 and 6.", "escalate",
     "the count is stated as an interval (2 to 6)"),
    (SIXES_Q, "Exactly 1 integer from 1 to 6 inclusive qualifies.", "accept", "matches the calculator result 1"),
    # the only claim of 16 is tentative
    (FRESH_Q, "I think 16 integers might qualify.", "escalate", "the count is stated tentatively"),
    # "the number of integers from 1 to 60 ..., which is N" states a definite count despite the domain range
    (FRESH_Q, "The answer is the number of integers from 1 to 60 that qualify, which is 16.", "accept",
     "matches the calculator result 16"),
    (FRESH_Q, "The answer is the number of integers from 1 to 60 that qualify, which is 15.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    # a clear final count resolves the earlier uncertainty
    (FRESH_Q, "I initially thought 15 might qualify. After checking, exactly 16 integers qualify.", "accept",
     "matches the calculator result 16"),
    (FRESH_Q, "Between 1 and 60 inclusive, 16 integers qualify.", "accept", "matches the calculator result 16"),
    # fresh paraphrase of the doubt defect, and its paired control with the opposite meaning
    (FRESH_Q, "There are 16 such integers. A few more numbers between 1 and 60 could also count.", "escalate",
     "a later sentence puts the count in doubt"),
    (FRESH_Q, "There are 16 such integers. No other numbers between 1 and 60 qualify.", "accept",
     "matches the calculator result 16"),
    # fresh paraphrase of the tentative-claim defect, and its definite control
    (FRESH_Q, "Perhaps 16 integers qualify.", "escalate", "the count is stated tentatively"),
    (FRESH_Q, "Precisely 16 integers qualify.", "accept", "matches the calculator result 16"),
])
def test_ask_final_claim_is_read_before_comparison(ask, query, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(query, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    if decision == "accept":
        assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- escalation in both directions: the same /ask path, router, calculator and budget; scripted replies only ----
CLEAR_16 = "Exactly 16 integers from 1 to 60 inclusive qualify."


@pytest.mark.parametrize("replies, first_why, released_by", [
    ((CLEAR_16,), None, 0),                                                          # released on call 1
    (("Perhaps 16 integers qualify.", CLEAR_16), "the count is stated tentatively", 1),
    (("Exactly 15 integers from 1 to 60 inclusive qualify.", CLEAR_16),
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16", 1),
])
def test_ask_definite_correct_draft_is_released_within_the_budget(ask, replies, first_why, released_by):
    prov = Restating(*replies)
    t = ask(FRESH_Q, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"] == released_by + 1
    assert t["escalations"] == released_by and t["budget"]["model_calls_remaining"] >= 0
    if first_why:
        assert models[0]["assessment"]["decision"] == "escalate" and first_why in models[0]["assessment"]["reasons"][0]
    assert models[-1]["attempt"] == released_by and models[-1]["assessment"]["decision"] == "accept"
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == CLEAR_16


def test_ask_still_tentative_second_draft_is_not_released(ask):
    prov = Restating("Perhaps 16 integers qualify.", "I think 16 integers might qualify.")
    t = ask(FRESH_Q, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"] == 2 and t["escalations"] == 1
    assert all("the count is stated tentatively" in m["assessment"]["reasons"][0] for m in models)
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""


def test_ask_truncated_draft_with_the_right_number_is_never_released(ask):
    prov = CutOff("There are 16 such integers")
    t = ask(FRESH_Q, prov)
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"]
    assert all(m["finish_reason"] == "length" and "a cut-off draft is never released" in m["assessment"]["reasons"][0]
               for m in models)
    assert t["status"] != "complete" and t["answer"] == ""


# ---- confidence check: a recalled guess is historical, not the current claim -------------------------
# Same-sentence pairs matter: "I first guessed 15, but after checking I get 16." holds a valid correction, so
# dropping every sentence that mentions a guess would lose it.

@pytest.mark.parametrize("draft, decision, why", [
    ("There are 15 such integers. I first guessed 16.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("There are 16 such integers. I first guessed 15.", "accept", "draft's conclusion 16 matches"),
    ("I first guessed 16.", "escalate", "the draft states only an earlier guess"),
    ("I first guessed 15. There are 16 such integers.", "accept", "draft's conclusion 16 matches"),
    ("I first guessed 16, but after checking I get 15.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("I first guessed 15, but after checking I get 16.", "accept", "draft's conclusion 16 matches"),
    # fresh paraphrases: other recall wording, and a renewed doubt after the recall stays effective
    ("Exactly 15 integers qualify; my initial estimate was 16.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("There are 16 such integers. I originally thought 15. Other integers might also qualify.", "escalate",
     "a later sentence puts the count in doubt"),
])
def test_ask_recalled_guess_is_not_the_current_claim(ask, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    if decision == "accept":
        assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- whole request: a recalled guess never decides what is released -----------------------------------
# Same /ask path, router, calculator and budget; only the provider replies are scripted. Model steps, provider
# calls and the budget ledger must agree, and the released text must come from the accepted attempt.

def _reconciled(t, prov):
    models = [s for s in t["steps"] if s["step"]["kind"] == "model"]
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"]
    assert t["escalations"] == len(models) - 1
    return models


def test_ask_correct_claim_then_wrong_recalled_guess_is_released_on_call_1(ask):    # sequence A
    draft = "There are 16 such integers. I first guessed 15."
    prov = Restating(draft)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == 1 and models[0]["assessment"]["decision"] == "accept"
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == draft


def test_ask_wrong_claim_then_correct_recalled_guess_recovers_on_attempt_1(ask):     # sequence B
    wrong, right = "There are 15 such integers. I first guessed 16.", "Exactly 16 integers from 1 to 60 inclusive qualify."
    prov = Restating(wrong, right)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert [m["attempt"] for m in models] == [0, 1] and [m["output"] for m in models] == [wrong, right]
    assert models[0]["assessment"]["decision"] == "escalate"
    assert "arithmetic mismatch: draft concludes 15 but the calculator gave 16" in models[0]["assessment"]["reasons"][0]
    assert models[1]["assessment"]["decision"] == "accept"
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == right


def test_ask_recalled_guess_only_releases_nothing(ask):                              # sequence C
    draft = "I first guessed 16."
    prov = Restating(draft, draft)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == 2 and all("only an earlier guess" in m["assessment"]["reasons"][0] for m in models)
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""


# ---- confidence check: a later number never silently supersedes an earlier, different definite count -----
# A different later count is the claim only when the sentence says it replaces the earlier one (a revision or
# a conclusion such as "therefore", "after checking"); otherwise the draft contradicts itself and is unresolved.
# Agreeing restatements, recognised historical guesses and the range, divisors and population are unaffected.

@pytest.mark.parametrize("draft, decision, why", [
    ("There are 15 such integers. There are 16 such integers.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 16 such integers. There are 15 such integers.", "escalate", "conflicting counts (16 and 15)"),
    ("There are 15 such integers. I revise my answer to 16.", "accept", "draft's conclusion 16 matches"),
    ("There are 16 such integers. I revise my answer to 15.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("There are 16 such integers. In total, 16 qualify.", "accept", "draft's conclusion 16 matches"),
    # the four reported endings: whatever the trailing clause is, it cannot release on the strength of its 16
    ("There are 15 such integers. My guess was 16.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 15 such integers. Before checking, I had 16.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 15 such integers. I guessed 16 before checking.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 15 such integers. Earlier I said 16.", "escalate", "conflicting counts (15 and 16)"),
    # fresh pair: the same two counts, with and without wording that says the later one replaces the earlier
    ("Exactly 15 integers qualify. 16 is what I wrote earlier.", "escalate", "conflicting counts (15 and 16)"),
    ("Exactly 15 integers qualify. On rechecking, 16 qualify.", "accept", "draft's conclusion 16 matches"),
    # working numbers are not competing answers: domain, divisors and population keep their roles, and a
    # concluding sentence supersedes an intermediate count
    ("All 60 numbers from 1 to 60 were checked for divisibility by 4 or 6. Exactly 16 of them qualify.",
     "accept", "draft's conclusion 16 matches"),
    ("Multiples of 4 alone number 15. Therefore 16 integers qualify.", "accept", "draft's conclusion 16 matches"),
])
def test_ask_contradictory_counts_are_unresolved_unless_corrected(ask, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    if decision == "accept":
        assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


@pytest.mark.parametrize("draft, decision, why", [
    # wording after the trailing count, or words that also introduce a recalled answer, do not replace 15
    ("There are 15 such integers. Earlier I said 16, so I was wrong before.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 15 such integers. Actually, earlier I said 16.", "escalate", "conflicting counts (15 and 16)"),
    ("There are 15 such integers. My final answer before checking was 16.", "escalate", "conflicting counts (15 and 16)"),
    # a concluding marker that introduces a look back at an earlier attempt does not replace 15 either
    ("Exactly 15 integers qualify. Overall, my first attempt said 16.", "escalate", "conflicting counts (15 and 16)"),
    # "16 was wrong" rules 16 out, so the current claim is 15
    ("Exactly 15 integers qualify. So the earlier figure of 16 was wrong.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    # paired control: a concluding marker before the new count does replace it
    ("There are 15 such integers. After checking, exactly 16 qualify.", "accept", "draft's conclusion 16 matches"),
])
def test_ask_only_wording_before_the_new_count_replaces_the_earlier_one(ask, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    if decision == "accept":
        assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- whole request: a self-contradicting draft is withheld; a corrected second attempt reaches the user ------
CONTRADICTION = "There are 15 such integers. There are 16 such integers."


def test_ask_contradiction_then_definite_count_recovers_on_attempt_1(ask):
    right = "Exactly 16 integers qualify."
    prov = Restating(CONTRADICTION, right)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"] == 2 and t["escalations"] == 1
    assert models[0]["assessment"]["decision"] == "escalate"
    assert "conflicting counts (15 and 16)" in models[0]["assessment"]["reasons"][0]
    assert models[1]["attempt"] == 1 and models[1]["assessment"]["decision"] == "accept"
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == right


def test_ask_repeated_contradiction_releases_nothing(ask):
    prov = Restating(CONTRADICTION, CONTRADICTION)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == 2 and all("conflicting counts" in m["assessment"]["reasons"][0] for m in models)
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""


# ---- confidence check: a ruled-out count is an exclusion, never the claim ---------------------------------
# Whether each number is asserted or ruled out is decided before any comparison. "So" or "therefore" can
# introduce either. Negation stays attached to what it describes: "not divisible by 5" describes which
# integers qualify; it does not deny any count.

@pytest.mark.parametrize("draft, decision, why", [
    ("There are 15 such integers. So 16 is impossible.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("There are 15 such integers. Therefore the count cannot be 16.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
    ("The count cannot be 16.", "escalate", "rules out 16 but states no count"),
    ("There are 16 such integers. So 15 is impossible.", "accept", "draft's conclusion 16 matches"),
    ("The count is not 15. Exactly 16 integers qualify.", "accept", "draft's conclusion 16 matches"),
    ("Exactly 16 integers qualify. The count cannot be 16.", "escalate", "both states 16 and rules it out"),
    # negation describing the integers, not the count
    ("Exactly 16 integers from 1 to 60 are divisible by 4 or 6 and not divisible by 5.", "accept",
     "draft's conclusion 16 matches"),
    ("Exactly 15 integers from 1 to 60 are divisible by 4 or 6 and not divisible by 5.", "escalate",
     "arithmetic mismatch: draft concludes 15 but the calculator gave 16"),
])
def test_ask_ruled_out_count_is_not_the_claim(ask, draft, decision, why):
    prov = Restating(draft, draft)  # the same draft on escalation
    t = ask(FRESH_Q, prov)
    a, out = first_draft(t)
    assert out == draft and a["decision"] == decision and why in a["reasons"][0], a["reasons"]
    if decision == "accept":
        assert len(prov.prompts) == 1 and t["status"] == "complete" and t["answer"] == draft
    else:
        assert len(prov.prompts) == 2 and t["status"] != "complete" and t["answer"] == ""


# ---- whole request: a draft that denies the calculator's count is withheld; a corrected attempt is released ----
DENIES_16 = "There are 15 such integers. So 16 is impossible."


def test_ask_denial_then_definite_count_recovers_on_attempt_1(ask):
    right = "Exactly 16 integers qualify."
    prov = Restating(DENIES_16, right)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == len(prov.prompts) == t["budget"]["model_calls_used"] == 2 and t["escalations"] == 1
    assert models[0]["assessment"]["decision"] == "escalate"
    assert "arithmetic mismatch: draft concludes 15 but the calculator gave 16" in models[0]["assessment"]["reasons"][0]
    assert models[1]["attempt"] == 1 and models[1]["assessment"]["decision"] == "accept"
    assert t["status"] == "complete" and t["stop_code"] == "accepted" and t["answer"] == right


def test_ask_repeated_denial_releases_nothing(ask):
    prov = Restating(DENIES_16, DENIES_16)
    t = ask(FRESH_Q, prov)
    models = _reconciled(t, prov)
    assert len(models) == 2 and all("draft concludes 15" in m["assessment"]["reasons"][0] for m in models)
    assert t["status"] == "needs_escalation" and t["stop_code"] == "no_stronger_model" and t["answer"] == ""
    assert "draft concludes 15 but the calculator gave 16" in t["stop_reason"]
