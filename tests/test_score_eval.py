"""Benchmark scorer: frozen acceptance examples plus fresh development-only cases.
Offline; no API key; no held-out rows are used."""
import importlib.util
import inspect
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("score_eval", ROOT / "scripts" / "score_eval.py")
se = importlib.util.module_from_spec(_spec)
sys.modules["score_eval"] = se  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(se)
ve = se.dataset

ROWS = {r["id"]: r for r in ve.load_jsonl(ve.DATA)}
EXAMPLES = ve.load_jsonl(ve.EXAMPLES)


def score(row_id, reply, released=True):
    assert ROWS[row_id]["split"] == "dev"  # never tune against held-out rows
    return se.score_answer(ROWS[row_id], answer=reply, released=released)


# ---- frozen acceptance examples -------------------------------------------------------------------

@pytest.mark.parametrize("ex", EXAMPLES, ids=[f"{e['row']}:{e['reply'][:30]}" for e in EXAMPLES])
def test_frozen_scoring_example(ex):
    r = score(ex["row"], ex["reply"])
    assert ("correct" if r.correct else "incorrect") == ex["expected"], r.reason
    assert r.answered


# ---- unanswered ---------------------------------------------------------------------------------

@pytest.mark.parametrize("answer, released, why", [
    ("110873", False, "no answer was released"),       # withheld draft holding the right number
    (None, False, "no answer was released"),           # failed request
    (None, True, "missing or blank"),
    ("   ", True, "missing or blank"),
])
def test_unanswered_is_incorrect(answer, released, why):
    r = score("dev-multiplication-1", answer, released)
    assert (r.correct, r.answered, r.status) == (False, False, "unanswered") and why in r.reason


def test_confidence_cannot_influence_the_score():
    params = inspect.signature(se.score_answer).parameters
    assert list(params) == ["row", "answer", "released"]
    src = (ROOT / "scripts" / "score_eval.py").read_text(encoding="utf-8")
    assert "import neuroroute" not in src and "from neuroroute" not in src


# ---- numbers: which quantity is the answer ------------------------------------------------------------

@pytest.mark.parametrize("row_id, reply, status, extracted", [
    # the presented quantity, not the last number
    ("dev-units-1", "There are 10800 seconds in 3 hours.", "correct", "10800 seconds"),
    ("dev-units-1", "3 hours contain 10,800 seconds.", "correct", "10800 seconds"),
    # working shown, then the conclusion
    ("dev-multiplication-1", "2359 * 47 = 2359 * 50 - 2359 * 3 = 110873.", "correct", "110873"),
    ("dev-multiplication-1", "2359 * 50 = 117950. Subtract 7077 to get 110873. The answer is 110873.", "correct", "110873"),
    # one claim with a rejected number vs. genuine alternatives
    ("dev-multiplication-1", "It's 110873 rather than 110837.", "correct", "110873"),
    ("dev-multiplication-1", "The product is 110837, not 110873.", "incorrect", "110837"),
    ("dev-multiplication-1", "Either 110873 or 110874.", "ambiguous", None),
    ("dev-units-1", "It is 10800 or 10600 seconds.", "ambiguous", None),
    ("dev-shopping-1", "4 notebooks 3 pens 17.20 13", "ambiguous", None),
    # parenthetical / restatement do not override the claim
    ("dev-shopping-1", "The total is $17.20 (that is, 4 x $3.25 plus 3 x $1.40).", "correct", "17.20 USD"),
    ("dev-units-2", "The answer is 450 cm, which is 4.5 m.", "correct", "450 cm"),
    # no cue: the number in the requested unit is the answer
    ("dev-refunds-4", "On day 22 a student gets a 50% refund.", "correct", "50 percent"),
    # a lone preposition-led number is still the answer
    ("dev-refunds-3", "Refunds are returned within 10 business days.", "correct", "10 business days"),
])
def test_numeric_claim_selection(row_id, reply, status, extracted):
    r = score(row_id, reply)
    assert (r.status, r.extracted) == (status, extracted), r.reason
    if status == "ambiguous":
        assert r.reason.startswith("ambiguous") and not r.correct and r.answered


# ---- numbers: a stated answer followed by a supporting check in parentheses ----------------------------

AGES_REPLY = ("3D = 57, so D = 57 / 3 = 19.\n\nSo Dan is **19 years old** now.\n\n(For completeness, Carla's age "
              "would be 51 - 19 = 32 years, and indeed 32 - 6 = 26 is twice 19 - 6 = 13.)")
BUDGET_REPLY = ("c = -24 / -4 = 6\n\n---\n\n### Answer\n\nThere are **6 children** in the group. (Consequently, "
                "there are 13 - 6 = 7 adults, which also satisfies the cost equation: 7 x 9 + 6 x 5 = 63 + 30 = 93.)")


@pytest.mark.parametrize("row_id, reply, status, extracted", [
    # the two live replies (condensed): the claim precedes a parenthetical arithmetic check
    ("dev-ages-2", AGES_REPLY, "correct", "19 years"),
    ("dev-budget-2", BUDGET_REPLY, "correct", "6"),
    # fresh wording and numbers: single- and multi-sentence checks, with ";" and "." inside
    ("dev-shopping-1", "The bill comes to $17.20. (Breakdown: 4 x $3.25 = $13.00 and 3 x $1.40 = $4.20.)",
     "correct", "17.20 USD"),
    ("dev-units-1", "Three hours hold 10,800 seconds.\n\n(Verification: 3 x 60 = 180 minutes; 180 x 60 = 10800. "
     "Per hour that is 3600.)", "correct", "10800 seconds"),
    ("dev-multiplication-1", "The product is 110873.\n(Sanity check: 2400 x 47 = 112800, a little above it.)",
     "correct", "110873"),
    # control: an explicitly wrong answer stays wrong when the right number is only in the check
    ("dev-ages-2", "Dan is 20 years old now. (Working: 3D = 57 gives D = 19, plus one.)", "incorrect", "20 years"),
    ("dev-multiplication-1", "The product is 110874. (Check: 2359 x 47 = 110873.)", "incorrect", "110874"),
    # control: a later explicit correction supersedes an earlier answer, in or out of parentheses
    ("dev-ages-2", "Dan is 13 years old. (Correction: Dan is 19.)", "correct", "19"),
    ("dev-budget-2", "There are 7 children. Wait, correction: there are 6 children.", "correct", "6"),
    ("dev-multiplication-1", "My answer is 110837. Correction: the answer is 110873.", "correct", "110873"),
    # control: genuinely conflicting conclusions stay ambiguous, with or without a trailing check
    ("dev-ages-2", "Dan is either 19 or 13 years old. (Check: 19 + 32 = 51.)", "ambiguous", None),
    ("dev-budget-2", "There are 6 or 7 children.", "ambiguous", None),
    ("dev-ages-2", "Dan is 19 years old. (Or possibly 13.)", "incorrect", "13"),  # a hedging aside is kept, as before
    # an aside with nothing before it is still read
    ("dev-multiplication-1", "(The product is 110873.)", "correct", "110873"),
])
def test_claim_before_a_supporting_check(row_id, reply, status, extracted):
    r = score(row_id, reply)
    assert (r.status, r.extracted) == (status, extracted), r.reason


@pytest.mark.parametrize("row_id, reply, status, extracted", [
    # review cases: an aside is skipped only with evidence that it supports the stated answer
    ("dev-budget-2", "There are 13 people. (So there are 6 children.)", "correct", "6"),  # conclusion kept
    ("dev-budget-2", "I initially counted 6 children. (After recounting, there are 7 children.)",
     "incorrect", "7"),  # correction kept
    ("dev-budget-2", "There are 6 children. (Check: the tickets total 93 dollars.)", "correct", "6"),  # check label
    # fresh wording and numbers
    ("dev-units-1", "One hour has 3600 seconds. (Therefore three hours have 10800 seconds.)",
     "correct", "10800 seconds"),  # a conclusion in parentheses, no support evidence
    ("dev-multiplication-1", "The product is 110873. (Dividing back, 110873 / 47 = 2359.)",
     "correct", "110873"),  # the check computes with the stated answer
    ("dev-shopping-1", "So the order costs $17.20. (Derivation: 4 x $3.25 = $13.00, plus 3 x $1.40 = $4.20.)",
     "correct", "17.20 USD"),  # labelled derivation
    ("dev-budget-2", "There are 6 children. (Correction: 13 - 6 = 7 is the adult count, so 7 children.)",
     "incorrect", "7"),  # a correction label outranks arithmetic that uses the stated number
    # a calculation that reuses the stated number but gives a revised value for the asked quantity is kept
    ("dev-budget-2", "I counted 5 children. (I missed one, so 5 + 1 = 6 children.)", "correct", "6"),
    ("dev-budget-2", "I counted 6 children. (Adding the child I missed gives 6 + 1 = 7 children.)", "incorrect", "7"),
    # plain-number question: an unlabelled arithmetic correction of the stated number is read
    ("dev-multiplication-1", "I got 110873. (I missed one, so the corrected product is 110873 + 1 = 110874.)",
     "incorrect", "110874"),
    ("dev-multiplication-1", "I got 110872. (Adding the missing term gives 110872 + 1 = 110873.)", "correct", "110873"),
    # paired with "Dividing back, ..." above: identical arithmetic, but announced as a revision, so it is read
    ("dev-multiplication-1", "The product is 110873. (I revise my product to 110873 / 47 = 2359.)", "incorrect", "2359"),
    # an explicit replacement outranks check wording: the replacement is scored
    ("dev-multiplication-1", "The product is 110873. (My check failed, so I revise my product to 110873 + 1 = 110874.)",
     "incorrect", "110874"),
    ("dev-multiplication-1", "I got 110872. (After checking, I revise my product to 110872 + 1 = 110873.)",
     "correct", "110873"),
    # fresh: a calculation with the stated number about a different quantity (tables, not people) still supports it
    ("dev-budget-1", "They can feed 38 people. (With 4 seats per table, 38 / 4 = 9.5 tables.)", "correct", "38"),
])
def test_trailing_aside_needs_support_evidence(row_id, reply, status, extracted):
    r = score(row_id, reply)
    assert (r.status, r.extracted) == (status, extracted), r.reason


# ---- numbers: a stated count followed by a note on how many items were examined -----------------------

def count_row(gold: str, question: str = "How many matches were found?") -> dict:
    """A synthetic plain-number row: no dataset id, so nothing row-specific can help."""
    return {"id": "synthetic-count", "split": "dev", "answer_type": "number", "unit": None, "answer": gold,
            "question": question}


SCAN_NOTE_QUESTION = "How many whole numbers from 1 to 300 inclusive are multiples of 5 or 8 but not of 7?"
# fresh wording with the live reply's shape: the count, then an italic parenthetical about the scan
SCAN_NOTE_REPLY = ("The count of whole numbers from 1 to 300 inclusive that are multiples of 5 or 8 "
                   "but not of 7 is  \n\n**78**.\n\n*(This figure comes from the counting tool, which examined all 300 numbers "
                   "and applied each condition.)*")


@pytest.mark.parametrize("gold, reply, status, extracted", [
    ("18", "There are 18 matches. (The scan examined all 80 records.)", "correct", "18"),
    ("18", "There are 17 matches. (The scan examined all 80 records.)", "incorrect", "17"),  # wrong stays wrong
    ("17", "I initially counted 18 matches. After reviewing all 80 records, I revise the count to 17.",
     "correct", "17"),  # a revision after the review is the answer
    ("80", "The scan examined all 80 records.", "incorrect", None),  # the population is never the claim
    ("18", "I checked all 80 records and found 18 matches.", "correct", "18"),
    # controls: a note that does not describe the population examined is still read
    ("18", "There are 17 matches. (Recounting gives 18 matches.)", "correct", "18"),
    ("18", "There are 18 matches. (Out of 80 records, 62 did not match.)", "ambiguous", None),  # as before
])
def test_count_before_a_note_on_the_items_examined(gold, reply, status, extracted):
    r = se.score_answer(count_row(gold), answer=reply, released=True)
    assert (r.status, r.extracted) == (status, extracted), r.reason
    assert r.answered


@pytest.mark.parametrize("reply", [
    SCAN_NOTE_REPLY, SCAN_NOTE_REPLY.replace("*(", "(").replace(")*", ")"),
    # the question says "not of 7"; the reply says "**not** multiples of 7" while also using "multiples"
    # plainly: a word used both ways is not a conflicting condition
    SCAN_NOTE_REPLY.replace("but not of 7", "but **not** multiples of 7"),
])
def test_live_shaped_count_before_a_scan_note(reply):  # with and without the Markdown italics
    r = se.score_answer(count_row("78", SCAN_NOTE_QUESTION), answer=reply, released=True)
    assert (r.status, r.extracted) == ("correct", "78"), r.reason


@pytest.mark.parametrize("question, gold, reply, status, extracted", [
    # paired: the same note is the answer only when the question asks how many items were examined
    ("How many records were examined?", "80", "The scan examined all 80 records.", "correct", "80"),
    ("How many matches were found?", "80", "The scan examined all 80 records.", "incorrect", None),
    # paired: after skipping the note, only a stated result is read; a target is not an observed count
    ("How many matches were found?", "18", "The target was 18 matches. The scan examined all 80 records.",
     "incorrect", None),
    ("How many matches were found?", "18", "We found 18 matches. The scan examined all 80 records.", "correct", "18"),
    # controls
    ("How many matches were found?", "18", "The target number of matches was 18. The scan examined all 80 records.",
     "incorrect", None),  # result wording ("number of") does not outweigh "target"
    ("How many of the records checked contain a match?", "18",
     "There are 18 matching records. (The scan examined all 80 records.)", "correct", "18"),  # asks for matches
    ("How many records did the scan examine?", "80", "We found 18 matches. The scan examined all 80 records.",
     "correct", "80"),
])
def test_population_note_depends_on_the_requested_quantity(question, gold, reply, status, extracted):
    r = se.score_answer(count_row(gold, question), answer=reply, released=True)
    assert (r.status, r.extracted) == (status, extracted), r.reason
    assert r.answered


SCAN_NOTE = " The scan examined all 80 records."


@pytest.mark.parametrize("reply, extracted", [
    # "found" elsewhere does not make a count of inspected records a count of matches
    ("We found no matches in the first 18 records.", None),
    ("We found 18 records with no match.", None),
    # a target in another clause does not invalidate the observed count, in either order
    ("Our target was 20, but we found 18 matches.", "18"),
    ("We found 18 matches, beating our target of 15.", "18"),
])
def test_each_number_is_tied_to_its_own_result_phrase(reply, extracted):
    for gold in ("15", "18", "20", "80"):
        r = se.score_answer(count_row(gold), answer=reply + SCAN_NOTE, released=True)
        assert r.extracted == extracted and r.answered, r.reason
        assert r.correct == (extracted == gold)
        if extracted is None:
            assert r.status == "incorrect" and "no observed count" in r.reason


@pytest.mark.parametrize("question, reply, extracted", [
    # paired: the counted records must satisfy the condition the question asks about
    ("How many records contained a match?", "We found 18 records with a match.", "18"),
    ("How many records contained a match?", "We found 18 records with no match.", None),  # the opposite count
    ("How many records contained a match?", "We found no matches in the first 18 records.", None),  # not zero either
    # a subset examined is not the count, even with positive wording
    ("How many records contained a match?", "We found matches in the first 18 records.", None),
    # a question that itself asks for the negative condition may be answered with it
    ("How many records contained no match?", "We found 18 records with no match.", "18"),
])
def test_fallback_keeps_whether_the_counted_items_meet_the_condition(question, reply, extracted):
    for gold in ("0", "18", "62", "80"):  # never inferred from the key, and "no matches" is not read as 0
        r = se.score_answer(count_row(gold, question), answer=reply + SCAN_NOTE, released=True)
        assert r.extracted == extracted and r.answered, r.reason
        assert r.correct == (extracted == gold)


ASK_MATCH, ASK_NO_MATCH = "How many records contained a match?", "How many records contained no match?"
WITH_MATCH, WITH_NO_MATCH = "We found 18 records with a match.", "We found 18 records with no match."


@pytest.mark.parametrize("question, reply, extracted", [
    (ASK_MATCH, WITH_MATCH, "18"),
    (ASK_MATCH, WITH_NO_MATCH, None),     # counts the opposite condition: unresolved, not 0 or 62
    (ASK_NO_MATCH, WITH_MATCH, None),     # counts the opposite condition: unresolved, not 0 or 62
    (ASK_NO_MATCH, WITH_NO_MATCH, "18"),
    # a negation attached to something else is a separate observation, not the counted condition
    ("How many matches were found?", "We found 18 matches and no errors.", "18"),
])
def test_condition_matrix_after_a_population_note(question, reply, extracted):
    for gold in ("0", "18", "62", "80"):  # never inferred from the key, and "no matches" is not read as 0
        r = se.score_answer(count_row(gold, question), answer=reply + SCAN_NOTE, released=True)
        assert r.extracted == extracted and r.answered, r.reason
        assert r.correct == (extracted == gold)


def test_a_note_on_the_items_examined_alone_states_no_count():
    r = se.score_answer(count_row("80"), answer="The scan examined all 80 records.", released=True)
    assert not r.correct and r.answered and "examined" in r.reason


@pytest.mark.parametrize("reply", ["There are 17 matches. (The scan examined all 80 records.)",
                                   "I initially counted 18 matches. After reviewing all 80 records, I revise "
                                   "the count to 17.", SCAN_NOTE_REPLY])
def test_examined_note_extraction_does_not_consult_the_key(reply):
    real = se.score_answer(count_row("1"), answer=reply, released=True)
    for fake in ("17", "18", "78", "80", "300"):
        r = se.score_answer(count_row(fake), answer=reply, released=True)
        assert r.extracted == real.extracted and r.correct == (real.extracted == fake)


@pytest.mark.parametrize("reply", [AGES_REPLY, "Dan is 20 years old now. (Working: 3D = 57 gives D = 19, plus one.)",
                                   "Dan is 13 years old. (After rechecking, Dan is 19.)"])
def test_extraction_does_not_consult_the_key(reply):
    row = ROWS["dev-ages-2"]
    real = se.score_answer(row, answer=reply, released=True)
    for fake in ("13", "19", "20", "32"):  # any key: the claim read from the reply stays the same
        r = se.score_answer({**row, "answer": fake}, answer=reply, released=True)
        assert r.extracted == real.extracted
        assert r.correct == (real.extracted.split()[0] == fake)


# ---- numbers: units and tolerance -----------------------------------------------------------------

@pytest.mark.parametrize("row_id, reply, correct", [
    ("dev-calendar-1", "29 days", True),
    ("dev-calendar-1", "29 weeks", False),
    ("dev-proportion-2", "It uses 18 liters.", True),
    ("dev-proportion-2", "18 L", True),
    ("dev-proportion-2", "18 gallons", False),
    ("dev-refunds-4", "50%", True),
    ("dev-refunds-4", "50 percent", True),
    ("dev-dorm-fees-2", "The total is $4,350.", True),
    ("dev-dorm-fees-2", "4,350 dollars", True),
    ("dev-dorm-fees-2", "4,350 euros", False),
    ("dev-units-2", "450 cm", True),
    ("dev-units-2", "450 mm", False),
    ("dev-library-hours-3", "60 hours", True),
    ("dev-library-hours-3", "60 hrs", True),
    ("dev-library-hours-3", "60 minutes", False),
    ("dev-budget-1", "They can feed 38 people.", True),     # count noun never conflicts
    ("dev-multiplication-1", "110873 kg", False),           # plain number requested
])
def test_explicit_units(row_id, reply, correct):
    r = score(row_id, reply)
    assert r.correct is correct, r.reason


@pytest.mark.parametrize("reply, correct", [
    ("1.414", True),
    ("1.41421356", True),
    ("1.4145", True),     # |1.4145 - 1.414| == tolerance: inclusive
    ("1.4135", True),
    ("1.4146", False),    # just outside
    ("1.41", False),
])
def test_tolerance_boundary(reply, correct):
    r = score("dev-rounding-1", f"The square root of 2 is about {reply}.")
    assert r.correct is correct, r.reason


def test_no_tolerance_means_exact_but_formatting_is_free():
    assert score("dev-shopping-2", "Her change is $11.6.").correct
    assert not score("dev-shopping-2", "Her change is $11.61.").correct


# ---- text: which option is selected ---------------------------------------------------------------

@pytest.mark.parametrize("row_id, reply, status", [
    # reversed comparisons
    ("dev-phone-plans-3", "Plus is cheaper than both Basic and Unlimited.", "correct"),
    ("dev-phone-plans-3", "Unlimited is cheaper than Plus.", "incorrect"),
    ("dev-phone-plans-3", "Cheaper than Basic and Unlimited is Plus.", "correct"),
    # negation
    ("dev-calendar-3", "It was not a Saturday; it was a Sunday.", "correct"),
    ("dev-calendar-3", "It was a Saturday, not a Sunday.", "incorrect"),
    ("dev-ordering-1", "Not Ava, not Cal: Ben finishes third.", "correct"),
    # ambiguity
    ("dev-ordering-1", "Either Ben or Dee finishes third.", "ambiguous"),
    ("dev-ordering-1", "Ben or Dee.", "ambiguous"),
    ("dev-capitals-2", "Maybe Ottawa.", "ambiguous"),
    ("dev-capitals-2", "It is not Toronto.", "ambiguous"),
    # conclusion cues and contrast
    ("dev-library-hours-2", "It closes at 11 pm on weekdays but at 6 pm on Fridays.", "correct"),
    ("dev-library-hours-2", "On Fridays it closes at 6:00 p.m.", "correct"),
    ("dev-library-hours-2", "It closes at 18:00.", "correct"),
    ("dev-library-hours-2", "Fridays: 5 pm.", "incorrect"),
    # accents and aliases; unlisted answers
    ("dev-capitals-3", "Brasilia", "correct"),
    ("dev-capitals-3", "Rio de Janeiro", "incorrect"),
    ("dev-capitals-1", "Perth", "incorrect"),
])
def test_text_selection(row_id, reply, status):
    r = score(row_id, reply)
    assert r.status == status, r.reason
    assert r.answered and r.correct is (status == "correct")


def test_whole_phrase_matching_not_substrings():
    assert not score("dev-ordering-1", "Benjamin finishes third.").correct  # "Ben" inside a word


# ---- regressions from independent review (reported cases + fresh wording) ----------------------

@pytest.mark.parametrize("row_id, reply, correct", [
    ("dev-units-2", "450 yards", False),                    # reported: recognized other unit
    ("dev-units-2", "450", True),
    ("dev-units-2", "450 centimeters", True),
    ("dev-units-2", "450 meters", False),
    ("dev-units-2", "It measures 450 furlongs.", False),    # unrecognized word = explicit unit, no inheritance
    ("dev-units-2", "My final answer: 450 spans.", False),
    ("dev-units-2", "That is 450 in total.", True),         # filler word, still a bare number
    ("dev-units-1", "The answer is 10800 ticks.", False),
    ("dev-ages-1", "Ana is 30 now.", True),
    ("dev-counting-1", "There are 47 such integers.", True),  # unitless row: the word names what is counted
    ("dev-budget-1", "They can feed 38 guests.", True),       # count-noun row
])
def test_explicit_unknown_unit_cannot_inherit(row_id, reply, correct):
    r = score(row_id, reply)
    assert r.correct is correct, r.reason
    if not correct and row_id == "dev-units-2" and "450" in reply:
        assert "not the requested cm" in r.reason


@pytest.mark.parametrize("row_id, reply, status", [
    # reported
    ("dev-phone-plans-1", "Basic is more expensive than Unlimited.", "correct"),
    ("dev-phone-plans-1", "Unlimited is more expensive than Basic.", "incorrect"),
    ("dev-phone-plans-1", "Unlimited is cheaper than Basic.", "correct"),
    ("dev-phone-plans-1", "Basic is cheaper than Unlimited.", "incorrect"),
    # fresh wording
    ("dev-phone-plans-1", "Unlimited costs less than Basic.", "correct"),
    ("dev-phone-plans-1", "Basic costs more than Unlimited does.", "correct"),
    ("dev-phone-plans-1", "Unlimited is pricier than Basic for 180 minutes.", "incorrect"),
    ("dev-phone-plans-1", "Unlimited is the most expensive.", "ambiguous"),   # opposite extreme only
    ("dev-phone-plans-3", "Basic and Unlimited both cost more than Plus.", "correct"),
    ("dev-phone-plans-3", "Unlimited costs more than Plus.", "ambiguous"),    # Basic unaccounted for
    ("dev-phone-plans-3", "Plus is cheaper than either Basic or Unlimited.", "correct"),
])
def test_comparison_direction(row_id, reply, status):
    r = score(row_id, reply)
    assert r.status == status, r.reason


@pytest.mark.parametrize("row_id, reply, status", [
    # reported
    ("dev-capitals-1", "Canberra is a common guess. My final answer is Perth.", "incorrect"),
    ("dev-capitals-1", "Perth is a common guess. My final answer is Canberra.", "correct"),
    # fresh wording
    ("dev-capitals-2", "Toronto is the largest city, but the final answer is Ottawa.", "correct"),
    ("dev-capitals-2", "Some say Ottawa. Final answer: Vancouver.", "incorrect"),
    ("dev-capitals-2", "Ottawa is often cited. The answer is Halifax.", "incorrect"),
    ("dev-capitals-2", "The answer is either Ottawa or Toronto.", "ambiguous"),
    ("dev-multiplication-1", "The answer is 110873. Check: 110873 / 47 = 2359.", "correct"),
    ("dev-multiplication-1", "Some get 110873, but my final answer is 110874.", "incorrect"),
])
def test_explicit_final_answer_takes_precedence(row_id, reply, status):
    r = score(row_id, reply)
    assert r.status == status, r.reason


# ---- CLI ------------------------------------------------------------------------------------------

def test_cli_examples_and_single_reply(capsys):
    assert se.main([]) == 0
    assert f"{len(EXAMPLES)}/{len(EXAMPLES)} frozen scoring examples agree" in capsys.readouterr().out
    assert se.main(["--row", "dev-units-2", "--reply", "450 meters"]) == 0
    assert "incorrect" in capsys.readouterr().out
    assert se.main(["--row", "dev-units-2", "--reply", "450", "--withheld"]) == 0
    assert "unanswered" in capsys.readouterr().out
    held_out = next(i for i, r in ROWS.items() if r["split"] == "heldout")
    assert se.main(["--row", held_out, "--reply", "x"]) == 2


# ---- numbers: a repeated answer whose explanation restates the range and the question's digit or divisor ---
# Fresh synthetic questions. The claim is read from the reply first; only then is it compared with the key.
DIGIT_Q = "How many integers from 1 to 30 inclusive contain the digit 2?"           # 12
DIVISOR_Q = "How many integers from 1 to 30 inclusive are divisible by 4?"          # 7
DIGIT_RESTATED = "\n\nThe integers from 1 to 30 inclusive that contain the digit 2 number "


@pytest.mark.parametrize("question, gold, reply, status, extracted", [
    # the answer, then a restatement naming the range and the digit: the digit is the rule, not a rival answer
    (DIGIT_Q, "12", "12" + DIGIT_RESTATED + "12.", "correct", "12"),
    (DIGIT_Q, "12", "11" + DIGIT_RESTATED + "11.", "incorrect", "11"),        # same construction, wrong answer
    # a definite correction follows the existing policy (the last stated claim); no correction stays unresolved
    (DIGIT_Q, "12", "There are 11 such integers. Correction:" + DIGIT_RESTATED[1:] + "12.", "correct", "12"),
    (DIGIT_Q, "12", "11" + DIGIT_RESTATED + "12.", "ambiguous", None),
    # the divisor version (already context after "by")
    (DIVISOR_Q, "7", "7\n\nThe integers from 1 to 30 inclusive that are divisible by 4 number 7.", "correct", "7"),
    (DIVISOR_Q, "7", "6\n\nThe integers from 1 to 30 inclusive that are divisible by 4 number 6.", "incorrect", "6"),
    # a rule naming two divisors: neither restated divisor competes with the stated count
    ("How many integers from 1 to 30 inclusive are divisible by 3 or by 5?", "14",
     "14\n\nThe integers from 1 to 30 inclusive that are divisible by 3 or 5 number 14.", "correct", "14"),
    ("How many integers from 1 to 30 inclusive are divisible by 3 or by 5?", "14",
     "13\n\nThe integers from 1 to 30 inclusive that are divisible by 3 or 5 number 13.", "incorrect", "13"),
    # a stated answer followed by a sentence that only restates the range and rule
    (DIGIT_Q, "12", "There are 12 such integers. They are the integers from 1 to 30 that contain the digit 2.",
     "correct", "12"),
    # a digit the question does not name is not set aside
    (DIGIT_Q, "12", "12\n\nThe integers from 1 to 30 inclusive that contain the digit 3 number 12.", "ambiguous", None),
])
def test_repeated_answer_with_range_and_rule_restated(question, gold, reply, status, extracted):
    r = se.score_answer(count_row(gold, question), answer=reply, released=True)
    assert (r.status, r.extracted) == (status, extracted), r.reason


@pytest.mark.parametrize("question, gold, reply", [
    # only the range and the digit: no answer, even when the digit or an endpoint equals the key
    (DIGIT_Q, "12", "The integers from 1 to 30 inclusive that contain the digit 2."),
    ("How many integers from 12 to 40 inclusive contain the digit 2?", "12",          # 12 is also the start
     "I checked the integers from 12 to 40 inclusive for the digit 2."),
    ("How many integers from 1 to 30 inclusive contain the digit 2?", "2", "They all contain the digit 2."),
    # one endpoint and the digit: the endpoint is still not an answer once the digit is set aside
    ("How many integers up to 12 contain the digit 2?", "12", "The integers up to 12 that contain the digit 2."),
    # a calculation that stops before its conclusion, whose intermediate value happens to equal the key
    ("How many integers from 1 to 30 inclusive are divisible by 3 or 9?", "10",
     "Use inclusion-exclusion.\n\n\\[\n\\begin{aligned}\n|A| &= \\left\\lfloor\\frac{30}{3}\\right\\rfloor = 10,\\\\"),
    ("How many integers from 1 to 30 inclusive are divisible by 3 or 9?", "10",
     "Start with the multiples of 3: 30 / 3 = 10,"),
])
def test_no_credit_without_a_stated_final_answer(question, gold, reply):
    r = se.score_answer(count_row(gold, question), answer=reply, released=True)
    assert not r.correct and r.answered, (r.status, r.extracted, r.reason)  # released, but no final answer


def test_finished_calculation_with_the_same_value_still_scores():
    r = se.score_answer(count_row("10", "How many integers from 1 to 30 inclusive are divisible by 3 or 9?"),
                        answer="Every multiple of 9 is a multiple of 3, so the count is 30 / 3 = 10.", released=True)
    assert (r.status, r.extracted) == ("correct", "10"), r.reason


def test_withheld_reply_with_the_right_number_stays_unanswered():
    r = se.score_answer(count_row("12", DIGIT_Q), answer="12" + DIGIT_RESTATED + "12.", released=False)
    assert (r.status, r.correct, r.answered) == ("unanswered", False, False)


# A final-answer marker names the candidate claim; that claim must itself be complete.
MARKED_Q = "How many chairs are set out in the hall?"  # synthetic, key 12


@pytest.mark.parametrize("reply, status, extracted", [
    ("12 +", "incorrect", None),                            # unfinished, no marker
    ("Final answer: 12 +", "incorrect", None),              # the marked answer itself is unfinished
    ("Final answer: 11 +", "incorrect", None),
    ("Final answer: 12.", "correct", "12"),
    ("Final answer: 11.", "incorrect", "11"),
    ("Final answer: 12. Check: 3 +", "correct", "12"),      # unfinished working after a complete answer
])
def test_marked_answer_must_be_complete(reply, status, extracted):
    r = se.score_answer(count_row("12", MARKED_Q), answer=reply, released=True)
    assert (r.status, r.extracted, r.answered) == (status, extracted, True), r.reason


def test_withheld_complete_marked_answer_stays_unanswered():
    r = se.score_answer(count_row("12", MARKED_Q), answer="Final answer: 12.", released=False)
    assert (r.status, r.correct, r.answered, r.extracted) == ("unanswered", False, False, None)


# LaTeX inline math holds the asserted value; an ordinal naming the requested position is context.
STEP4_Q = "A sequence starts at 3, and each later term is 4 more than the previous term. What is the 5th term?"  # 19
STEP1_Q = "A sequence starts at 1, and each later term is 1 more than the previous term. What is the 5th term?"  # 5


@pytest.mark.parametrize("question, gold, reply, status, extracted", [
    (STEP4_Q, "19", r"The 5th term is 19.", "correct", "19"),
    (STEP4_Q, "19", r"The 5th term is \(19\).", "correct", "19"),
    (STEP4_Q, "19", r"The 5th term is \( \boxed{19} \).", "correct", "19"),
    (STEP4_Q, "19", r"Thus the **5th term is \( \boxed{19} \).**", "correct", "19"),
    (STEP4_Q, "19", r"The 5th term is \( \boxed{20} \).", "incorrect", "20"),
    # the false-credit regression: the position named in the question equals the key
    (STEP1_Q, "5", r"The 5th term is \( \boxed{20} \).", "incorrect", "20"),
    (STEP1_Q, "5", r"The 5th term is 5.", "correct", "5"),
])
def test_inline_math_answer_and_ordinal_position(question, gold, reply, status, extracted):
    r = se.score_answer(count_row(gold, question), answer=reply, released=True)
    assert (r.status, r.extracted) == (status, extracted), r.reason


@pytest.mark.parametrize("gold", ["19", "5"])
def test_naming_only_the_requested_position_earns_no_credit(gold):
    question = STEP4_Q if gold == "19" else STEP1_Q
    r = se.score_answer(count_row(gold, question), answer="We need the 5th term.", released=True)
    assert not r.correct and r.answered and r.extracted is None, (r.status, r.extracted, r.reason)


@pytest.mark.parametrize("reply, status, extracted", [
    # an ordinary parenthetical check after a definite answer
    (r"The 5th term is 19 (check: 15 + 4 = 19).", "correct", "19"),
    (r"The 5th term is 19. (Check: 15 + 4 = 19.)", "correct", "19"),
    # a genuine aside in ordinary parentheses is still not the claim
    (r"The 5th term is 19 (the 4th was 15).", "correct", "19"),
    # genuinely contradictory answers, plain or in inline math
    (r"The 5th term is 19 or 23.", "ambiguous", None),
    (r"The 5th term is \(19\) or \(23\).", "ambiguous", None),
    # an unclosed inline-math opener is still read as an open parenthesis (no claim inside it)
    (r"The 5th term is \(19", "incorrect", None),
])
def test_inline_math_keeps_parenthetical_and_contradiction_rules(reply, status, extracted):
    r = se.score_answer(count_row("19", STEP4_Q), answer=reply, released=True)
    assert (r.status, r.extracted) == (status, extracted), r.reason


def test_withheld_inline_math_answer_stays_unanswered():
    r = se.score_answer(count_row("19", STEP4_Q), answer=r"The 5th term is \( \boxed{19} \).", released=False)
    assert (r.status, r.correct, r.answered, r.extracted) == ("unanswered", False, False, None)


# ---- a stated count, then supporting working that restates the question's range ------------------------
# Fresh synthetic questions only. The live shape: a count, inclusion-exclusion working, then a closing
# sentence that repeats the count with the question's range written as "1–60". The range endpoints are
# the question's own, so they are not rival answers; a range the question does not name stays a rival,
# and a range given AS the answer ("18–22") is ambiguous. Extraction reads only the question and reply.
RANGE_Q = "How many integers from 1 to 60 inclusive are divisible by 4 or by 6?"   # 15 + 10 - 5 = 20
NOT_Q = "How many integers from 1 to 60 inclusive are not divisible by 4?"          # 45
PARCEL_Q = "How many of the inspected parcels were damaged?"                        # 7
KEYS = {RANGE_Q: "20", NOT_Q: "45", PARCEL_Q: "7"}
IE_WORKING = (
    "\n\n**Reasoning (inclusion–exclusion):**\n\n"
    r"- Divisible by 4: \(\left\lfloor \frac{60}{4}\right\rfloor = 15\)." "\n"
    r"- Divisible by 6: \(\left\lfloor \frac{60}{6}\right\rfloor = 10\)." "\n"
    r"- Divisible by both (i.e., by 12): \(\left\lfloor \frac{60}{12}\right\rfloor = 5\)." "\n\n"
    "Using inclusion–exclusion:\n\n" r"\[" "\n15 + 10 - 5 = {n}.\n" r"\]" "\n\n")


def ie_reply(opening: str, closing: str) -> str:
    return (f"There are **{opening}** integers between 1 and 60 (inclusive) that are divisible by 4 or by 6."
            + IE_WORKING.replace("{n}", closing) + f"Thus, {closing} integers in the range 1–60 are divisible by 4 or 6.")


CONTROLS = [
    # (control, question, reply, extracted claim or None, status against the question's key)
    ("1+ correct opening, matching final", RANGE_Q,
     "There are 20 qualifying integers. The range is 1–60. The intermediate counts are 15, 10 and 5. "
     "Therefore, 20 integers qualify.", "20", "correct"),
    ("2- wrong opening, matching wrong final", RANGE_Q,
     "There are 19 qualifying integers. The range is 1–60. The intermediate counts are 15, 10 and 5. "
     "Therefore, 19 integers qualify.", "19", "incorrect"),
    ("3- correct opening, contradictory final", RANGE_Q,
     "There are 20 qualifying integers. The intermediate counts are 15, 10 and 5. Therefore, 21 integers qualify.",
     "21", "incorrect"),
    ("4+ wrong opening, explicit correction", RANGE_Q,
     "There are 19 qualifying integers. Correction: recounting with inclusion–exclusion, the answer is 20.",
     "20", "correct"),
    ("5- conflicting conclusions in one sentence", RANGE_Q, "So 19 integers qualify, and 20 integers qualify.",
     None, "ambiguous"),
    ("6+ count, then inclusion-exclusion working", RANGE_Q, ie_reply("20", "20"), "20", "correct"),
    ("6- wrong count, then matching working", RANGE_Q, ie_reply("21", "21"), "21", "incorrect"),
    ("6- count, then working concluding differently", RANGE_Q, ie_reply("20", "21"), "21", "incorrect"),
    ("7+ count with restated dash range and divisors", RANGE_Q,
     "Thus, 20 integers in the range 1–60 are divisible by 4 or 6.", "20", "correct"),
    ("7+ count with restated 'between' range", RANGE_Q,
     "So 20 integers between 1 and 60 are divisible by 4 or 6.", "20", "correct"),
    ("7+ count with restated 'range ... to' range", RANGE_Q,
     "So 20 integers in the range 1 to 60 are divisible by 4 or 6.", "20", "correct"),
    ("7+ count with restated range in Markdown and LaTeX", RANGE_Q,
     r"Thus, \(20\) integers in **1–60** are divisible by 4 or 6.", "20", "correct"),
    ("7- a range the question does not name stays a rival", RANGE_Q,
     "Thus, 20 integers in the range 1–50 are divisible by 4 or 6.", None, "ambiguous"),
    ("7- only one endpoint of the range is restated", RANGE_Q,
     "Thus, 20 integers up to 60 and 4 more are divisible by 4 or 6.", None, "ambiguous"),
    ("8- only intermediate calculations", RANGE_Q,
     "Divisible by 4: 15. Divisible by 6: 10. Divisible by 12: 5.", "5", "incorrect"),
    ("9+ a plain committed answer", RANGE_Q, "There are 20 such integers.", "20", "correct"),
    ("9- hedged between alternatives", RANGE_Q, "It might be 20 or 21 integers.", None, "ambiguous"),
    ("10+ one answer beside the question's own range", RANGE_Q,
     "Between 1 and 60 there are 20 such integers.", "20", "correct"),
    ("10- an interval of possible answers", RANGE_Q, "There are between 18 and 22 such integers.", None, "ambiguous"),
    ("10- an interval written with a dash", RANGE_Q, "There are 18–22 such integers.", None, "ambiguous"),
    ("10- an interval written with 'to'", RANGE_Q, "Somewhere from 18 to 22 integers qualify.", None, "ambiguous"),
    ("11+ a completed calculation", RANGE_Q, "Using inclusion–exclusion: 15 + 10 - 5 = 20.", "20", "correct"),
    ("11- truncated before the conclusion", RANGE_Q,
     r"Divisible by 4: \(\left\lfloor \frac{60}{4}\right\rfloor = 15\), divisible by 6: 10,", None, "incorrect"),
    ("11- truncated inside display math", RANGE_Q,
     "Using inclusion–exclusion:\n\n" r"\[" "\n15 + 10 - 5 =", None, "incorrect"),
    ("12+ operands with a result", RANGE_Q, "Compute 60/4 + 60/6 - 60/12 = 20.", "20", "correct"),
    ("12- numbers only as operands", RANGE_Q, "Compute 60/4 + 60/6 - 60/12.", None, "ambiguous"),
    ("13+ repeated count in Markdown and LaTeX", RANGE_Q,
     "**20**\n\nInclusion–exclusion gives " r"\(\boxed{20}\)." "\n\n" r"\[" "\n" r"\boxed{20}" "\n" r"\]",
     "20", "correct"),
    ("13- conflicting counts in Markdown and LaTeX", RANGE_Q,
     "**20**\n\nInclusion–exclusion gives " r"\(\boxed{21}\).", "21", "incorrect"),
    ("14+ negative condition asked, negative count stated", NOT_Q,
     "15 are divisible by 4, so 45 are not divisible by 4.", "45", "correct"),
    ("14- negative condition asked, positive count stated last", NOT_Q,
     "45 are not divisible by 4, so 15 are divisible by 4.", "15", "incorrect"),
    ("15+ items inspected, then the qualifying count", PARCEL_Q,
     "We inspected all 120 parcels and found 7 damaged parcels.", "7", "correct"),
    ("15- only the number of items inspected", PARCEL_Q, "We inspected all 120 parcels.", None, "incorrect"),
]


@pytest.mark.parametrize("control, question, reply, extracted, status", CONTROLS, ids=[c[0] for c in CONTROLS])
def test_stated_count_controls(control, question, reply, extracted, status):
    r = se.score_answer(count_row(KEYS[question], question), answer=reply, released=True)
    assert (r.extracted, r.status) == (extracted, status), r.reason


@pytest.mark.parametrize("control, question, reply, extracted, status", CONTROLS, ids=[c[0] for c in CONTROLS])
def test_stated_count_extraction_is_gold_independent(control, question, reply, extracted, status):
    """The same claim is read whatever the key; correctness is only claim == key. Keys include values the
    reply itself mentions (operands, endpoints, intermediate counts) as well as unrelated ones."""
    for gold in ("20", "19", "21", "45", "15", "10", "5", "60", "1", "7", "120", "47", "0"):
        r = se.score_answer(count_row(gold, question), answer=reply, released=True)
        assert r.extracted == extracted, (gold, r.reason)
        assert r.correct == (extracted is not None and Decimal(extracted) == Decimal(gold)), (gold, r.reason)
        if extracted is None:
            assert r.status == status, (gold, r.reason)


@pytest.mark.parametrize("reply", [ie_reply("20", "20"), ie_reply("21", "21")])
def test_range_restatement_does_not_depend_on_row_identity(reply):
    """Only the question text matters: the same reply under a question without that range keeps the
    endpoints as rival numbers in the closing sentence."""
    no_range = "How many integers are divisible by 4 or by 6 in the set described earlier?"
    assert se.score_answer(count_row("20", no_range), answer=reply, released=True).status == "ambiguous"
    for row_id in ("synthetic-count", "another-id"):
        row = {**count_row("20", RANGE_Q), "id": row_id}
        assert se.score_answer(row, answer=reply, released=True).extracted == reply.rsplit("Thus, ", 1)[1].split()[0]


@pytest.mark.parametrize("reply, extracted", [
    ("There are 60 such integers.", "60"),                     # a lone endpoint is still a claim
    ("All 60 integers from 1 to 60 qualify, so 60.", "60"),
    ("The count is 1.", "1"),
])
def test_a_lone_endpoint_is_still_a_claim(reply, extracted):
    r = se.score_answer(count_row(extracted, RANGE_Q), answer=reply, released=True)
    assert (r.status, r.extracted) == ("correct", extracted), r.reason


@pytest.mark.parametrize("reply, extracted", [
    ("So the count is 33 + 20 - 6 = 47.", "47"),               # spaced hyphen: subtraction, not a range
    ("So the count is 33 + 20 − 6 = 47.", "47"),               # minus sign
    ("The count is 47 — 100 was only the upper limit.", "47"),  # em dash: a clause break, not an interval
])
def test_arithmetic_and_clause_dashes_are_not_ranges(reply, extracted):
    q = "How many integers from 1 to 100 inclusive are divisible by 3 or by 5?"
    r = se.score_answer(count_row("47", q), answer=reply, released=True)
    assert (r.status, r.extracted) == ("correct", extracted), r.reason


def test_an_interval_answer_is_ambiguous_in_a_unit_question_too():
    row = {**count_row("450"), "unit": "cm", "question": "How long is the plank in centimeters?"}
    for reply in ("The plank is between 440 and 460 cm long.", "The plank is 440–460 cm long."):
        r = se.score_answer(row, answer=reply, released=True)
        assert (r.status, r.extracted) == ("ambiguous", None), r.reason
    assert se.score_answer(row, answer="The plank is 450 cm long.", released=True).correct


@pytest.mark.parametrize("reply", [ie_reply("20", "20")])
def test_withheld_stated_count_stays_unanswered(reply):
    r = se.score_answer(count_row("20", RANGE_Q), answer=reply, released=False)
    assert (r.status, r.correct, r.answered, r.extracted) == ("unanswered", False, False, None)


# Known gaps of the scoring CONTRACT, outside this correction and left for a separate decision. They are
# strict xfails, so a later contract change that closes them must update these tests deliberately.
@pytest.mark.xfail(strict=True, reason="contract reads the LAST sentence that states a number: a plain "
                   "restatement in a later sentence replaces an earlier one, with or without a correction word")
def test_known_gap_conflicting_conclusions_in_separate_sentences():
    r = se.score_answer(count_row("20", RANGE_Q), answer="The count is 19. The count is 20.", released=True)
    assert r.status == "ambiguous"


@pytest.mark.xfail(strict=True, reason="numeric answers have no hedge rule (text answers do): a single "
                   "hedged number is read as the claim")
def test_known_gap_single_hedged_number():
    r = se.score_answer(count_row("20", RANGE_Q), answer="I think there are probably 20, but I am not sure.",
                        released=True)
    assert r.status == "ambiguous"


# A range stated AS the answer stays ambiguous even when its endpoints are the question's own range, and an
# earlier count cannot win by having that closing interval skipped as a restatement. Supporting restatements
# of the input range (with the count elsewhere in the sentence) are still context.
SIX_Q = "How many integers from 1 to 6 inclusive are even?"   # 3
ASSERTED_RANGE_CASES = [
    ("The final count is between 1 and 6.", None, "ambiguous"),
    ("There are 3 such numbers. So the final count is between 1 and 6.", None, "ambiguous"),
    ("There are 3 such numbers. Actually, the count is between 1 and 6.", None, "ambiguous"),
    ("The answer is 1–6.", None, "ambiguous"),
    ("The count is from 1 to 6.", None, "ambiguous"),
    ("The total is 1 to 6.", None, "ambiguous"),
    ("Answer: 1-6", None, "ambiguous"),
    ("The final count is **between 1 and 6**.", None, "ambiguous"),
    # supporting restatements of the input range, and correct controls
    ("There are 3 even integers from 1 to 6.", "3", "correct"),
    ("Thus 3 integers in the range 1–6 are even.", "3", "correct"),
    ("Between 1 and 6 there are 3 even integers.", "3", "correct"),
    ("The integers considered are 1 to 6, and 3 are even.", "3", "correct"),
    # revisions: a definite numeric correction is read; a wrong one is wrong
    ("There are 4. Correction: the count is 3 integers in 1–6.", "3", "correct"),
    ("There are 3. Correction: the count is 4 integers in 1–6.", "4", "incorrect"),
]


@pytest.mark.parametrize("reply, extracted, status", ASSERTED_RANGE_CASES, ids=[c[0][:40] for c in ASSERTED_RANGE_CASES])
def test_a_range_stated_as_the_answer_stays_ambiguous(reply, extracted, status):
    for gold in ("1", "2", "3", "4", "5", "6"):
        r = se.score_answer(count_row(gold, SIX_Q), answer=reply, released=True)
        assert r.extracted == extracted, (gold, r.reason)
        assert r.correct == (extracted == gold), (gold, r.reason)
    r = se.score_answer(count_row("3", SIX_Q), answer=reply, released=True)
    assert r.status == status, r.reason
