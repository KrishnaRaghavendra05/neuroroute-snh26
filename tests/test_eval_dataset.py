"""Evaluation dataset validator: the real dataset passes, and seeded defects in
temporary copies are caught. Offline, standard library only."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("validate_eval", ROOT / "scripts" / "validate_eval.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)

ROWS = ve.load_jsonl(ve.DATA)
CORPUS = ve.load_corpus(ve.CORPUS)
SEEDS = ve.load_jsonl(ve.SEEDS)


def row(row_id):
    return copy.deepcopy(next(r for r in ROWS if r["id"] == row_id))


def errors(rows, expected=None):
    return ve.validate(rows, CORPUS, SEEDS, expected)["errors"]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ---- the real dataset ---------------------------------------------------------------------------

def test_real_dataset_is_valid_with_frozen_composition():
    result = ve.validate(ROWS, CORPUS, SEEDS, ve.EXPECTED)
    assert result["errors"] == []
    assert len(ROWS) == 100
    assert sum(result["checks"].values()) == 100 and len(result["manual"]) == result["checks"]["manual"]


def test_cli_exit_codes(tmp_path, capsys):
    assert ve.main([]) == 0
    bad = [row("dev-multiplication-1"), row("dev-multiplication-1")]
    write_jsonl(tmp_path / "bad.jsonl", bad)
    assert ve.main(["--data", str(tmp_path / "bad.jsonl"), "--no-composition"]) == 1
    assert "duplicate id 'dev-multiplication-1'" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    ("null", "line 101: expected a JSON object, got null"),
    ("[1, 2]", "line 101: expected a JSON object, got [1, 2]"),
    ("42", "line 101: expected a JSON object, got 42"),
    ('{"id": "dev-broken", "question": ', "line 101: invalid JSON"),
], ids=["null", "array", "number", "malformed"])
def test_cli_rejects_non_object_lines_with_line_number(tmp_path, capsys, extra, message):
    data = tmp_path / "copy.jsonl"
    data.write_text(ve.DATA.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    assert ve.main(["--data", str(data)]) == 1
    out = capsys.readouterr().out
    assert message in out and "INVALID" in out and "\nVALID" not in out
    assert "expected 100 rows, found 101" in out  # the bad line still counts as a record


def test_cli_reports_bad_line_in_the_middle_and_blank_lines_are_ignored(tmp_path, capsys):
    lines = ve.DATA.read_text(encoding="utf-8").splitlines()
    data = tmp_path / "copy.jsonl"
    data.write_text("\n".join(lines[:9] + ["", "null"] + lines[9:]) + "\n", encoding="utf-8")
    assert ve.main(["--data", str(data), "--no-composition"]) == 1
    assert "line 11: expected a JSON object, got null" in capsys.readouterr().out


def test_scoring_examples_are_valid_and_dev_only(tmp_path):
    rows = ve.load_jsonl(ve.DATA)
    assert ve.check_examples(ve.load_records(ve.EXAMPLES), rows) == []
    bad = tmp_path / "ex.jsonl"
    bad.write_text('{"row": "ho-elements-1", "reply": "iron", "expected": "correct", "why": "x"}\nnull\n',
                   encoding="utf-8")
    errs = ve.check_examples(ve.load_records(bad), rows)
    assert any("line 1: examples may only use development rows" in e for e in errs)
    assert any("line 2: expected an object" in e for e in errs)


def test_unit_outside_vocabulary_detected():
    r = row("dev-units-2")
    r["unit"] = "furlongs"
    assert any("scoring unit vocabulary" in e for e in errors([r]))


def test_revised_library_answer_follows_from_question_and_passage():
    """Independent of the row's recipe: hour-by-hour over the stated schedule."""
    r = row("dev-library-hours-6")
    passage = CORPUS["library.md#library-hours"]
    assert "unavailable all day on Fridays" in r["question"] and "between 5 pm and 10 pm" in r["question"]
    for stated in ("open 8 am to 11 pm Monday through Thursday", "Saturday hours are 10 am to 5 pm",
                   "closed on Sunday", "On Friday the library closes early at 6 pm"):
        assert stated in passage
    open_hours = {**{d: range(8, 23) for d in ("Mon", "Tue", "Wed", "Thu")}, "Sat": range(10, 17), "Sun": range(0)}
    visit = range(17, 22)          # 5 pm-10 pm, hour slots
    # Friday is excluded by the question, so its unstated opening time never matters.
    total = sum(1 for day, hours in open_hours.items() for h in visit if h in hours)
    assert total == 20 == int(r["answer"])
    assert (r["split"], r["family"], r["difficulty"]) == ("dev", "library-hours", "hard")


def test_seeds_untouched_and_not_in_scored_set():
    assert [s["id"] for s in SEEDS] == ["e1", "e2", "m1", "m2", "h1", "h2"]
    seed_qs = {ve.normalize(s["question"]) for s in SEEDS}
    assert not seed_qs & {ve.normalize(r["question"]) for r in ROWS}


# ---- structural defects (temporary data) ----------------------------------------------------------

def test_duplicate_id_detected():
    a, b = row("dev-multiplication-1"), row("dev-multiplication-2")
    b["id"] = a["id"]
    assert any("duplicate id 'dev-multiplication-1'" in e for e in errors([a, b]))


def test_missing_source_detected():
    r = row("dev-dorm-fees-1")
    r["sources"] = []
    assert any("need at least one source" in e for e in errors([r]))
    r = row("dev-dorm-fees-1")
    r["sources"] = ["housing.md#parking"]  # does not resolve to a corpus section
    assert any("does not resolve" in e for e in errors([r]))


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r.update(answer="$1,890"), "plain decimal string"),
    (lambda r: r.update(answer=1890), "plain decimal string"),
    (lambda r: r.update(answer_type="text"), "confusers"),
], ids=["formatted-number", "json-number", "text-without-confusers"])
def test_invalid_answer_shape_detected(mutate, message):
    r = row("dev-dorm-fees-1")
    mutate(r)
    assert any(message in e for e in errors([r]))


def test_text_alias_colliding_with_confuser_detected():
    r = row("dev-library-hours-2")
    r["confusers"].append("6:00 P.M.")  # normalizes to an alias
    assert any("confuser equals the answer or an alias" in e for e in errors([r]))


def test_family_crossing_split_detected():
    a, b = row("dev-proportion-1"), row("dev-proportion-2")
    b["split"], b["id"] = "heldout", "ho-proportion-2"
    errs = errors([a, b])
    assert any("family 'proportion' appears in both splits" in e for e in errs)


def test_number_swapped_template_crossing_split_detected_even_with_new_family():
    a = row("dev-multiplication-1")
    b = row("dev-multiplication-2")
    b.update(split="heldout", id="ho-renamed-1", family="renamed")  # relabelled, same template
    assert any("template" in e and "both splits" in e for e in errors([a, b]))


def test_source_section_crossing_split_detected():
    a = row("dev-dorm-fees-1")
    b = row("dev-dorm-fees-2")
    b.update(split="heldout", id="ho-dorm-2", family="dorm-other")
    assert any("source section 'housing.md#dorm-fees' appears in both splits" in e for e in errors([a, b]))


def test_heldout_reusing_seed_template_detected():
    r = row("dev-multiplication-1")  # "What is # * #?" is seed m1's template
    r.update(split="heldout", id="ho-mult-1", family="mult")
    assert any("template of development seed m1" in e for e in errors([r]))


def test_duplicate_question_detected():
    a, b = row("dev-multiplication-1"), row("dev-multiplication-2")
    b["question"] = "what is 2359 * 47 ?"  # same after normalization
    assert any("duplicate question" in e for e in errors([a, b]))


def test_composition_checked():
    errs = errors(ROWS[:-1], ve.EXPECTED)
    assert any("expected 100 rows" in e for e in errs)


# ---- answer keys ----------------------------------------------------------------------------------

@pytest.mark.parametrize("row_id, wrong", [
    ("dev-multiplication-1", "110874"),        # expr
    ("dev-decay-1", "150"),                    # expr: the seed-h1-style slip
    ("dev-budget-1", "36"),                    # search (max)
    ("dev-dorm-fees-2", "4530"),               # source + expr
    ("dev-refunds-6", "4200"),                 # source + expr (forgot the fee)
])
def test_wrong_numeric_key_caught(row_id, wrong):
    r = row(row_id)
    assert ve.check_key(r, CORPUS)[1] is None
    r["answer"] = wrong
    err = ve.check_key(r, CORPUS)[1]
    assert err and "!= recomputed" in err


def test_wrong_text_key_caught():
    r = row("dev-ordering-1")
    r["answer"], r["confusers"] = "Ava", ["Ben", "Cal", "Dee", "Eli"]
    assert "!= recomputed" in ve.check_key(r, CORPUS)[1]


def test_lookup_key_must_appear_in_cited_quote():
    r = row("dev-dorm-fees-1")
    r["answer"] = "1450"  # a real corpus number, but not the one quoted for this question
    assert "does not appear in the quote" in ve.check_key(r, CORPUS)[1]


def test_quote_must_come_from_cited_section():
    r = row("dev-dorm-fees-1")
    r["check"]["quote"] = "Single rooms cost $1,990 per semester."
    assert "quote not found" in ve.check_key(r, CORPUS)[1]


def test_fact_must_appear_in_quote():
    r = row("dev-dorm-fees-2")
    r["check"]["facts"]["double"] = 1500
    assert "does not appear in the quote" in ve.check_key(r, CORPUS)[1]


def test_ambiguous_puzzle_rejected():
    r = row("dev-ordering-2")
    r["check"]["where"] = r["check"]["where"][:2]  # drop constraints -> several answers
    assert "different answers" in ve.check_key(r, CORPUS)[1]


def test_tolerance_only_where_declared():
    r = row("dev-rounding-1")
    assert ve.check_key(r, CORPUS)[1] is None
    del r["tolerance"]  # 1.414 is not exactly sqrt(2)
    assert "!= recomputed" in ve.check_key(r, CORPUS)[1]


def test_check_expressions_cannot_escape_the_sandbox():
    r = row("dev-multiplication-1")
    r["check"]["expr"] = "__import__('os').getcwd()"
    assert "check failed" in ve.check_key(r, CORPUS)[1]


def test_validator_is_independent_of_neuroroute():
    src = (ROOT / "scripts" / "validate_eval.py").read_text(encoding="utf-8")
    assert "import neuroroute" not in src and "from neuroroute" not in src
