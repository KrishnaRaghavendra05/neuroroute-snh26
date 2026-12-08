"""Offline calculator tests: direct handler + real estimate/route/retrieve/execute."""
import json
import re

import pytest

from neuroroute.config import DATA_DIR, Settings
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route
from neuroroute.schemas import Passage
from neuroroute.tools.calculator import calculate
from neuroroute.tools.retrieval import LocalRetriever

SEEDS = {json.loads(l)["id"]: json.loads(l) for l in (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()}
DOUBLE_Q = "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"
SINGLE_Q = "According to the campus handbook, what is the total single-room dorm fee for three semesters?"
AMBIGUOUS_Q = "According to the campus handbook, what is the total dorm fee for three semesters?"


def calc(q, passages=()):
    return calculate(q, list(passages))


# ---- direct arithmetic --------------------------------------------------------------

@pytest.mark.parametrize(
    "query, result",
    [
        (SEEDS["m1"]["question"], SEEDS["m1"]["answer"]),   # arithmetic seed: 1847 * 392
        ("What is 17-8?", "9"),                             # compact subtraction
        ("What is 17 - 8?", "9"),
        ("What is 2 + 3 * 4?", "14"),                       # precedence
        ("What is (2 + 3) * 4?", "20"),                     # parentheses
        ("What is -5 + 3?", "-2"),                          # unary minus
        ("What is 10 - -3?", "13"),
        ("What is 0.10 + 0.20?", "0.30"),                   # decimal money, no float error
        ("What is 18 × 7?", "126"),
        ("What is 144 ÷ 12?", "12"),
        ("What is 144/12?", "12"),
        ("What is 1,450 * 3?", "4350"),
    ],
)
def test_direct_arithmetic_ok(query, result):
    r = calc(query)
    assert r.status == "ok"
    assert r.output.split(" = ")[-1] == result


def test_seed_output_is_readable():
    assert calc("What is 1847 * 392?").output == "1847 × 392 = 724024"


def test_repeating_decimal_uses_documented_precision():
    r = calc("Calculate 24/7.")
    assert r.status == "ok" and r.output == "24 ÷ 7 ≈ 3.4285714286"


@pytest.mark.parametrize(
    "query",
    [
        "Is the help desk open 24/7?",
        "Find a room that costs under $50.",
        "Which labs are open 9-5 on Saturday?",
        "Is the midterm on 11/03/2025?",
        "Who won the 2019 final?",
        "What is the capital of Japan?",
    ],
)
def test_not_applicable(query):
    assert calc(query).status == "not_applicable"


@pytest.mark.parametrize(
    "query, detail",
    [
        ("Calculate 12 / 0.", "division by zero"),
        ("Calculate 5 + * 3.", "unexpected"),
        ("Calculate (2 + 3.", "cannot evaluate"),
        ("What is 2 + 2 and 3 * 3?", "more than one expression"),
    ],
)
def test_explicit_but_invalid_is_error(query, detail):
    r = calc(query)
    assert r.status == "error" and detail in r.detail


# ---- rate x count from evidence ------------------------------------------------------

@pytest.fixture(scope="module")
def retriever():
    return LocalRetriever()


@pytest.mark.parametrize(
    "query, rate, total",
    [(DOUBLE_Q, "$1,450", "$4,350"), (SINGLE_Q, "$1,890", "$5,670")],
)
def test_room_type_picks_its_own_rate(retriever, query, rate, total):
    p = retriever.retrieve(query)
    r = calc(query, [p])
    assert r.status == "ok"
    assert r.output.startswith(f"{rate} × 3 = {total}")
    assert "housing.md#dorm-fees" in r.output


def test_number_words_and_digits(retriever):
    q = "According to the campus handbook, how much is a single room for 2 semesters?"
    assert calc(q, [retriever.retrieve(q)]).output.startswith("$1,890 × 2 = $3,780")


def test_unspecified_room_type_is_error(retriever):
    r = calc(AMBIGUOUS_Q, [retriever.retrieve(AMBIGUOUS_Q)])
    assert r.status == "error" and "specify the type" in r.detail
    assert "$1,450" in r.detail and "$1,890" in r.detail


@pytest.mark.parametrize(
    "passages, detail",
    [
        ([], "no passages"),
        ([Passage(source="x.md#a", text="A\n\nNo prices here.")], "no '$... per semester' rate"),
        (
            [Passage(source="a.md#f", text="Fees\n\nA double room is $1,450 per semester."),
             Passage(source="b.md#f", text="Fees\n\nA double room is $1,500 per semester.")],
            "conflicting rates",
        ),
    ],
)
def test_missing_or_conflicting_evidence_is_error(passages, detail):
    r = calc("What is the total double room fee for 2 semesters?", passages)
    assert r.status == "error" and detail in r.detail


def test_rate_not_chosen_by_position(tmp_path):
    reversed_corpus = (
        "# Housing\n\n## Dorm Fees\n\n"
        "Single rooms cost $1,890 per semester. "
        "The standard double-room dorm fee is $1,600 per semester.\n"
    )
    (tmp_path / "housing.md").write_text(reversed_corpus, encoding="utf-8")
    r = LocalRetriever(tmp_path)
    p = r.retrieve(DOUBLE_Q)
    assert calc(DOUBLE_Q, [p]).output.startswith("$1,600 × 3 = $4,800")
    assert calc(SINGLE_Q, [p]).output.startswith("$1,890 × 3 = $5,670")


# ---- integration: estimate -> route -> LocalRetriever -> execute(calculate) -----------

class RecordingProvider:
    """Fixture model that restates the calculator result it was given (so the
    Day 4 confidence check can accept it), or a fixed reply otherwise."""

    def __init__(self):
        self.prompts = []

    def complete(self, model, messages, *, max_tokens, temperature):
        prompt = messages[-1].content
        self.prompts.append(prompt)
        m = re.search(r"\[Tool result: calculator\]\n.*?(?:=|≈)\s*(\S+)", prompt)
        return ProviderReply(f"The result is {m.group(1)}." if m else "[fixture reply]", 100, 20)


def run(query, retriever=None):
    prov = RecordingProvider()
    gw = Gateway(prov, Settings(groq_api_key="test"))
    kw = {"retriever": retriever.retrieve} if retriever else {}
    return execute(gw, query, route(estimate(query)), tools={"calculator": calculate}, **kw), prov


def kinds(trace):
    return [(s.step.kind, s.status) for s in trace.steps]


def test_arithmetic_seed_end_to_end():
    q = SEEDS["m1"]["question"]
    trace, prov = run(q)
    assert kinds(trace) == [("tool", "ok"), ("model", "ok")]
    (prompt,) = prov.prompts
    assert q in prompt and "1847 × 392 = 724024" in prompt


@pytest.mark.parametrize("query, rate, total", [(DOUBLE_Q, "$1,450", "$4,350"), (SINGLE_Q, "$1,890", "$5,670")])
def test_room_fee_end_to_end(retriever, query, rate, total):
    trace, prov = run(query, retriever)
    assert kinds(trace) == [("retrieval", "ok"), ("tool", "ok"), ("model", "ok")]
    assert trace.steps[0].source == "housing.md#dorm-fees"
    (prompt,) = prov.prompts
    assert query in prompt
    assert "[Source: housing.md#dorm-fees]" in prompt
    assert f"{rate} × 3 = {total}" in prompt


def test_changed_corpus_changes_total(tmp_path):
    """Central regression: rates reversed and the double-room price changed."""
    (tmp_path / "housing.md").write_text(
        "# Housing\n\n## Dorm Fees\n\n"
        "Single rooms cost $1,890 per semester. "
        "The standard double-room dorm fee is $1,525 per semester.\n",
        encoding="utf-8",
    )
    trace, prov = run(DOUBLE_Q, LocalRetriever(tmp_path))
    assert trace.status == "complete"
    (prompt,) = prov.prompts
    assert "$1,525 × 3 = $4,575" in prompt and "$4,350" not in prompt


def test_ambiguous_room_fee_blocks_model(retriever):
    trace, prov = run(AMBIGUOUS_Q, retriever)
    assert kinds(trace) == [("retrieval", "ok"), ("tool", "not_applicable"), ("model", "skipped")]
    assert "specify the type" in trace.steps[1].output
    assert trace.status == trace.stop_code == "needs_clarification" and prov.prompts == []
    assert trace.clarification.code == "ambiguous_calculation" and "Which type do you mean?" in trace.clarification.question


# ---- regressions: partial evaluation and wrong-type rates ---------------------------

@pytest.mark.parametrize(
    "query, symbol",
    [("Calculate 2^3 + 4.", "^"), ("Calculate 200 + 10%.", "%"), ("Calculate 2^3.", "^"), ("What is 4 * 5% ?", "%")],
)
def test_unsupported_operator_fails_whole_expression_and_blocks_model(query, symbol):
    r = calc(query)
    assert r.status == "error" and f"unsupported operator '{symbol}'" in r.detail
    trace, prov = run(query)
    assert kinds(trace) == [("tool", "failed"), ("model", "skipped")]
    assert prov.prompts == []


@pytest.mark.parametrize("query", ["A bike costs $240 and is 15% off this week.", "What is 15% of 80?"])
def test_percent_without_operator_is_not_a_calculation(query):
    assert calc(query).status == "not_applicable"


def test_supported_expression_control():
    trace, prov = run("Calculate (2 + 3) * 4.")
    assert kinds(trace) == [("tool", "ok"), ("model", "ok")]
    assert "(2 + 3) × 4 = 20" in prov.prompts[0]


SINGLE_ONLY = "# Housing\n\n## Dorm Fees\n\nSingle rooms cost $1,890 per semester.\n"


def test_only_other_type_rate_is_error_not_substitution(tmp_path):
    (tmp_path / "housing.md").write_text(SINGLE_ONLY, encoding="utf-8")
    retr = LocalRetriever(tmp_path)
    r = calc(DOUBLE_Q, [retr.retrieve(DOUBLE_Q)])
    assert r.status == "error" and "double" in r.detail and "single" in r.detail.lower()
    trace, prov = run(DOUBLE_Q, retr)
    assert kinds(trace) == [("retrieval", "ok"), ("tool", "failed"), ("model", "skipped")]
    assert prov.prompts == []


def test_single_only_corpus_then_double_rate_added(tmp_path):
    housing = tmp_path / "housing.md"
    housing.write_text(SINGLE_ONLY, encoding="utf-8")
    trace, prov = run(SINGLE_Q, LocalRetriever(tmp_path))  # control: matching type
    assert trace.status == "complete" and "$1,890 × 3 = $5,670" in prov.prompts[0]

    housing.write_text(SINGLE_ONLY.rstrip("\n") + " The standard double-room dorm fee is $1,575 per semester.\n",
                       encoding="utf-8")
    trace, prov = run(DOUBLE_Q, LocalRetriever(tmp_path))  # reload after the change
    assert kinds(trace) == [("retrieval", "ok"), ("tool", "ok"), ("model", "ok")]
    (prompt,) = prov.prompts
    assert "$1,575 × 3 = $4,725" in prompt
    assert "The standard double-room dorm fee is $1,575 per semester." in prompt


def test_unspecific_question_accepts_the_only_rate(tmp_path):
    (tmp_path / "housing.md").write_text(SINGLE_ONLY, encoding="utf-8")
    p = LocalRetriever(tmp_path).retrieve(AMBIGUOUS_Q)
    assert calc(AMBIGUOUS_Q, [p]).output.startswith("$1,890 × 3 = $5,670")


# ---- whole-input rule: unsupported parts fail the whole request ----------------------

@pytest.mark.parametrize(
    "query, bad",
    [
        ("Calculate 1e3 + 4.", "e3"),
        ("Calculate 2 + 3x.", "x"),
        ("Calculate 6! + 2 * 3.", "!"),
        ("Compute 7 + 2y.", "y"),          # different strong cue
        ("What is 5 + 4i?", "i"),          # "what is" cue with an operator
    ],
)
def test_cued_payload_must_parse_completely(query, bad):
    r = calc(query)
    assert r.status == "error" and f"unsupported input '{bad}'" in r.detail
    plan = route(estimate(query))
    assert any(s.tool == "calculator" for s in plan.steps)  # the estimator routes it here
    trace, prov = run(query)
    assert kinds(trace) == [("tool", "failed"), ("model", "skipped")]
    assert prov.prompts == []


@pytest.mark.parametrize("query", ["Is 1e3 + 4 more than 1000?", "Is 6! + 2 * 3 above 10?", "Does 3 + 4x equal 7?"])
def test_uncued_expression_glued_to_unknown_syntax_is_error(query):
    r = calc(query)
    assert r.status == "error" and "cannot read" in r.detail


@pytest.mark.parametrize(
    "query, output",
    [("Calculate (2 + 3) * 4.", "(2 + 3) × 4 = 20"), ("What is 0.10 + 0.20?", "0.10 + 0.20 = 0.30")],
)
def test_supported_controls_keep_punctuation_and_decimals(query, output):
    trace, prov = run(query)
    assert kinds(trace) == [("tool", "ok"), ("model", "ok")]
    assert trace.steps[0].output == output and output in prov.prompts[0]


@pytest.mark.parametrize("query", ["What is 5G?", "What is the capital of Japan?", "What is 04/05/2024 written out in words?"])
def test_what_is_without_operator_is_not_a_calculation(query):
    assert calc(query).status == "not_applicable"


def test_clause_boundary_ends_payload():
    assert calc("What is 18 × 7, and is that more than 120?").output == "18 × 7 = 126"


def test_price_limit_not_applicable_model_still_runs():
    q = "Find a study room that costs under $50 near the library."
    plan = route(estimate(q))
    assert any(s.tool == "calculator" for s in plan.steps)  # estimator routes it to the calculator
    trace, prov = run(q)
    assert ("tool", "not_applicable") in kinds(trace)
    assert trace.status == "complete"
    (prompt,) = prov.prompts
    assert q in prompt and "Tool result" not in prompt
