"""Natural-language money calculations (neuroroute.tools.word_problems) and how the calculator classifies
what it cannot compute.

Every question here was written for this file. None is from data/eval, the offline 40-question suite or the
frozen general-12 experiment (checked below), and no production code refers to any of them. Expected values
were worked out by hand; the solver uses Decimal arithmetic.

Failure classes (ToolResult.error_kind):
  malformed_expression     arithmetic the calculator cannot read           -> strict: the request fails
  missing_evidence         needs a rate that is not in the question         -> strict: the request fails
  unsupported_calculation  well-formed language the solver does not handle  -> the model answers, labelled
                                                                              "not calculator-verified"
  ambiguous                the question leaves something essential open     -> no result (clarification, M3)
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.tools.calculator import calculate
from neuroroute.tools.word_problems import word_problem

ROOT = Path(__file__).resolve().parent.parent

# ---- positive: computed exactly -----------------------------------------------------------------------

POSITIVE = [
    # one-time fee + weekly rate
    ("A climbing gym charges a $35 sign-up fee and $18 per week. What is the total cost for the first 6 weeks?",
     "total = $143"),
    # monthly rate with a decimal amount
    ("A streaming service costs $9.50 a month. How much does it cost in total for 12 months?", "total = $114"),
    # fee described as one-time + monthly rate, "over 4 months"
    ("A storage unit has a one-time $20 setup fee plus $45 per month. What will Jordan pay in total over 4 months?",
     "total = $200"),
    # yearly rate
    ("An annual museum membership costs $65 per year. What is the total cost for 3 years?", "total = $195"),
    # rate before fee, activation fee
    ("A phone plan costs $25 per month plus a one-time $15 activation fee. What is the total for the first 6 months?",
     "total = $165"),
    # bundle pricing with a decimal bundle price
    ("Lemons are sold at 4 for $2.40. Priya buys 12 lemons. How much does she spend in total?", "total = $7.20"),
    # bundle pricing, whole sets
    ("Candles are sold at 3 for $10. Ben buys 9 candles. What is the total cost?", "total = $30"),
    # identical quantities at a unit price
    ("Erasers cost $0.75 each. Leo buys 8 erasers. What is the total cost?", "total = $6"),
    # safe percentage discount on a single price
    ("A bike costs $480. It is on sale for 20% off. What is the sale price?", "sale price = $384"),
    ("A shirt costs $40 and is discounted by 25%. What is the sale price?", "sale price = $30"),
    ("A $1,250 sofa is marked 10% off. What is the sale price?", "sale price = $1,125"),
    # hyphenated money expression ("$15-off")
    ("Tom buys a $60 jacket and uses a $15-off coupon. How much does he pay in total?", "total = $45"),
    # additional purchase alongside unit-priced items
    ("Mugs cost $7 each. Ana buys 3 mugs and also buys a $12 teapot. What is the total?", "total = $33"),
    # two unit prices + change
    ("Socks cost $4 each and hats cost $11 each. Kim buys 5 socks and 2 hats and pays with a $50 bill. "
     "How much change does she get?", "change = $8"),
    # fixed discount stated as "a $2 discount"
    ("Pencils cost $1.20 each. Eli buys 5 pencils and gets a $2 discount. What does he pay in total?", "total = $4"),
    # bundle + an additional purchase described with "of"
    ("Juice boxes are sold at 6 for $4.50. Nora buys 18 juice boxes and a $3 bag of chips. What is the total cost?",
     "total = $16.50"),
    # "a coffee costs $4" read as a unit price because coffees are bought; hyphenated voucher
    ("A coffee costs $4 and a muffin costs $3. Sara buys 2 coffees and a muffin and uses a $5-off voucher. "
     "What is the total?", "total = $6"),
    # booking fee + identical tickets
    ("Concert tickets cost $55 each. Omar buys 4 tickets and pays a $12 booking fee. What is the total cost?",
     "total = $232"),
]


@pytest.mark.parametrize("query, result", POSITIVE)
def test_well_formed_money_questions_are_computed(query, result):
    r = calculate(query, [])
    assert r.status == "ok" and r.error_kind is None
    assert r.output.startswith(result + " (")  # the derivation follows in brackets


def test_the_derivation_shows_every_condition():
    r = calculate(POSITIVE[0][0], [])
    assert r.output == "total = $143 (one-time $35 sign-up fee; $18 per week × 6 weeks = $108)"
    r = calculate(POSITIVE[15][0], [])
    assert "3 × $4.50 = $13.50" in r.output and "$3 bag of chips" in r.output


def test_decimal_arithmetic_has_no_float_drift():
    r = calculate("Stickers cost $0.10 each. Ivy buys 3 stickers. What is the total cost?", [])
    assert r.output.startswith("total = $0.30 (")


# ---- negative: never a partial or guessed result -------------------------------------------------------

NEGATIVE = [
    # unsupported language: the model may answer, labelled as not calculator-verified
    ("A meal costs $48 and Raj leaves a 15% tip. What is the total?", "unsupported_calculation", "'tip'"),
    ("A $90 dress has 8% sales tax. What is the total cost?", "unsupported_calculation", "'tax'"),
    ("Three friends split a $66 bill equally. How much does each pay?", "unsupported_calculation", "'split'"),
    ("Tickets cost $10 each. Buy 2 get 1 free. Lila buys 3 tickets. What is the total?", "unsupported_calculation",
     "'free'"),
    ("A coat costs $120. Half price on Tuesdays. How much does it cost on Tuesday?", "unsupported_calculation", "Half"),
    ("What is the total cost if a $200 savings account earns 3% interest per year for 2 years?",
     "unsupported_calculation", "states its own rate"),
    # a number the solver cannot place is never dropped or guessed
    ("Eva pays a $25 deposit and $40 per night for 3 nights. What is the total cost?", "unsupported_calculation",
     "'deposit'"),
    ("Tara buys 3 scarves and 2 belts for $40. What is the total cost?", "ambiguous", "no price is given for the scarves"),
    # ambiguous: something essential is open
    ("Apples are sold at 5 for $3. Mia buys 7 apples. What is the total cost?", "ambiguous", "not a multiple of 5"),
    ("A gym costs $30 per month. What is the total cost?", "ambiguous", "number of months is not stated"),
    ("Notebooks cost $2 each. Zoe buys some notebooks and a $5 pen set. What is the total?", "ambiguous",
     "number of notebooks bought is not stated"),
    ("A lamp costs $50 and is 120% off. What is the sale price?", "ambiguous", "more than the whole price"),
    ("Kai buys 2 books at $14 each and pays with a $20 bill. How much change does he get?", "ambiguous",
     "less than the total"),
    ("Dev buys 3 wraps and pays with a $20 bill. How much change does he get?", "ambiguous", "no price"),
    # missing evidence: the rate genuinely has to come from a source
    ("How much does it cost to rent the hall for 3 days?", "missing_evidence", None),
    # malformed arithmetic stays strict
    ("What is 12 + * 4 dollars?", "malformed_expression", None),
    ("What is 7 * (3 + ?", "malformed_expression", None),
]


@pytest.mark.parametrize("query, kind, why", NEGATIVE)
def test_unsupported_ambiguous_or_malformed_questions_give_no_result(query, kind, why):
    r = calculate(query, [])
    assert r.status == "error" and r.output == "" and r.error_kind == kind, (r.status, r.error_kind, r.detail)
    if why:
        assert why in r.detail


def test_rates_in_the_question_are_never_sent_to_retrieval():
    """A rate stated in the question is not 'missing evidence'; a rate that is not stated is."""
    stated = calculate("A bike rental is $14 per day. What is the total cost for 3 days?", [])
    assert stated.status == "ok" and stated.output.startswith("total = $42 (")
    missing = calculate("What does it cost to rent a kayak for 3 days?", [])
    assert missing.status == "error" and missing.error_kind == "missing_evidence"


def test_not_a_money_question_is_left_to_the_other_calculator_paths():
    assert word_problem("What is 48 + 17?") is None
    assert word_problem("A bus leaves at 9 and arrives at 11. How long is the trip?") is None


def test_the_cases_are_fresh():
    texts = [q for q, *_ in POSITIVE + NEGATIVE]
    bench = {json.loads(l)["question"].strip().lower() for l in (ROOT / "data" / "eval" / "questions.jsonl")
             .read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not [t for t in texts if t.strip().lower() in bench]
    assert len(POSITIVE) + len(NEGATIVE) >= 25
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "neuroroute").rglob("*.py"))
    assert not [t for t in texts if t[:40] in src]  # no benchmark wording in production code


FROZEN_GENERAL12 = ROOT.parent / "neuroroute_eval_logs" / "live-ask-general12" / "questions.json"


def test_the_cases_are_not_in_the_historical_live_ask_set():
    """The frozen live-ask-general12 questions are a private experiment log outside the repository; a clean
    submission clone does not have them, so only this comparison is skipped there."""
    if not FROZEN_GENERAL12.is_file():
        pytest.skip(f"external historical log not available in this checkout: {FROZEN_GENERAL12}")
    texts = [q for q, *_ in POSITIVE + NEGATIVE]
    frozen = json.loads(FROZEN_GENERAL12.read_text(encoding="utf-8"))
    frozen = frozen["questions"] if isinstance(frozen, dict) else frozen
    frozen_texts = {(q.get("question") or q.get("text")).strip().lower() for q in frozen}
    assert not [t for t in texts if t.strip().lower() in frozen_texts]


# ---- through POST /ask: what each class does to the request ---------------------------------------------

class Recorder:
    """FIXTURE: records prompts; replies with a fixed sentence."""

    def __init__(self, text="The total is $42."):
        self.text, self.prompts = text, []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.prompts.append(messages[-1].content)
        if messages[0].content.startswith("You check another model's draft"):
            return ProviderReply('{"verdict": "supported", "reason": "fixture"}', 50, 10, "stop")
        return ProviderReply(self.text, 50, len(self.text.split()), "stop")


@pytest.fixture
def ask(monkeypatch):
    for k in ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY"):
        monkeypatch.delenv(k, raising=False)
    client = TestClient(app)

    def _ask(query, prov):
        gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
        app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
        r = client.post("/ask", json={"query": query})
        assert r.status_code == 200, r.text
        return r.json()

    yield _ask
    app.dependency_overrides.clear()


def tool_step(t):
    return next(s for s in t["steps"] if s["step"]["kind"] == "tool")


def test_ask_computed_answer_is_checked_against_the_calculator(ask):
    prov = Recorder("The total comes to $143.")
    t = ask(POSITIVE[0][0], prov)
    assert "[Tool result: calculator]\ntotal = $143 (" in prov.prompts[0]
    assert t["status"] == "complete" and "matches the calculator result 143" in t["assessment"]["reasons"][0]


def test_ask_wrong_draft_on_a_computed_question_is_rejected(ask):
    prov = Recorder("The total comes to $108.")  # forgot the sign-up fee
    t = ask(POSITIVE[0][0], prov)
    first = next(s for s in t["steps"] if s["step"]["kind"] == "model")
    assert first["assessment"]["decision"] == "escalate"
    assert t["status"] != "complete" or "143" in t["answer"]  # never released as $108


def test_ask_unsupported_language_falls_back_to_the_model_without_claiming_verification(ask):
    prov = Recorder("With an 8% tax the total is $97.20.")
    t = ask(NEGATIVE[1][0], prov)
    tool = tool_step(t)
    assert tool["status"] == "not_applicable" and "not checked by the calculator" in tool["output"]
    assert "[Tool result: calculator]" not in prov.prompts[0]
    reasons = t["assessment"]["reasons"]
    assert reasons[0].startswith("not calculator-verified")
    assert not any("matches the calculator" in r for r in reasons)


@pytest.mark.parametrize("query, kind", [
    ("How much does it cost to rent the hall for 3 days?", "missing_evidence"),
    ("What is 7 * (3 + ?", "malformed_expression"),
])
def test_ask_missing_evidence_and_malformed_arithmetic_stay_strict(ask, query, kind):
    prov = Recorder()
    t = ask(query, prov)
    steps = [s for s in t["steps"] if s["step"]["kind"] in ("retrieval", "tool") and s["status"] == "failed"]
    assert steps, "a strict failure must stop at the retrieval or tool step"
    assert prov.prompts == [] and t["status"] == "failed" and t["stop_code"] == "step_failed" and not t["answer"]
