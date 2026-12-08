"""Which amount a draft claims as the answer to a money word problem, checked against the calculator.

Real estimator, router, calculator, executor, budget and POST /ask; only the model provider is a scripted
offline fixture (the drafts below are fixture text, not model output). The question wording is fresh: it is
not taken from any frozen benchmark question.
"""
import pytest
from fastapi.testclient import TestClient

from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

S = Settings(groq_api_key="fixture")
OUT = 30
# Real calculator: "total = $265 (one-time $85 registration fee; $20 per month × 9 months = $180)"
Q265 = "A tutoring service charges a one-time $85 registration fee plus $20 per month. What is the total cost for 9 months?"
# Real calculator: "total = $19 (8 pens × $3 = $24; − $5 off)"
Q19 = "Pens cost $3 each. Sam buys 8 pens and uses a $5 coupon. How much does Sam pay?"
FIX = {Q265: "The total is $265.", Q19: "Sam pays $19."}


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        return ProviderReply(self.replies.pop(0), 100, OUT)


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, query, *replies):
    prov = Scripted(*replies)
    g = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: g)
    r = client.post("/ask", json={"query": query})
    assert r.status_code == 200, r.text
    return r.json(), prov


def first_check(t):
    m = next(s for s in t["steps"] if s["step"]["kind"] == "model" and s["attempt"] == 0)
    return m["assessment"] or t["assessment"]


def reasons(t):
    return " | ".join(first_check(t)["reasons"])


def calculator_output(t):
    return next(s["output"] for s in t["steps"] if s["step"]["kind"] == "tool" and s["step"]["tool"] == "calculator")


# ---- Milestone 1: the four reproduced defects (POST /ask, real calculator) ----------------------------------

def test_case_a_trailing_period_sentence_does_not_reject_correct_total(client):
    """Was read as 9 ("That covers 9 months.") and the correct answer was rejected."""
    draft = "The total is $265. That covers 9 months."
    t, prov = ask(client, Q265, draft, FIX[Q265])
    assert calculator_output(t).startswith("total = $265")
    assert first_check(t)["decision"] == "accept", reasons(t)
    assert "draft's conclusion 265 matches the calculator result 265" in reasons(t)
    assert len(prov.calls) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_case_b_intermediate_amount_before_coupon_does_not_reject_correct_total(client):
    """Was read as 24 (the pre-coupon amount) and the correct answer was rejected."""
    draft = "That is $24, minus the $5 coupon gives $19."
    t, prov = ask(client, Q19, draft, FIX[Q19])
    assert calculator_output(t).startswith("total = $19")
    assert first_check(t)["decision"] == "accept", reasons(t)
    assert "draft's conclusion 19 matches the calculator result 19" in reasons(t)
    assert len(prov.calls) == 1 and t["status"] == "complete" and t["answer"] == draft


def test_case_c_subtotal_matching_the_calculator_does_not_release_wrong_total(client):
    """Was read as 19 (the subtotal) and the wrong final amount $14 was released."""
    draft = "The subtotal is $19, minus the $5 coupon gives $14."
    t, prov = ask(client, Q19, draft, FIX[Q19])
    assert first_check(t)["decision"] == "escalate", reasons(t)
    assert "arithmetic mismatch: draft concludes 14 but the calculator gave 19" in reasons(t)
    assert t["answer"] != draft and len(prov.calls) == 2  # the wrong draft is never the released answer


def test_case_d_identifier_matching_the_calculator_does_not_release_wrong_total(client):
    """Was read as 265 (a membership number) and the wrong total $266 was released."""
    draft = "The total is $266. Your membership number is 265."
    t, prov = ask(client, Q265, draft, FIX[Q265])
    assert first_check(t)["decision"] == "escalate", reasons(t)
    assert "arithmetic mismatch: draft concludes 266 but the calculator gave 265" in reasons(t)
    assert t["answer"] != draft and len(prov.calls) == 2


# ---- Milestone 3: paired adversarial drafts ----------------------------------------------------------------
# Each scenario: the calculator's value C, a CORRECT draft and an INCORRECT (or unresolvable) draft. In the
# incorrect drafts C usually still appears, in a role that is not the answer (a subtotal, a discount, a rate,
# an identifier, a count, a period, a percentage, a ruled-out value, a working step), so a reader that picked
# numbers matching the calculator would wrongly release them. expected = the claim the draft makes, read
# from the draft alone, or None when the draft's final amount cannot be identified reliably.
import inspect  # noqa: E402
from decimal import Decimal  # noqa: E402

from neuroroute import api, money_claims  # noqa: E402
from neuroroute.schemas import ToolResult  # noqa: E402

PAIRS = [
    # id, C, correct draft, its claim, incorrect draft, its claim
    ("final-vs-percent", "72", "The final price is $72. The discount was 10%.", "72",
     "The final price is $70. The discount was 10%, down from $72.", "70"),
    ("subtotal-then-due", "72", "The subtotal is $80, but the amount due is $72.", "72",
     "The subtotal is $72, but the amount due is $64.", "64"),
    ("reference-number", "72", "The final amount is $72. Reference number: 80.", "72",
     "The final amount is $80. Reference number: 72.", "80"),
    ("discount-then-pays", "65", "After a $10 discount, the customer pays $65.", "65",
     "After a $65 discount, the customer pays $10.", "10"),
    ("original-vs-final-charge", "75", "The original charge was $65, but the final charge is $75.", "75",
     "The original charge was $75, but the final charge is $65.", "65"),
    ("total-for-period", "120", "The total is $120 for 12 months.", "120",
     "The total is $132 for 12 months, or 120 days of service.", "132"),
    ("parenthetical-working", "32", "She pays $32 ($10 + $22).", "32",
     "She pays $34 ($12 + $22 = $32 before the fee).", "34"),
    ("explicit-correction", "35", "The total is $30. Actually, the corrected total is $35.", "35",
     "The total is $35. Actually, the corrected total is $30.", "30"),
    ("alternatives", "30", "The amount is $30.", "30",
     "The amount is either $30 or $35.", None),
    ("range", "25", "The total is $25.", "25",
     "The total is between $20 and $30.", None),
    ("trailing-period-sentence", "265", "The total is $265. That covers 9 months.", "265",
     "The total is $256. That covers 265 days.", "256"),
    ("chain-after-coupon", "19", "That is $24, minus the $5 coupon gives $19.", "19",
     "The subtotal is $19, minus the $5 coupon gives $14.", "14"),
    ("membership-number", "265", "The total is $265. Your membership number is 266.", "265",
     "The total is $266. Your membership number is 265.", "266"),
    ("monthly-rate", "265", "At $20 per month plus the $85 fee, the total is $265.", "265",
     "It costs $265 per month, so the total is $2,385.", "2385"),
    ("component-fee", "265", "The registration fee is $85 and the total is $265.", "265",
     "The registration fee is $265 and the total is $445.", "445"),
    ("operand-in-working", "265", "9 × $20 = $180, and $180 + $85 = $265.", "265",
     "$265 - $9 = $256, so the total is $256.", "256"),
    ("ruled-out", "265", "The total is $265, not $256.", "265",
     "The total is $256, not $265.", "256"),
    ("change-after-payment", "5", "She pays $15 with a $20 bill, so her change is $5.", "5",
     "She pays $15 with a $20 bill, so her change is $6.", "6"),
    ("bundle-subtotal-before-coupon", "13", "Twelve notebooks cost $18, and after the $5 coupon she pays $13.", "13",
     "Twelve notebooks cost $13 before the coupon, so she pays $8.", "8"),
    ("percentage-distractor", "68", "With 15% off, the sale price is $68.", "68",
     "The sale price is $58; that is 68% of the original.", "58"),
    ("ticket-count", "72", "Leo buys 6 tickets for a total of $72.", "72",
     "Leo buys 72 tickets for a total of $6.", "6"),
    ("days-distractor", "265", "Over 12 months the plan costs $265 in total.", "265",
     "Over 265 days the plan costs $240 in total.", "240"),
    ("approximate", "265", "The total is $265.", "265",
     "The total is about $265.", None),
    ("tentative", "265", "The total is exactly $265.", "265",
     "I think the total is probably $265.", None),
    ("contradictory-finals", "265", "The total is $265. Sam pays $265.", "265",
     "The total is $265. Sam pays $256.", None),
    ("answer-marker", "19", "Working: 8 × $3 = $24; $24 − $5 = $19. **Answer: $19**", "19",
     "Working: 8 × $3 = $24; $24 − $5 = $19. **Answer: $24**", "24"),
    ("latex", "265", r"The total is \(\$265\).", "265",
     r"The total is \boxed{256}.", "256"),
    ("dollars-word", "265", "You owe 265 dollars.", "265",
     "You owe 256 dollars for 265 days.", "256"),
    ("price-drops-from-to", "19", "With the coupon, the price drops from $24 to $19.", "19",
     "With the coupon, the price drops from $19 to $14.", "14"),
    ("thousands-ruled-out", "1020", "The total comes to $1,020.", "1020",
     "The total comes to $1,200, not $1,020.", "1200"),
    ("discount-equal-to-result", "72", "After the $8 discount, she pays $72.", "72",
     "The discount is $72, so she pays $648.", "648"),
    ("tax-component", "45", "With $3 tax, the bill comes to $45.", "45",
     "The tax is $45, so the bill comes to $48.", "48"),
    ("order-number", "265", "Order #256: the total is $265.", "265",
     "Order #265: the total is $256.", "256"),
    ("rate-with-approx-aside", "265", "The total is $265, about $29 a month.", "265",
     "The total is $256, about $28 a month, not $265.", "256"),
    # Added after the unseen-phrasing check (confidence-money-fix/unseen_phrasings_first_run.md) found that an
    # earlier payment ("after paying $50") was read as the final amount.
    ("earlier-payment-vs-balance", "150", "After paying $50 upfront, the remaining balance is $150.", "150",
     "After paying $150 upfront, the remaining balance is $50.", "50"),
]
DRAFTS = [(f"{pid}-correct", c, good, claim_good) for pid, c, good, claim_good, _, _ in PAIRS] + \
         [(f"{pid}-incorrect", c, bad, claim_bad) for pid, c, _, _, bad, claim_bad in PAIRS]


def test_there_are_at_least_thirty_pairs_with_correct_and_incorrect_answers():
    assert len(PAIRS) >= 30
    for pid, c, _, claim_good, _, claim_bad in PAIRS:
        assert claim_good == c, pid           # every correct draft claims the calculator's value
        assert claim_bad != c, pid            # every incorrect draft claims something else, or nothing


def test_the_extractor_cannot_see_the_calculator_value():
    assert list(inspect.signature(money_claims.money_conclusion).parameters) == ["text"]


@pytest.mark.parametrize("did, c, draft, expected", DRAFTS, ids=[d[0] for d in DRAFTS])
def test_extracted_claim(did, c, draft, expected):
    value, why = money_claims.money_conclusion(draft)
    assert (None if value is None else format(value.normalize(), "f")) == expected, why


def _values_to_try(c: str, draft: str, expected: str | None) -> list[Decimal]:
    """The calculator values used for one fixed draft: C, the claim, every other number in the draft, and one
    number that appears nowhere."""
    nums = {money_claims.to_decimal(n) for n in __import__("re").findall(r"\d(?:[\d,]*\d)?(?:\.\d+)?", draft)}
    vals = {Decimal(c), Decimal("987654")} | {n for n in nums if n is not None}
    if expected is not None:
        vals.add(Decimal(expected))
    return sorted(vals)


def _stub_calculator(value: Decimal):
    def calculate(query, passages):
        return ToolResult(status="ok", output=f"total = ${value:,} (fixture calculator)")
    return calculate


@pytest.mark.parametrize("did, c, draft, expected", DRAFTS, ids=[d[0] for d in DRAFTS])
def test_claim_is_independent_of_the_calculator_value_through_post_ask(client, monkeypatch, did, c, draft, expected):
    """The draft stays fixed while the calculator's value changes: the claim read from it never moves, the draft
    is accepted only when the calculator's value equals that claim, and a draft whose final amount cannot be
    identified is never accepted, whatever the calculator says."""
    for v in _values_to_try(c, draft, expected):
        monkeypatch.setitem(api.TOOLS, "calculator", _stub_calculator(v))
        t, _ = ask(client, Q19, draft, f"The total is ${v:,}.", f"The total is ${v:,}.")
        a, why = first_check(t), reasons(t)
        if expected is None:
            assert a["decision"] == "escalate" and f"calculator gave {v}, but " in why, (v, why)
        elif Decimal(expected) == v:
            assert a["decision"] == "accept" and f"draft's conclusion {expected}" in why, (v, why)
            assert t["answer"] == draft
        else:
            assert a["decision"] == "escalate", (v, why)
            assert f"arithmetic mismatch: draft concludes {expected} but the calculator gave {v}" in why, (v, why)
            assert t["answer"] != draft


# ---- real calculator, fresh questions ------------------------------------------------------------------------
REAL = [
    ("A jacket costs $80 and is 10% off. What is the sale price?", "sale price = $72",
     "The original price was $80, so the sale price is $72.", "accept"),
    ("A jacket costs $80 and is 10% off. What is the sale price?", "sale price = $72",
     "The sale price is $80. The discount was $72 off? No: 10% of $80 is $8.", "escalate"),
    ("A ticket costs $12. Leo buys 6 tickets. What is the total cost?", "total = $72",
     "6 tickets × $12 = $72. The total cost is $72.", "accept"),
    ("A ticket costs $12. Leo buys 6 tickets. What is the total cost?", "total = $72",
     "The total cost is $12 for each of the 72 seats.", "escalate"),
    ("Mugs cost $6 each. Ana buys 5 mugs and has a $4-off voucher. How much does she pay?", "total = $26",
     "Five mugs cost $30; with the $4-off voucher she pays $26.", "accept"),
    ("Mugs cost $6 each. Ana buys 5 mugs and has a $4-off voucher. How much does she pay?", "total = $26",
     "Five mugs cost $26 before the voucher, so she pays $22.", "escalate"),
]


@pytest.mark.parametrize("query, calc, draft, decision", REAL)
def test_real_calculator_questions(client, query, calc, draft, decision):
    t, prov = ask(client, query, draft, "The answer is wrong.", "The answer is wrong.")
    assert calculator_output(t).startswith(calc)
    assert first_check(t)["decision"] == decision, reasons(t)
    assert (t["answer"] == draft) == (decision == "accept")


# ---- what the money reader preserves ------------------------------------------------------------------------
def test_truncated_money_draft_is_never_released(client):
    """A cut-off draft is escalated whatever amount it states (provider finish_reason=length)."""
    class CutOff(Scripted):
        def complete(self, model, messages, *, max_tokens, temperature):
            r = super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)
            return ProviderReply(r.text, r.input_tokens, r.output_tokens, finish_reason="length") \
                if len(self.calls) == 1 else r
    prov = CutOff("The total is $19.", "Sam pays $19.")
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: Gateway(prov, S))
    t = client.post("/ask", json={"query": Q19}).json()
    assert first_check(t)["decision"] == "escalate" and "cut off" in reasons(t)
    assert t["answer"] == "Sam pays $19." and len(prov.calls) == 2


def test_plain_arithmetic_still_uses_the_existing_reader(client):
    t, _ = ask(client, "What is 1847 * 392?", "The answer is 724024.")
    assert "conclusion in the final numeric sentence" in reasons(t) and t["status"] == "complete"


def test_plain_arithmetic_ignores_identifier_numbers(client):
    """Same defect as case D, outside money: a reference number matching the result is not the answer."""
    t, prov = ask(client, "What is 1847 * 392?", "The product is 724025. Reference number 724024.", "724024")
    assert "draft concludes 724025" in reasons(t) and len(prov.calls) == 2
