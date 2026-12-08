"""Which amount a draft claims as its answer to a money word problem.

    from neuroroute.money_claims import money_conclusion
    value, how = money_conclusion("The subtotal is $19, minus the $5 coupon gives $14.")   # (Decimal("14"), ...)

Used by the confidence check when the calculator's result is a money amount ("total = $265 (...)",
"$1,450 × 3 = $4,350"). The draft is read ON ITS OWN: this module never sees the calculator's value,
so no number can be chosen because it happens to match it. When the claim cannot be identified
reliably the result is (None, why), and the confidence check treats that as unclear (bounded
regeneration, never release).

How a draft is read. Every number is given a ROLE from its own unit and the words next to it:

  final       the amount the draft says is paid / due / the answer: "the total is $265", "Sam pays $19",
              "the amount due is $72", "... gives $19", "$65 after the discount", "Answer: $265"
  weak        an amount after a generic link only: "that is $24", "= $225", "it costs $24"
  bare        a currency amount with no cue at all ("$265.")
  excluded    never the answer:
                subtotal    "the subtotal is $80", "the original charge was $65", "$80 before the discount"
                discount    "a $5 coupon", "$4 off", "minus the $5", "a $4-off voucher", "a $10 discount"
                rate        "$20 per month", "$3 each", "each pen costs $3", "at $4.50", "$25/month"
                component   "the $85 registration fee", "the tax is $3"
                operand     a number inside arithmetic: "9 × $25", "$24 - $5", "$225 + $40"
                supporting  anything in parentheses: "She pays $32 ($10 + $22)."
                ruled out   "not $30", "rather than $30", "$30 is wrong"
                quantity    a number with a unit noun: "9 months", "12 notebooks", "3 pens"
                percent     "10%", "15 percent"
                identifier  a number named as an id: "membership number is 265", "Reference number: 72", "#265"
              A number without a currency mark is only an amount when a conclusion cue introduces it
              directly ("the answer is 265"), so counts, periods and ids are never read as money.

Then, sentence by sentence:
  - a range ("between $20 and $30", "$20 to $30") or alternatives ("$30 or $35") leave the claim unresolved;
  - inside one sentence, an amount followed by further arithmetic ("That is $24, minus the $5 coupon gives
    $19") is intermediate: the later result replaces it;
  - each sentence keeps its strongest remaining amount; two different amounts of equal strength are a conflict.

Across the draft:
  - an explicit correction ("Actually, the corrected total is $35", "Final answer: $35") replaces everything
    before it;
  - a later sentence that continues the arithmetic ("After the coupon, ...", "So ...", "Plus the fee ...")
    replaces earlier amounts of no greater strength, and an amount that is later used as an operand,
    subtotal or discount was working, not the answer;
  - of what remains, final amounts decide; only if there are none, weak amounts; only if there are none,
    bare amounts. More than one different value at the deciding level is a contradiction: unresolved;
  - a claim stated approximately ("about $265") or tentatively ("I think the total is $265") is unresolved:
    the calculator result is exact.

This is a small set of word lists about roles (final / subtotal / discount / rate / component / id), not
per-question patterns. It is conservative: when the roles do not single out one final amount, the draft
is not released on the strength of the calculator.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

# ---- text normalisation --------------------------------------------------------------------------------------
# LaTeX money and answer markup models use: "\$265", "\(265\)", "\boxed{265}", "\text{total}", "9 \times 25".
_LATEX = [
    (re.compile(r"\\boxed\{([^{}]*)\}"), r" final answer: \1"),
    (re.compile(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\\$"), "$"),
    (re.compile(r"\\(?:times|cdot)"), "×"),
    (re.compile(r"\\div"), "÷"),
    (re.compile(r"\\[()\[\]]|\\[,;!]"), " "),
]
RE_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def normalise(text: str) -> str:
    for rx, sub in _LATEX:
        text = rx.sub(sub, text)
    return re.sub(r"[ \t]+", " ", text).strip()


def to_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


# ---- numbers and their roles ---------------------------------------------------------------------------------
RE_MENTION = re.compile(
    r"(?<![\w.$])(?P<cur>US\$|\$|USD\s?)?\s?(?P<n>\d(?:[\d,]*\d)?(?:\.\d+)?)(?![\d])"
    r"(?P<pct>\s?%|\s+percent\b)?", re.I)
RE_MONEY_WORD_AFTER = re.compile(r"^\s*(?:dollars?|usd|bucks)\b", re.I)
RE_UNIT_AFTER = re.compile(r"^\s*-?\s*([a-z]+)", re.I)

FINAL = frozenset("""total totals totaling totalling altogether overall due owe owes owed owing pay pays paid paying
payable final answer grand net sale discounted reduced change gives give leaves leaving left comes spend spends spent
bill receives receive result resulting brings bringing balance outstanding leftover""".split())
# "after paying $50", "already paid $50", "having spent $50": a payment made earlier, not the amount asked for.
PAY_VERBS = frozenset("pay pays paid paying spend spends spent".split())
EARLIER = frozenset("after already having once previously earlier".split())
SUBTOTAL = frozenset("""subtotal original originally regular regularly list full before pre initial initially
undiscounted without usual usually normally marked sticker gross""".split())
DISCOUNT = frozenset("""discount discounts coupon coupons voucher vouchers rebate off saving savings save saves saved
minus less deduct deducted deducting subtract subtracted subtracting reduction markdown""".split())
RATE = frozenset("each per apiece monthly weekly yearly annual annually daily hourly unit every at".split())
COMPONENT = frozenset("""fee fees deposit setup registration joining tax taxes tip shipping delivery installation
surcharge""".split())
OPERAND = frozenset("plus add adding added times multiplied multiply divided".split())
GENERIC = frozenset("""is are was were be been equals equal cost costs price prices amount amounts charge charges sum
value would will = ≈ : that's it's""".split())
LINKS = frozenset("is are was were be been equals equal would will = ≈ : cost costs that's it's comes to".split())
IDENTIFIER = frozenset("""number no id code reference ref order invoice account membership member confirmation receipt
serial pin zip room seat transaction booking tracking phone customer""".split())
# Words that can follow a number without making it a count of something ("265 in total", "$19 after ...").
FUNCTION_WORDS = frozenset("""a an the and or but so then for in on at to of is are was were be been by with without
per each apiece total altogether overall after before off if when which that this since because as plus minus less
times including includes include excluding from into over under than more not only exactly just now here there it
you he she they we i would will should could can dollars dollar usd bucks cents""".split())
TIME_UNITS = frozenset("""second seconds minute minutes hour hours day days week weeks month months year years
semester semesters term terms quarter quarters""".split())

RE_OPERATOR_BEFORE = re.compile(r"(?:^|[\s\d)])(?:[×*+÷/−]|-|x)\s*$")
RE_OPERATOR_AFTER = re.compile(r"^\s*(?:[×*+÷/−]|-|x|times\b|plus\b|minus\b)\s*(?=[$\d(])", re.I)
RE_RATE_AFTER = re.compile(r"^\s*(?:/\s*[a-z]|per\b|each\b|apiece\b|a\s+(?:month|week|year|day|piece|head|person|unit)\b|"
                           r"an?\s+hour\b|every\b|monthly\b|weekly\b|yearly\b|annually\b)", re.I)
RE_DISCOUNT_AFTER = re.compile(r"^\s*(?:-?\s*off\b|discount\b|coupon\b|voucher\b|rebate\b|savings?\b|reduction\b)", re.I)
RE_SUBTOTAL_AFTER = re.compile(r"^\s*(?:before\b|pre-|without\s+the\b)", re.I)
RE_FINAL_AFTER = re.compile(r"^\s*(?:after\s+(?:the\s+|a\s+|applying\s+(?:the\s+|a\s+)?)?(?:\$?\d[\d,.]*\s+)?"
                            r"(?:-?off\s+)?(?:discount|coupon|voucher|rebate|reduction|savings?)|in\s+total\b|in\s+all\b|"
                            r"total\b|altogether\b|overall\b)", re.I)
RE_RULED_OUT_BEFORE = re.compile(r"\b(?:not|isn't|wasn't|never|rather\s+than|instead\s+of|no\s+longer)\s*$", re.I)
RE_RULED_OUT_AFTER = re.compile(r"^\s*(?:is|was|would\s+be)\s+(?:wrong|incorrect|not\s+(?:right|correct))\b", re.I)
RE_ID_BEFORE = re.compile(r"#\s*$")
# A conclusion cue directly before an unmarked number ("the answer is 265", "total: 265", "= 265").
RE_BARE_CUE = re.compile(r"(?:\b(?:total|answer|is|are|was|were|be|equals?|comes\s+to|pays?|paid|owes?|due|gives|leaves|"
                         r"costs?|spends?|spent)\b|[=:≈])\s*(?:of|is|would\s+be|will\s+be|:)?\s*$", re.I)
RE_APPROX_BEFORE = re.compile(r"(?:\b(?:about|approximately|approx|roughly|around|nearly|almost|close\s+to|estimated?|"
                              r"under|over|at\s+least|at\s+most|up\s+to)|~)\s*$", re.I)
RE_APPROX_AFTER = re.compile(r"^\s*(?:or\s+so|give\s+or\s+take|ish)\b", re.I)
RE_TENTATIVE = re.compile(r"\b(?:not\s+(?:sure|certain|confident)|unsure|uncertain|i\s+think|i\s+guess|i\s+believe|"
                          r"probably|possibly|maybe|perhaps|might\s+be|could\s+be)\b", re.I)
# An explicit correction or answer marker: everything before it is superseded.
RE_CORRECTION = re.compile(r"\b(?:actually|correction|corrected|correcting|i\s+meant|rather|revised?|revising|"
                           r"on\s+second\s+thought|wait|oops|let\s+me\s+correct|recalculat\w*|re-?check\w*|"
                           r"should\s+(?:actually\s+)?be|final\s+answer)\b", re.I)
# Arithmetic that turns an earlier amount into a later one ("$24, minus the $5 coupon gives $19").
RE_ARITHMETIC_LINK = re.compile(r"[=+×*−÷]|(?<![\w-])-(?=\s*\$?\d)|\b(?:minus|plus|less|subtract\w*|add\w*|deduct\w*|"
                                r"taking|apply\w*|gives|leaves|leaving|makes|making|comes\s+to|brings|bringing|"
                                r"for\s+a\s+total)\b", re.I)
# Weaker continuation words: they replace an earlier amount only with an amount at least as strong.
RE_CONTINUATION = re.compile(r"\b(?:so|therefore|thus|hence|then|overall|altogether|in\s+(?:total|all)|after|with|"
                             r"which\s+is|that\s+is)\b", re.I)
RE_ALTERNATIVE_LINK = re.compile(r"^\s*,?\s*or\s+(?:maybe\s+|perhaps\s+|possibly\s+)?$", re.I)
RE_RANGE_LINK = re.compile(r"^\s*(?:and|to|–|—|-)\s*$", re.I)
RE_RANGE_OPEN = re.compile(r"\b(?:between|from)\s*$", re.I)
RE_REVISION_OPEN = re.compile(r"\b(?:drops?|dropped|falls?|fell|goes|went|comes\s+down|reduc\w*|chang\w*|revis\w*|"
                              r"lower\w*|cut)\s+(?:\w+\s+)?from\s*$", re.I)

CANDIDATE_ROLES = ("final", "weak", "bare")
STRENGTH = {"final": 2, "weak": 1, "bare": 0}
WORKING_ROLES = ("operand", "subtotal", "discount", "component")
WINDOW = 6  # how many words before a number are read for its role


@dataclass
class Mention:
    value: Decimal
    start: int
    end: int
    money: bool
    role: str = "other"
    unit: str = ""
    approx: bool = False
    flag: str = ""   # "range" | "alternative" when linked to a neighbour
    intermediate: bool = False

    @property
    def candidate(self) -> bool:
        return self.role in CANDIDATE_ROLES and not self.intermediate

    @property
    def strength(self) -> int:
        return STRENGTH.get(self.role, -1)


def _words_before(window: str) -> list[str]:
    """The last WINDOW words of the clause before a number, nearest first."""
    clause = re.split(r"[,;()]|\bbut\b", window)[-1].lower()
    return re.findall(r"[a-z]+'?[a-z]*|[=≈:#]", clause)[::-1][:WINDOW + 4]


def _role_of(word: str, direct: bool) -> str:
    for role, vocab in (("final", FINAL), ("subtotal", SUBTOTAL), ("discount", DISCOUNT), ("rate", RATE),
                        ("component", COMPONENT), ("operand", OPERAND)):
        if word in vocab and (direct or word != "at"):  # "12 notebooks at $4.50", not "the total at checkout is"
            return role
    return ""


# When a link ("is", "=", ":") stands before the amount, the amount is what the subject phrase names. A
# qualifier outranks the noun it qualifies: "the original total" is a subtotal, "the total fee" a final amount,
# "the price per month" a rate.
NP_PRIORITY = ("subtotal", "discount", "rate", "final", "component", "operand")
RE_AFTER_REDUCTION = frozenset("after with applying including".split())


def _role_from_words(words: list[str]) -> tuple[str, bool]:
    """(role, saw a generic link) from the words before a number, nearest first.

    Direct ("Sam pays $19", "minus the $5", "gives $19"): the nearest telling word decides.
    Linked ("the total standard fee for three semesters is $4,350", "the original charge was $65"): every role
    word of the subject phrase is read and the highest in NP_PRIORITY decides; "after the discount", "with the
    coupon" describe the amount left after a reduction, so they count as final."""
    links = 0
    while links < len(words) and words[links] in LINKS:
        links += 1
    if not links:
        for i, w in enumerate(words):
            if w in LINKS:
                break
            if role := _role_of(w, direct=True):
                if w in PAY_VERBS and any(x in EARLIER for x in words[i + 1:i + 3]):
                    return "component", False  # "after paying $50 upfront": an earlier payment, not the answer
                return role, False
        return "", False
    subject = words[links:links + WINDOW + 2]
    found = set()
    for i, w in enumerate(subject):
        role = _role_of(w, direct=False)
        if role == "discount" and any(x in RE_AFTER_REDUCTION for x in subject[i + 1:i + 3]):
            role = "final"  # "after the discount the price is $72"
        if role:
            found.add(role)
    return next((r for r in NP_PRIORITY if r in found), ""), True


def _classify(sentence: str, m: Mention, before: str, after: str) -> None:
    """Give one number its role, from its own unit and the words around it (never from any expected value)."""
    if sentence[:m.start].count("(") > sentence[:m.start].count(")"):
        m.role = "supporting"
        return
    m.approx = bool(RE_APPROX_BEFORE.search(before) or RE_APPROX_AFTER.match(after))
    if RE_RULED_OUT_BEFORE.search(before) or RE_RULED_OUT_AFTER.match(after):
        m.role = "ruled_out"
        return
    words = _words_before(before)
    if not m.money:
        if m.unit == "%":
            m.role = "percent"
            return
        if m.unit:
            m.role = "period" if m.unit in TIME_UNITS else "quantity"
            return
        if RE_ID_BEFORE.search(before) or any(w in IDENTIFIER for w in words[:3]):
            m.role = "identifier"
            return
        if not RE_BARE_CUE.search(before) or RE_OPERATOR_AFTER.match(after):
            m.role = "operand" if (RE_OPERATOR_AFTER.match(after) or RE_OPERATOR_BEFORE.search(before)) else "other"
            return
    if RE_OPERATOR_BEFORE.search(before) or RE_OPERATOR_AFTER.match(after):
        m.role = "operand"
        return
    if RE_RATE_AFTER.match(after):
        m.role = "rate"
        return
    if RE_DISCOUNT_AFTER.match(after):
        m.role = "discount"
        return
    if RE_SUBTOTAL_AFTER.match(after):
        m.role = "subtotal"
        return
    if RE_FINAL_AFTER.match(after):
        m.role = "final"
        return
    role, generic = _role_from_words(words)
    m.role = role or ("weak" if generic or before.rstrip().endswith(("=", "≈", ":")) else "bare")


def _mentions(sentence: str) -> list[Mention]:
    found: list[Mention] = []
    for rm in RE_MENTION.finditer(sentence):
        value = to_decimal(rm.group("n"))
        if value is None:
            continue
        after_text = sentence[rm.end():]
        money = bool(rm.group("cur")) or bool(RE_MONEY_WORD_AFTER.match(after_text))
        unit = "%" if rm.group("pct") else ""
        if not money and not unit and (u := RE_UNIT_AFTER.match(after_text)):
            word = u.group(1).lower()
            unit = word if word not in FUNCTION_WORDS and word not in FINAL and word not in DISCOUNT else ""
            if word == "cents":
                money, value, unit = True, value / 100, ""
        found.append(Mention(value, rm.start(), rm.end(), money, unit=unit))
    # Roles: the window before a number reaches back to the previous money amount (counts and ids do not cut it).
    prev_end = 0
    for i, m in enumerate(found):
        nxt = next((n.start for n in found[i + 1:]), len(sentence))
        _classify(sentence, m, sentence[prev_end:m.start], sentence[m.end:nxt])
        if m.money or m.role in CANDIDATE_ROLES:
            prev_end = m.end
    return found


def _link(sentence: str, ms: list[Mention]) -> None:
    """Ranges, alternatives and arithmetic chains between the amounts of one sentence."""
    amounts = [m for m in ms if m.money or m.role in CANDIDATE_ROLES + WORKING_ROLES]
    for a, b in zip(amounts, amounts[1:]):
        between = sentence[a.end:b.start]
        if RE_ALTERNATIVE_LINK.match(between) and a.value != b.value:
            a.flag = b.flag = "alternative"
        elif RE_RANGE_LINK.match(between) and a.value != b.value and (
                RE_RANGE_OPEN.search(sentence[:a.start]) or between.strip() in ("to", "–", "—", "-")):
            if RE_REVISION_OPEN.search(sentence[:a.start]):  # "the price drops from $24 to $19": a revision
                a.role, b.role = "subtotal", "final"
            else:
                a.flag = b.flag = "range"
    cands = [m for m in ms if m.role in CANDIDATE_ROLES]
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            between = sentence[a.end:b.start]
            if RE_ARITHMETIC_LINK.search(between) or (RE_CONTINUATION.search(between) and b.strength >= a.strength):
                a.intermediate = True
                break


@dataclass
class _Claim:
    value: Decimal
    strength: int
    sentence: int
    correction: bool
    arithmetic: bool     # its sentence continues earlier arithmetic before it ("Plus the fee, ...")
    continuation: bool   # weaker continuation word before it ("So ...", "After the coupon ...")
    approx: bool
    tentative: bool


def money_conclusion(text: str) -> tuple[Decimal | None, str]:
    """The amount a draft claims as its final answer, or (None, why it cannot be identified reliably).
    `text` is the draft with markdown and citation markers already removed; the calculator's value is never
    an input."""
    sentences = [s for s in RE_SENTENCE_END.split(normalise(text)) if s.strip()]
    claims: list[_Claim | str] = []      # per sentence: a claim, or why the sentence leaves it unresolved
    working: list[tuple[int, Decimal]] = []  # (sentence, value) used later as operand / subtotal / discount
    lone: list[Decimal] = []
    for si, s in enumerate(sentences):
        ms = _mentions(s)
        _link(s, ms)
        working += [(si, m.value) for m in ms if m.role in WORKING_ROLES]
        lone += [m.value for m in ms if m.role in CANDIDATE_ROLES + ("other",)]
        cands = [m for m in ms if m.candidate]
        if any(m.flag == "alternative" for m in cands):
            vals = sorted({m.value for m in cands if m.flag == "alternative"})
            claims.append(f"the final amount is given as alternatives ({' or '.join(map(str, vals))})")
            continue
        if any(m.flag == "range" for m in cands):
            vals = sorted({m.value for m in cands if m.flag == "range"})
            claims.append(f"the final amount is given as a range ({vals[0]} to {vals[-1]})")
            continue
        if not cands:
            continue
        top = max(m.strength for m in cands)
        best = [m for m in cands if m.strength == top]
        if len({m.value for m in best}) > 1:
            claims.append("one sentence states different amounts ("
                          + ", ".join(sorted({str(m.value) for m in best})) + ") with no arithmetic linking them")
            continue
        m = best[-1]
        prefix = s[:m.start]
        claims.append(_Claim(m.value, top, si, bool(RE_CORRECTION.search(prefix)),
                             bool(RE_ARITHMETIC_LINK.search(prefix)), bool(RE_CONTINUATION.search(prefix)),
                             m.approx, bool(RE_TENTATIVE.search(s))))
    # An explicit correction replaces everything before it.
    last_fix = max((i for i, c in enumerate(claims) if isinstance(c, _Claim) and c.correction), default=0)
    live = claims[last_fix:]
    # A later sentence that continues the arithmetic replaces earlier amounts (and earlier unresolved ones).
    kept: list[_Claim | str] = []
    for c in live:
        if isinstance(c, _Claim) and (c.arithmetic or c.continuation):
            kept = [k for k in kept if isinstance(k, _Claim) and not c.arithmetic and k.strength > c.strength]
        kept.append(c)
    # An amount used later as an operand, subtotal, discount or component was working, not the answer.
    kept = [k for k in kept if not (isinstance(k, _Claim)
                                    and any(si > k.sentence and v == k.value for si, v in working))]
    problems = [k for k in kept if isinstance(k, str)]
    if problems:
        return None, problems[-1]
    found = [k for k in kept if isinstance(k, _Claim)]
    if not found:
        values = set(lone)
        if len(values) == 1:  # the draft states a single amount and nothing else ("$265.", "265")
            return values.pop(), "the draft states one amount"
        return None, "the draft states no final amount" if not values else \
            "the draft states several amounts and none is marked as the final one"
    top = max(c.strength for c in found)
    deciding = [c for c in found if c.strength == top]
    values = sorted({c.value for c in deciding})
    if len(values) > 1:
        return None, f"the draft gives contradictory final amounts ({', '.join(map(str, values))})"
    claim = deciding[-1]
    if claim.approx:
        return None, f"the final amount {claim.value} is stated approximately"
    if claim.tentative:
        return None, f"the final amount {claim.value} is stated tentatively"
    level = {2: "final amount", 1: "amount stated after a generic link", 0: "the only amount stated"}[top]
    return claim.value, f"{level}{', after an explicit correction' if claim.correction else ''}"
