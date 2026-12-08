"""Offline calculator tool for the executor.

    from neuroroute.tools.calculator import calculate
    trace = execute(gw, query, plan, retriever=..., tools={"calculator": calculate})

calculate(query, passages) -> ToolResult, deterministic, no eval/exec/shell:

  ok              one explicit expression was evaluated
  not_applicable  nothing to compute (e.g. "rooms under $50", "open 24/7")
  error           a calculation was asked for but can't be done
                  (division by zero, malformed expression)

Grammar (restricted recursive-descent parser, Decimal arithmetic):
    expr   := term (('+' | '-') term)*
    term   := factor (('*' | '/' | '×' | '÷') factor)*
    factor := ('-' | '+') factor | '(' expr ')' | NUMBER
    NUMBER := digits with optional decimals; thousands commas allowed (2,000)
Not supported: powers, functions, percentages, units, variables, words
("six times seven"), more than one expression per request.

Whole-input rule: after a math cue ("calculate", "what is", ...) the whole
clause is the payload and the grammar must consume all of it, so "Calculate
1e3 + 4." is an error, never "3 + 4". Without a cue, a numeric stretch glued to
characters the grammar can't read is also an error, not a fragment to evaluate.

Range counting (see range_count): "how many integers from A to B inclusive are divisible by
X [or Y] [but not by Z]" or "... contain the digit D"; the whole request must parse, the range is
bounded, and the result reads "count = N (...)".

Display: exact results print exactly ("0.10 + 0.20 = 0.30"); results with more
than DISPLAY_PLACES decimals (repeating decimals) are rounded half-even and
shown with "≈" ("24 ÷ 7 ≈ 3.4285714286").
"""
from __future__ import annotations

import re
import unicodedata
from decimal import ROUND_HALF_EVEN, Decimal, DivisionByZero, InvalidOperation, localcontext

from neuroroute.estimator import RE_DATE_TIME
from neuroroute.schemas import Passage, ToolResult

DISPLAY_PLACES = 10
PRECISION = 34  # significant digits used while computing

# Maximal stretch of expression characters. "^" and "%" are included so they
# stay attached to the expression and get rejected, instead of silently
# splitting "2^3 + 4" into a valid-looking "3 + 4".
_RUN = re.compile(r"[\d.,+\-*/×÷()^%\s]+")
_TOKEN = re.compile(r"\s*(?:(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)|(?P<op>[-+*/×÷()^%]))")
_DISPLAY_OP = {"*": "×", "/": "÷", "×": "×", "÷": "÷", "+": "+", "-": "-"}
# Recognised but deliberately unsupported; any occurrence fails the whole expression.
UNSUPPORTED = {"^": "powers", "%": "percentages"}


class CalcError(ValueError):
    pass


# ---- parsing --------------------------------------------------------------------

def tokenize(expr: str) -> list[str]:
    tokens, pos, expr = [], 0, expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            chunk = re.match(r"\S+", expr[pos:].lstrip()).group()
            raise CalcError(
                f"unsupported input {chunk!r}: only numbers, + - * / × ÷ and parentheses are supported"
            )
        tokens.append(m.group("num") or m.group("op"))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]):
        self.t, self.i = tokens, 0

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self) -> str:
        tok = self.peek()
        if tok is None:
            raise CalcError("expression ends too early")
        self.i += 1
        return tok

    def parse(self) -> Decimal:
        value = self.expr()
        if self.peek() is not None:
            raise CalcError(f"unexpected {self.peek()!r}")
        return value

    def expr(self) -> Decimal:
        value = self.term()
        while self.peek() in ("+", "-"):
            value = value + self.term() if self.take() == "+" else value - self.term()
        return value

    def term(self) -> Decimal:
        value = self.factor()
        while self.peek() in ("*", "/", "×", "÷"):
            op, rhs = self.take(), self.factor()
            if op in ("/", "÷"):
                if rhs == 0:
                    raise CalcError("division by zero")
                value = value / rhs
            else:
                value = value * rhs
        return value

    def factor(self) -> Decimal:
        tok = self.take()
        if tok in ("-", "+"):
            v = self.factor()
            return -v if tok == "-" else v
        if tok == "(":
            v = self.expr()
            if self.take() != ")":
                raise CalcError("missing ')'")
            return v
        if tok[0].isdigit() or tok[0] == ".":
            return Decimal(tok.replace(",", ""))
        raise CalcError(f"unexpected {tok!r}")


def evaluate(expr: str) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        try:
            return _Parser(tokenize(expr)).parse()
        except (InvalidOperation, DivisionByZero) as e:
            raise CalcError(f"invalid arithmetic: {e}") from e


def fmt_number(d: Decimal) -> tuple[str, bool]:
    """(text, exact). Rounds to DISPLAY_PLACES when there are more decimals."""
    exact = d.as_tuple().exponent >= -DISPLAY_PLACES
    if not exact:
        d = d.quantize(Decimal(1).scaleb(-DISPLAY_PLACES), rounding=ROUND_HALF_EVEN).normalize()
    text = format(d, "f")
    return ("0" if text in ("-0", "") else text), exact


def render(tokens: list[str]) -> str:
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i else None
        binary = tok in _DISPLAY_OP and prev is not None and (prev[0].isdigit() or prev[0] == "." or prev == ")")
        if binary:
            out.append(f" {_DISPLAY_OP[tok]} ")
        else:
            out.append(tok)
    return "".join(out)


# ---- finding the expression in a question ------------------------------------------

def _has_binary_op(tokens: list[str]) -> bool:
    """An operator right after a number or ')'. "^" counts (2^3 is an attempt at
    arithmetic); a trailing "%" alone does not ("25% off" is not a calculation)."""
    return any(
        (tok in _DISPLAY_OP or tok == "^") and i
        and (tokens[i - 1][0].isdigit() or tokens[i - 1] == ")" or tokens[i - 1][0] == ".")
        for i, tok in enumerate(tokens)
    )


def _is_range(span: str) -> bool:
    """'9-5' style: every operator is a hyphen glued to digits on both sides."""
    ops = re.findall(r"[+*/×÷]|\s-|-\s", span)
    return not ops and re.search(r"\d-\d", span) is not None


# Math cues. After a cue, the WHOLE clause is the payload and the grammar must
# consume all of it; nothing is salvaged from a payload with unknown input.
# Strong cues ("calculate") always mean math; "what is" only when the payload
# contains an operator ("what is 5G?" is a fact question, not a calculation).
_STRONG_CUE = r"calculate|compute|evaluate|solve|work out|simplify"
RE_CUE = re.compile(rf"\b(?:(?P<strong>{_STRONG_CUE})|what is|what's|whats)\s+(?=[-+(.\d])", re.I)
# A payload ends at the end of its clause: "?", ";", ", ", a sentence-ending
# ".", or a joining word ("18 × 7, and is that more than 120?").
RE_PAYLOAD_END = re.compile(r"[?;]|,\s|\.(?=\s|$)|\s(?:and|or|but|then|which|if|so)\b", re.I)
# A payload that starts with a date or clock time is not arithmetic.
RE_DATE_START = re.compile(
    r"(?:\d{1,2}([/.-])\d{1,2}\1\d{2,4}|\d{4}([/.-])\d{1,2}\2\d{1,2}|\d{1,2}:\d{2}|\d{1,2}\s*[ap]\.?m\b)(?!\d)", re.I
)
# Outside a cue: a numeric stretch glued to these continues into syntax the
# grammar does not know ("1e3 + 4", "3 + 4x", "6!"), so it is not evaluated.
_GLUE = re.compile(r"[A-Za-z0-9_!^%#&=~@\\|<>\[\]{}`]")


def _cued_payloads(query: str) -> list[tuple[int, int, str]]:
    out = []
    for m in RE_CUE.finditer(query):
        start = m.end()
        end_m = RE_PAYLOAD_END.search(query, start)
        end = end_m.start() if end_m else len(query)
        payload = query[start:end].strip()
        if not payload or RE_DATE_START.match(payload):
            continue
        if not m.group("strong") and not re.search(r"[-+*/×÷^]", payload.lstrip("-+")):
            continue  # "what is 5G?", "what is -5?": not a calculation request
        out.append((m.start(), end, payload))
    return out


def _is_fragment(query: str, run: re.Match, span: str) -> bool:
    """True if this stretch is only part of a larger expression the grammar can't read."""
    before = query[run.start() - 1] if run.start() else ""
    after = query[run.end()] if run.end() < len(query) else ""
    lead = run.group()[:1]
    # ", 3/7" after a word: the comma is sentence punctuation (cleaned off the span), not glue
    glued = ((lead.strip() and lead not in ".," and _GLUE.match(before))
             or (run.group()[-1:].strip() and _GLUE.match(after)))
    dangling = re.match(r"[*/×÷^]|[-+]\s", span) or re.search(r"[-+*/×÷^]$", span)
    return bool(glued or dangling)


def find_expression(query: str) -> str | None:
    """The one explicit expression in the query, or None. Raises CalcError if
    several, or if an expression continues into unsupported syntax."""
    found: list[str] = []
    text = query
    for start, end, payload in _cued_payloads(query):
        found.append(payload)
        text = text[:start] + " " * (end - start) + text[end:]  # don't scan it twice
    # Loose scan elsewhere. Dates, clock times and "24/7" are blanked (same rule
    # as the estimator); "open 9-5" is a range, not subtraction.
    text = RE_DATE_TIME.sub(lambda m: " " * len(m.group()), text)
    # "$4-off voucher", "a 6-year-old", "3-bedroom": a hyphen joining a number to a word is part of an
    # ordinary hyphenated word, not subtraction. It is marked "#" (glue), so a real expression right
    # next to one ("3 + 5-year") is still rejected as unreadable instead of evaluated as "3 + 5".
    text = RE_COMPOUND.sub("#", text)
    glue_text = RE_COMPOUND.sub("#", query)
    for run in _RUN.finditer(text):
        span = _clean(run.group())
        if not re.search(r"\d", span) or _is_range(span):
            continue
        try:
            tokens = tokenize(span)
        except CalcError:
            tokens = None
        is_expr = (tokens is None and re.search(r"[-+*/×÷^]", span)) or (tokens and _has_binary_op(tokens))
        if is_expr and _is_fragment(glue_text, run, span):
            raise CalcError(f"expression {span!r} is part of input the calculator cannot read")
        if is_expr:
            found.append(span)
    if len(found) > 1:
        raise CalcError(f"more than one expression ({'; '.join(found)}); ask one at a time")
    return found[0] if found else None


RE_COMPOUND = re.compile(r"(?<=\d)-(?=[A-Za-z]{2,})")


def _clean(span: str) -> str:
    # trailing and leading sentence punctuation: ", 4/9" is the expression "4/9"
    return span.strip().strip(".,").strip()


def arithmetic(expr: str) -> ToolResult:
    try:
        tokens = tokenize(expr)
        bad = [t for t in tokens if t in UNSUPPORTED]
        if bad:  # validate the whole expression first: never evaluate a fragment
            raise CalcError(f"unsupported operator '{bad[0]}' ({UNSUPPORTED[bad[0]]} are not supported)")
        value = evaluate(expr)
    except CalcError as e:
        return ToolResult(status="error", error_kind="malformed_expression", detail=f"cannot evaluate {expr!r}: {e}")
    text, exact = fmt_number(value)
    return ToolResult(status="ok", output=f"{render(tokens)} {'=' if exact else '≈'} {text}")


# ---- evidence-backed rate x count ------------------------------------------------------
#
# "total fee for three semesters" + a passage saying "$X per semester":
#   1. count + unit come from the question ("three semesters" -> 3, semester)
#   2. every "$X per <unit>" in the evidence is a candidate rate; its label is
#      the words of its own sentence, minus words in the passage title
#      (the title describes every rate in the passage, e.g. "Dorm Fees")
#   3. a candidate is chosen only by label words the question mentions and the
#      other candidates lack ("double" vs "single"); no match or a tie -> error
#      listing the options. Never "first number in the passage".

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_UNITS = r"semester|term|month|year|week|day|night"
RE_COUNT = re.compile(rf"\b(\d+|{'|'.join(_NUMBER_WORDS)})\s+({_UNITS})s?\b", re.I)
RE_MONEY_ASK = re.compile(r"\b(?:total|fees?|costs?|price|pay|charges?|rent|tuition|how much|spend)\b", re.I)
_AMOUNT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Words that name the money itself, not which item it is for.
_MONEY_WORDS = {"fee", "cost", "pric", "rate", "charg", "per"}


def _rate_pattern(unit: str) -> re.Pattern[str]:
    return re.compile(rf"\$\s?(?P<amt>{_AMOUNT})\s*(?:per|a|an|each|every|/)\s*{unit}s?\b", re.I)


def _money(d: Decimal) -> str:
    return f"${d:,.2f}" if d != d.to_integral_value() else f"${int(d):,}"


def _words(text: str) -> set[str]:
    from neuroroute.tools.retrieval import terms  # same normalisation as retrieval
    return {w for w in terms(text) if not w.isdigit()}  # amounts are not labels


def _candidates(passages: list[Passage], unit: str) -> list[dict]:
    rx, out = _rate_pattern(unit), []
    for p in passages:
        title, _, body = p.text.partition("\n\n")
        if not body:
            title, body = "", p.text
        title_words = _words(title)
        for sentence in _SENTENCE.split(body.strip()):
            for m in rx.finditer(sentence):
                label = _words(sentence) - title_words - _MONEY_WORDS - {unit}
                out.append({"amount": Decimal(m.group("amt").replace(",", "")),
                            "sentence": sentence.strip(), "label": label, "source": p.source,
                            "title_words": title_words})
    return out


# Question words that ask for the computation, not which item it is about.
_ASK_WORDS = {"total", "sum", "much", "many", "combined", "altogether", "overall"}


def _type_mismatch(query: str, c: dict, unit: str) -> tuple[list[str], list[str]] | None:
    """Words that show the rate is for a different type than the question asks.

    The question's item words (minus the passage title, money/ask words, the unit
    and counts) are compared with the rate sentence's label. If BOTH sides have
    words the other lacks ("standard double" vs "single"), they describe
    different items. One-sided differences are fine: an unspecific question
    ("total dorm fee") or extra context words in the question are not a conflict.
    """
    from neuroroute.tools.retrieval import stem

    noise = c["title_words"] | _MONEY_WORDS | {unit} | {stem(w) for w in _ASK_WORDS | set(_NUMBER_WORDS)}
    asked = _words(query) - noise
    only_q, only_rate = asked - c["label"], c["label"] - asked
    if only_q and only_rate:
        return _original(query, only_q), _original(c["sentence"], only_rate)
    return None


def _original(text: str, stems: set[str]) -> list[str]:
    """Map stemmed terms back to the words as written, in text order."""
    from neuroroute.tools.retrieval import stem

    seen: dict[str, str] = {}
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if stem(w) in stems and stem(w) not in seen:
            seen[stem(w)] = w
    return list(seen.values())


def rate_times_count(query: str, passages: list[Passage]) -> ToolResult | None:
    """None if the question is not a rate x count request."""
    counts = RE_COUNT.findall(query)
    if not counts or not RE_MONEY_ASK.search(query):
        return None
    if len({(n.lower(), u.lower()) for n, u in counts}) > 1:
        return ToolResult(status="error", error_kind="ambiguous", detail=f"several counts in the question ({', '.join(' '.join(c) for c in counts)}); cannot tell which to multiply",
                          clarification=f"The question mentions {', '.join(' '.join(c) for c in counts)}. Which one should the rate be multiplied by?")
    raw_n, unit = counts[0][0].lower(), counts[0][1].lower()
    n = int(raw_n) if raw_n.isdigit() else _NUMBER_WORDS[raw_n]
    if not passages:
        return ToolResult(status="error", error_kind="missing_evidence", detail=f"needs a per-{unit} rate from evidence, but no passages were retrieved")
    cands = _candidates(passages, unit)
    if not cands:
        sources = ", ".join(p.source for p in passages)
        return ToolResult(status="error", error_kind="missing_evidence", detail=f"no '$... per {unit}' rate found in evidence ({sources})")

    q = _words(query)
    shared = set.intersection(*(c["label"] for c in cands))
    scores = [len(q & (c["label"] - shared)) for c in cands]
    best = max(scores)
    chosen = [c for c, s in zip(cands, scores) if s == best]
    if len({c["amount"] for c in chosen}) > 1:
        options = "; ".join(f"{c['sentence']} [{c['source']}]" for c in chosen)
        if len({frozenset(c["label"]) for c in chosen}) == 1:
            why = "the evidence gives conflicting rates for the same item"
        else:
            why = (f"the evidence lists {len(chosen)} different per-{unit} rates and the question "
                   f"does not say which type it is asking about; specify the type")
        kind = "missing_evidence" if why.startswith("the evidence gives conflicting") else "ambiguous"
        return ToolResult(status="error", error_kind=kind, detail=f"cannot determine the per-{unit} rate: {why}. Options: {options}",
                          clarification="" if kind != "ambiguous" else
                          f"The sources list {len(chosen)} different per-{unit} rates. Which type do you mean? Options: "
                          + "; ".join(c["sentence"] for c in chosen))
    c = chosen[0]
    mismatch = _type_mismatch(query, c, unit)
    if mismatch:  # also applies when the evidence has a single rate
        asked, found = mismatch
        return ToolResult(
            status="error", error_kind="missing_evidence",
            detail=(f"no per-{unit} rate in the evidence for the requested type "
                    f"({' '.join(asked)}); the only matching rate is for a different type "
                    f"({' '.join(found)}): \"{c['sentence']}\" [{c['source']}]"),
        )
    total = c["amount"] * n
    plural = unit + ("s" if n != 1 else "")
    return ToolResult(
        status="ok",
        output=(f"{_money(c['amount'])} × {n} = {_money(total)} "
                f"({_money(c['amount'])} per {unit} × {n} {plural}; "
                f"rate from \"{c['sentence']}\" [source: {c['source']}])"),
    )


# ---- counting integers in an inclusive range ---------------------------------------------
#
# "How many integers from 20 to 59 inclusive are divisible by 3 or 5 but not by 7?"
# "How many integers from 40 to 89 inclusive contain the digit 4 at least once?"
#
# A request is recognised by estimator.is_range_count (a counting ask, a divisibility or digit
# word, and "from/between <number>"). Once recognised, the WHOLE request must parse: the ask,
# one "from A to B" / "between A and B" / "A through B" range, the word "inclusive", and exactly
# one supported condition. Anything left over (an extra condition, a preamble, a second range)
# is an error naming it, so a constraint can never silently drop out of the count.
#   divisibility: divisible by A [or (by) B] [but/and not (divisible) by C | excluding multiples of C]
#                 (also "multiples of A [or B]"); a number divisible by both A and B counts once
#   digit:        contain(s)/have/has/include(s) [the] digit D [at least once]; each integer counts
#                 once however many times D appears
# Bounds: whole-number endpoints 0 <= A <= B <= MAX_COUNT_VALUE; at most MAX_COUNT_RANGE integers
# (checked before anything is enumerated); divisors 1..MAX_COUNT_VALUE; D a single digit 0-9.
# Meaning is kept: "positive integers" narrows the interval to n >= 1 (and the explanation says so);
# only a sentence-ending "?" or "." is dropped, so "3!" or "3;" fails instead of becoming "3";
# decimal digits written in another script ("１") are read as 0-9 and the explanation notes it,
# while other numeric characters ("²") fail to parse. The range may also be written "A through B".

MAX_COUNT_RANGE = 1_000_000
MAX_COUNT_VALUE = 10**15
_INT = r"[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+"  # ASCII digits only: other digit characters are normalised first
RE_COUNT_RANGE = re.compile(
    rf"\b(?:from\s+(?P<a>{_INT})\s+(?:to|through)\s+(?P<b>{_INT})"
    rf"|between\s+(?P<a2>{_INT})\s+and\s+(?P<b2>{_INT}))(?![.,]?[0-9])"
    rf"|(?<![\w.,$-])(?P<a3>{_INT})\s+through\s+(?P<b3>{_INT})(?![.,]?[0-9])", re.I)
RE_INCLUSIVE = re.compile(r",?\s*\(?\b(?:both\s+)?inclusive(?:ly)?\b\)?,?", re.I)
_FILLER_START = re.compile(
    r"^(?:what(?:\s+is|'s)\s+)?(?:(?:that|which)\s+)?(?:(?:are|is)\s+(?:there\s+)?|there\s+are\s+)?")
_FILLER_END = re.compile(r"\s+(?:are\s+there|there\s+are|are|is|in\s+total|altogether)$")
RE_DIVISIBLE = re.compile(
    rf"(?:divisible\s+by|multiples?\s+of)\s+(?P<a>{_INT})"
    rf"(?:\s+or\s+(?:by\s+|of\s+)?(?P<b>{_INT}))?"
    rf"(?:\s+(?:but|and)\s+not\s+(?:divisible\s+by|by|multiples?\s+of)\s+(?P<c>{_INT})"
    rf"|\s+(?:excluding|except(?:\s+for)?)\s+multiples\s+of\s+(?P<c2>{_INT}))?")
RE_HAS_DIGIT = re.compile(
    r"(?:contains?|ha(?:ve|s)|includes?)\s+(?:the\s+)?digit\s+(?P<d>[0-9]+)(?:\s+at\s+least\s+once)?"
    r"(?:\s+in\s+(?:their|its)\s+(?:decimal\s+)?(?:representation|digits))?")
_COUNT_HELP = ("supported: 'divisible by A [or B] [but not by C]' or 'contain the digit D [at least once]' "
               "over 'from A to B inclusive'")


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _ascii_digits(text: str) -> tuple[str, bool]:
    """Decimal digit characters of any script (full-width '１', Arabic-Indic, ...) as ASCII 0-9.
    Other numeric characters (superscripts '²', fractions) are left alone, so they fail to parse."""
    out = "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() and not "0" <= ch <= "9" else ch for ch in text)
    return out, out != text


def _condition(residual: str) -> str:
    """The condition text left after the ask, the range and 'inclusive' are removed. Only a
    sentence-ending '?' or '.' is dropped; any other punctuation ('3!', '3;') stays and fails."""
    text = re.sub(r",(?![0-9])", " ", residual.lower())
    text = re.sub(r"\s*[?.]+\s*$", "", text)
    text = " ".join(text.split())
    text = _FILLER_START.sub("", text, count=1)
    return _FILLER_END.sub("", text).strip()


RE_COND_SYMBOL = re.compile(r"\d\s*!|[\^*/+=<>%]|\d\s*-\s*\d")


def range_count(query: str) -> ToolResult | None:
    """None if the question is not a range-counting request; otherwise ok or error."""
    from neuroroute.estimator import RE_RANGE_COUNT_ASK, is_range_count

    if not is_range_count(query):
        return None
    query, normalised = _ascii_digits(query)
    ranges = list(RE_COUNT_RANGE.finditer(query))
    if len(ranges) != 1:
        why = "no whole-number range 'from A to B'" if not ranges else "more than one range"
        return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: {why} in the question; {_COUNT_HELP}")
    rng = ranges[0]
    inclusive = bool(RE_INCLUSIVE.search(query))
    lo = _int(rng.group("a") or rng.group("a2") or rng.group("a3"))
    hi = _int(rng.group("b") or rng.group("b2") or rng.group("b3"))
    if hi > MAX_COUNT_VALUE:
        return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: endpoints above {MAX_COUNT_VALUE:,} are not supported")
    if lo > hi:
        return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: the range starts at {lo:,}, after its end {hi:,}")
    if hi - lo + 1 > MAX_COUNT_RANGE:  # checked before enumerating anything
        return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: the range has {hi - lo + 1:,} integers; "
                                                 f"at most {MAX_COUNT_RANGE:,} are supported")

    ask = RE_RANGE_COUNT_ASK.search(query)
    # "positive" narrows the interval to n >= 1; "non-negative"/"whole" add nothing (endpoints are >= 0)
    positive = (ask.group("qualifier") or "").lower() == "positive"
    first = max(lo, 1) if positive else lo
    size = max(0, hi - first + 1)
    if first == lo:
        noun = "positive integers" if positive else "integers"
        interval = f"{noun} from {lo:,} to {hi:,} inclusive, {size:,} checked"
    elif size:
        interval = f"positive integers in {lo:,} to {hi:,} inclusive, so {first:,} to {hi:,}, {size:,} checked"
    else:
        interval = f"positive integers in {lo:,} to {hi:,} inclusive: none, 0 checked"
    residual = query
    for s, e in sorted([ask.span(), rng.span()], reverse=True):
        residual = residual[:s] + " " + residual[e:]
    residual = RE_INCLUSIVE.sub(" ", residual)
    cond = _condition(residual)

    if m := RE_DIVISIBLE.fullmatch(cond):
        a, b = _int(m.group("a")), _int(m.group("b")) if m.group("b") else None
        c_text = m.group("c") or m.group("c2")
        c = _int(c_text) if c_text else None
        divisors = [d for d in (a, b, c) if d is not None]
        if any(d == 0 for d in divisors):
            return ToolResult(status="error", error_kind="unsupported_calculation", detail="cannot count: divisibility by 0 is undefined")
        if any(d > MAX_COUNT_VALUE for d in divisors):
            return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: divisors above {MAX_COUNT_VALUE:,} are not supported")
        def _meets(n: int) -> bool:
            return (n % a == 0 or (b is not None and n % b == 0)) and not (c is not None and n % c == 0)
        count = sum(1 for n in range(first, hi + 1) if _meets(n))
        rule = f"divisible by {a}" if b is None else f"divisible by {a} or by {b} (once if by both)"
        if c is not None:
            rule += f", and not divisible by {c}"
    elif m := RE_HAS_DIGIT.fullmatch(cond):
        if len(m.group("d")) != 1:
            return ToolResult(status="error", error_kind="unsupported_calculation", detail=f"cannot count: '{m.group('d')}' is not a single digit 0-9")
        d = m.group("d")
        def _meets(n: int) -> bool:
            return d in str(n)
        count = sum(1 for n in range(first, hi + 1) if _meets(n))
        rule = f"the digit {d} appears at least once in the decimal representation (each integer counts once)"
    else:
        shown = cond or "(no condition)"
        # A symbol inside the condition ("divisible by 3!", "by 2^3") is arithmetic the counter cannot read:
        # strict, like any malformed expression. A well-formed condition it does not handle ("and are odd")
        # is unsupported language: the model may answer, labelled as not calculator-verified.
        kind = "malformed_expression" if RE_COND_SYMBOL.search(cond) else "unsupported_calculation"
        return ToolResult(status="error", error_kind=kind, detail=f"cannot count: unsupported condition '{shown}'; {_COUNT_HELP}")
    note = "; digits in the question written in another script were read as 0-9" if normalised else ""
    if not inclusive:
        # "from 1 to 50" does not say whether 1 and 50 count. That only matters if an endpoint itself
        # meets the condition; otherwise both readings give the same count, which is then reported.
        hits = [e for e in sorted({first, hi}) if e >= first and _meets(e)]
        if hits:
            return ToolResult(status="error", error_kind="ambiguous", detail=(
                f"the range does not say whether its endpoints count, and {' and '.join(f'{e:,}' for e in hits)} "
                f"{'meets' if len(hits) == 1 else 'meet'} the condition: inclusive and exclusive counts differ"),
                clarification=f"Should the endpoints {lo:,} and {hi:,} be included in the count?")
        note += "; the range does not say 'inclusive', but neither endpoint meets the condition, so the count is the same either way"
    return ToolResult(status="ok", output=f"count = {count:,} ({interval}; counted if {rule}{note})")


# ---- public handler ------------------------------------------------------------------

# A rate written in the question itself ("$25 per month", "5% per year", "compounded annually"): such a
# question never needs a rate from evidence, so it is not sent to rate_times_count.
RE_OWN_RATE = re.compile(rf"(?:\$\s?(?:{_AMOUNT})|(?:{_AMOUNT})\s?(?:%|percent))\s*(?:per|a|an|each|every|/)\s*(?:{_UNITS})\b"
                         rf"|\bcompound(?:ed|ing)?\b|(?:{_AMOUNT})\s?(?:%|percent)\s+(?:annual|yearly|monthly)"
                         rf"|(?:{_AMOUNT})\s?(?:%|percent)\s+(?:[a-z]+\s+){{1,2}}(?:per|a|an|each|every)\s+(?:{_UNITS})\b", re.I)


# ---- opt-in word operators (plan args word_operators=True: NR_COMPLETION_POLICY=deterministic only) -------------
#
# The WHOLE question must be one cue plus one spoken arithmetic expression, e.g. "What is 125 times 8?",
# "Calculate 15% of 80", "What is 12 squared?". Anything else (extra words, units, a second clause) is not read
# here, so the default calculator behaviour is unchanged and nothing is guessed from a fragment.
_W_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
RE_WORD_QUESTION = re.compile(r"^\s*(?:what\s+is|what's|whats|how\s+much\s+is|calculate|compute|evaluate|work\s+out)\s+"
                              r"(?P<body>.+?)\s*[?.!]?\s*$", re.I)
WORD_OPERATORS = (("multiplied by", "*"), ("times", "*"), ("divided by", "/"), ("plus", "+"), ("minus", "-"))
RE_PERCENT_OF = re.compile(rf"^(?P<p>{_W_NUM})\s*(?:%|percent)\s+of\s+(?P<n>{_W_NUM})$", re.I)
RE_POWER_WORD = re.compile(rf"^(?P<n>{_W_NUM})\s+(?P<w>squared|cubed)$", re.I)


def word_expression(query: str) -> ToolResult | None:
    """A whole question that is one spoken arithmetic expression, evaluated exactly; None otherwise."""
    m = RE_WORD_QUESTION.match(query)
    if not m:
        return None
    body = re.sub(r"\s+", " ", m.group("body").strip())
    if (pm := RE_PERCENT_OF.match(body)):
        p_, n_ = pm.group("p"), pm.group("n")
        value = evaluate(f"{p_} * {n_} / 100")
        text, exact = fmt_number(value)
        return ToolResult(status="ok", output=f"{p_}% of {n_} {'=' if exact else '≈'} {text}")
    if (wm := RE_POWER_WORD.match(body)):
        n_ = wm.group("n")
        k = 2 if wm.group("w").lower() == "squared" else 3
        return arithmetic(" * ".join([n_] * k))
    expr, used = body, False
    for word, op in WORD_OPERATORS:
        expr, n = re.subn(rf"(?<=[\d)\s]){word}(?=[\s(\d])", f" {op} ", expr, flags=re.I)
        used = used or n > 0
    if not used or not re.fullmatch(r"[\d.,+\-*/()\s]+", expr):
        return None  # no spoken operator, or words the grammar cannot read: not handled here
    return arithmetic(re.sub(r"\s+", " ", expr).strip())


def calculate(query: str, passages: list[Passage], word_operators: bool = False) -> ToolResult:
    """Order: range counting, one explicit expression, a money word problem stated in the question, then a
    rate x count whose rate must come from evidence. Errors carry an error_kind (see ToolResult).
    word_operators=True (deterministic completion only) first reads a whole question that is one spoken
    expression ("What is 125 times 8?"); the default is unchanged."""
    from neuroroute.tools.word_problems import word_problem

    if word_operators and (spoken := word_expression(query)) is not None:
        return spoken
    counted = range_count(query)  # question text only; passages are not used
    if counted is not None:
        return counted
    try:
        expr = find_expression(query)
    except CalcError as e:
        several = str(e).startswith("more than one expression")
        return ToolResult(status="error", detail=str(e),
                          error_kind="unsupported_calculation" if several else "malformed_expression")
    if expr is not None:
        return arithmetic(expr)
    solved = word_problem(query)
    if solved is not None:
        return solved
    if RE_OWN_RATE.search(query):
        return ToolResult(status="error", error_kind="unsupported_calculation", detail=(
            "unsupported calculation: the question states its own rate, but this kind of calculation (for "
            "example growth or interest) is not computed by the calculator; the calculator did not compute a result"))
    result = rate_times_count(query, passages)
    if result is not None:
        return result
    return ToolResult(status="not_applicable", detail="no explicit arithmetic or rate × count request")
