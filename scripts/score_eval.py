"""Benchmark scorer: judge a released final answer against a frozen key.

    from score_eval import score_answer
    result = score_answer(row, answer=trace_answer, released=trace_status == "complete")
    result.correct, result.answered, result.status, result.reason, result.extracted

    py scripts/score_eval.py                      # run the frozen dev acceptance examples
    py scripts/score_eval.py --row dev-units-2 --reply "450 meters"

Sits OUTSIDE the inference path and is shared by every pipeline (adaptive
NeuroRoute and the always-large baseline). It sees only the dataset row and
the final answer text plus whether it was released. It never sees model
confidence, traces or which pipeline produced the answer, and it never imports
neuroroute (in particular not the production confidence checker).

Unanswered: released=False (withheld draft, failed, budget-exhausted request),
None, or blank -> answered=False, correct=False, even if a draft held the right
value. Runners keep these rows in the accuracy denominator.

Numbers (README "Scoring contract"): find the quantity the reply presents as
its answer, then compare value (Decimal, row tolerance inclusive) and unit.
  1. Use the last sentence that states a number. A parenthetical aside that ends the
     reply in its own sentence is skipped only with evidence that it supports the
     answer stated before it: a check label ("(Check: ...)", "(Breakdown: ...)"), or
     arithmetic that uses the stated value as an operand and concludes about a different
     quantity (not a value in the requested unit or counted noun). For a plain-number
     question the aside must itself be a check: a check label or phrase ("Check:",
     "Dividing back,") directly followed by arithmetic and no further number. Otherwise
     it is read, so an explicit replacement is scored.
  2. Mentions that are not claims: negated ("not 110837"), comparison objects
     ("than 5"), preposition-led ("in 4.5 meters"), parenthetical, restatements
     (", which is ..."), clock times, and a digit or divisor the question's counting rule
     names, repeated after the same wording ("the digit 7", "divisible by 3 or 5"), or the
     position it asks about as a digit ordinal ("What is the 8th term?" -> "8th"). A sentence
     that repeats such a rule number or position and has no claim left restates the question
     and is skipped (its range endpoints are not kept). LaTeX inline math is notation, not a
     parenthetical: inside a balanced "\\( ... \\)" the number is read as usual ("the 8th term
     is \\( \\boxed{383} \\)" claims 383); an unclosed "\\(" still opens a parenthetical.
     Both endpoints of a range the question names, repeated as one range phrase ("1–100",
     "1 to 100", "between 1 and 100", "1 ≤ n ≤ 100" for "from 1 to 100"), restate the question
     too, so "Thus, 47 integers in the range 1–100 are divisible by 3 or 5" claims 47. A lone
     endpoint ("all 100 integers") is still a claim, and a range the question does not name
     keeps both numbers.
     A range stated AS the answer (right after a conclusion cue or opening the sentence, with no
     number after it: "the final count is between 1 and 6") is never a restatement, even with the
     question's own endpoints: it is an interval answer (ambiguous, see 3).
     Otherwise, if that would leave nothing, the
     non-negated mentions are kept. The size of a population examined ("examined
     all 200 numbers", "after reviewing all 80 records") is not a claim unless the
     question asks how many items were examined. A final sentence holding only such
     numbers states no answer. In the sentence before it, a number is a candidate only
     if its OWN clause reports an observed result ("found", "there are", "the number
     of ... is"), does not frame it as a target, estimate or limit, and it counts
     items meeting the asked condition: not the examined population or a subset of it
     ("the first 18 records"), and not the opposite condition. A question word used only
     plainly on one side and only negated on the other is a conflict ("18 records with
     no match" for "... contained a match?", and vice versa); a negation of a word the
     question does not use ("and no errors") is ignored. The usual choice is made among
     those; if none remain, no credit ("no matches" is never read as 0).
  3. If a conclusion cue ("is", "are", "=", "total", "costs", ":"...) precedes a
     claim, take the first claim after the last such cue; otherwise the only
     claim, or the one in the requested unit. Alternatives joined by "or", a chosen
     number that is an endpoint of a range the question does not name ("between 18 and
     22", "18–22": a set of possible answers), or several numbers with nothing to choose
     between them -> ambiguous.
  Unfinished: a reply that stops mid-calculation (open display math, or a trailing
  operator, comma or LaTeX line break) has no final answer: incorrect, whatever its last
  number. An explicit final answer is itself checked: "Final answer: 12 +" states no
  answer, while "Final answer: 12. Check: 3 +" still answers 12.
  4. Unit: none -> inherits the requested unit; the row's unit (any listed
     spelling) or a documented compatible unit -> ok; any other measurement
     unit -> wrong. No conversion.
Text: the SELECTED option, by whole phrases over the answer, aliases and
confusers. Last sentence mentioning any option; the span after its last ":"
or conclusion cue ("so", "therefore", "thus", "hence", "but"); options after
"not", "than", "rather than", "instead of" are not selections; a hedge
("either", "maybe", "could be"...) or "X or Y" -> ambiguous; otherwise the
first remaining option is the selection.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_eval as dataset  # noqa: E402  (frozen schema + unit vocabulary)

Status = Literal["correct", "incorrect", "ambiguous", "unanswered"]


@dataclass(frozen=True)
class ScoreResult:
    correct: bool
    answered: bool
    status: Status
    reason: str
    extracted: str | None = None  # the claim the scorer read ("450 cm", "Unlimited")


def _result(status: Status, reason: str, extracted: str | None = None) -> ScoreResult:
    return ScoreResult(correct=status == "correct", answered=status != "unanswered",
                       status=status, reason=reason, extracted=extracted)


# ---- units --------------------------------------------------------------------------------------

# Measurement units that are NOT in the dataset vocabulary but must be recognized
# so that an equivalent-but-different unit ("4.5 m" for cm) is rejected.
OTHER_UNITS = {
    "meters": ("m", "meter", "meters", "metre", "metres"),
    "km": ("km", "kilometer", "kilometers", "kilometre", "kilometres"),
    "mm": ("mm", "millimeter", "millimeters", "millimetre", "millimetres"),
    "kg": ("kg", "kilogram", "kilograms"),
    "lb": ("lb", "lbs", "pound", "pounds"),
    "ml": ("ml", "milliliter", "milliliters", "millilitre", "millilitres"),
    "gallons": ("gal", "gallon", "gallons"),
    "weeks": ("wk", "wks", "week", "weeks"),
    "months": ("month", "months"),
    "cents": ("cent", "cents", "¢"),
    "EUR": ("€", "eur", "euro", "euros"),
    "GBP": ("£", "gbp"),
    "feet": ("ft", "foot", "feet"),
    "inches": ("inch", "inches"),  # bare "in" is a preposition, never read as inches
    "miles": ("mi", "mile", "miles"),
    "mph": ("mph",),
    "m/s": ("m/s",),
    "degrees Fahrenheit": ("°f", "degrees fahrenheit", "fahrenheit"),
    "yards": ("yd", "yds", "yard", "yards"),
    "ounces": ("oz", "ounce", "ounces"),
    "tons": ("ton", "tons", "tonne", "tonnes"),
    "acres": ("acre", "acres"),
    "hectares": ("ha", "hectare", "hectares"),
    "pints": ("pt", "pint", "pints"),
    "quarts": ("qt", "quart", "quarts"),
    "cups": ("cup", "cups"),
}
# Words that may follow a bare number without being a unit ("450 in total",
# "30 now"). For a row that requests a measurement unit, any OTHER word right
# after the number is an explicit unit; an unrecognized one cannot inherit the
# requested unit ("450 yards" is not "450 cm"). For count-noun and unitless
# rows the following word only names what is counted ("47 integers").
FILLER_WORDS = frozenset("""and or in of for to is are was were be been total altogether each which
    that so exactly approximately about roughly from on at by with when if then after before now
    today old ago later overall as than the a an per plus minus times x but because since while
    will would remain remaining left more less""".split())
ALL_UNITS = {**dataset.MEASUREMENT_UNITS, **OTHER_UNITS}
# A reply unit that answers the question as asked although it is not the row's
# exact unit. "What is the cost per kg of the mixture, in dollars?" -> "$13".
COMPATIBLE = {"USD per kg": ("USD",)}
PREFIX_UNITS = {"$": "USD", "€": "EUR", "£": "GBP"}
_SUFFIXES = sorted(((s, u) for u, spellings in ALL_UNITS.items() for s in spellings
                    if s not in PREFIX_UNITS), key=lambda x: -len(x[0]))


def _unit_after(text: str, prefix: str | None) -> str | None:
    """Canonical unit written right after a number (and/or a currency prefix)."""
    t = text.lower().lstrip()
    if prefix == "$" and re.match(r"(?:per kg|per kilogram|/kg)(?![a-z])", t):
        return "USD per kg"  # "$13 per kg"
    for spelling, unit in _SUFFIXES:
        if spelling.startswith(("per ", "/")):
            continue  # a bare "per kg" only means a price after a currency sign
        if t.startswith(spelling) and not re.match(r"[a-z0-9]", t[len(spelling):len(spelling) + 1]):
            return unit
    return PREFIX_UNITS[prefix] if prefix else None


def _unit_ok(row_unit: str | None, unit: str | None, word: str | None = None) -> tuple[bool, str]:
    """word: the word right after a number that has no recognized unit."""
    if unit is None:
        if row_unit in dataset.MEASUREMENT_UNITS and word and word not in FILLER_WORDS:
            return False, f"explicit unit {word!r} is not the requested {row_unit}"
        return True, "no unit given; inherits the requested unit"
    if row_unit in dataset.MEASUREMENT_UNITS:
        if unit == row_unit or unit in COMPATIBLE.get(row_unit, ()):
            return True, f"unit {unit} matches the requested {row_unit}"
        return False, f"unit {unit} is not the requested {row_unit} (no conversion)"
    return False, f"unit {unit} given, but the question asks for a plain number"


# ---- numbers ------------------------------------------------------------------------------------

_SENT = re.compile(r"(?<=[.!?;])\s+")
_NUM = re.compile(r"(?<![\w.,])([$€£]\s?)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\d])")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\b")
_CUE = re.compile(r"\b(?:answer|total|result|is|are|was|were|equals?|comes to|gives|makes|costs?|"
                  r"remains?|leaves|be|need|needs|takes?)\b|=|≈|:", re.I)
_NEG = re.compile(r"(?:\bnot|\bthan|\brather than|\binstead of|\bisn't|\bnever)\s*(?:a|an|the|about)?\s*$", re.I)
_PREP = re.compile(r"\b(?:in|of|from|for|over|at|per|by|after|before|with|to|within|between|out of|on|into|across)\s*$", re.I)
# The question's counting rule: the digit(s) or divisor(s) it names ("contain the digit 7",
# "divisible by 4 or by 6 but not by 9", "multiples of 3"). A number the reply repeats after the
# same rule wording restates the question, not a claim.
_RULE_LEAD = r"(?:\bdigits?|\bdivisible\s+by|\bmultiples?\s+of)"
_RULE_SEP = r"\s*(?:,\s*(?:(?:or|and|nor|but\s+not)\s+)?|(?:or|and|nor|but\s+not)\s+)(?:by\s+)?"
_RULE_IN_QUESTION = re.compile(rf"{_RULE_LEAD}\s+(\d+(?:{_RULE_SEP}\d+)*)", re.I)
_RULE_BEFORE = re.compile(rf"{_RULE_LEAD}[\s*_]*(?:\d+[\s*_]*{_RULE_SEP}[\s*_]*)*$", re.I)
# A digit ordinal the question asks about ("What is the 8th term?"); in the reply, the same
# ordinal ("the 8th term is ...") names the position, not the answer.
_ORDINAL_IN_QUESTION = re.compile(r"(?<![\w.,])(\d+)(?:st|nd|rd|th)\b", re.I)
_ORDINAL_SUFFIX = re.compile(r"(?:st|nd|rd|th)\b", re.I)
# Balanced LaTeX inline math, "\( ... \)": its content is read like plain text.
_INLINE_MATH = re.compile(r"\\\((.*?)\\\)", re.S)
_RESTATE = re.compile(r",\s*which\b|\bi\.e\.|\bthat is\b|\bor equivalently\b", re.I)
# A range of values written as one phrase: "1 to 100", "1 through 100", "1–100", "1-100", "between 1 and
# 100", "1 ≤ n ≤ 100". Read from the question and the reply text only. In the reply, the SAME pair of
# endpoints as a range the question names restates the question ("Thus, 47 integers in the range 1–100
# are ..."), so neither endpoint is a claim. A range the question does not name, read as the answer
# ("between 18 and 22 integers", "18–22"), is a set of possible answers: ambiguous.
# Separators: "to", "through", "thru", an en dash, or a hyphen with no spaces. A spaced hyphen, the minus
# sign and the em dash are arithmetic or clause punctuation, not ranges ("33 + 20 - 6", "47 — 100 ...").
_RANGE_NUM = r"(?:[$€£]\s?)?(\d{1,3}(?:,\d{3})+(?!\d)|\d+(?:\.\d+)?)%?"
_RANGE_END = r"(?![\d.,]\d)"
_RANGE_LE = r"\s*(?:≤|<=|\\leq?\b)\s*"
_RANGE = re.compile(rf"(?<![\w.,:]){_RANGE_NUM}(?:\s+(?:to|through|thru)\s+|\s*–\s*|-){_RANGE_NUM}{_RANGE_END}"
                    rf"|\bbetween\s+{_RANGE_NUM}\s+and\s+{_RANGE_NUM}{_RANGE_END}"
                    rf"|(?<![\w.,:]){_RANGE_NUM}{_RANGE_LE}[^\W\d_]{_RANGE_LE}{_RANGE_NUM}{_RANGE_END}", re.I)
_RANGE_MASK = re.compile(r"\\[()]|[*_`]")  # LaTeX inline delimiters and Markdown emphasis; same length
# A range stated AS the answer, even with the question's own endpoints: it directly follows a conclusion
# cue or opens the sentence ("the final count is between 1 and 6", "The answer is 1–6", "Answer: 1-6"),
# and no number follows it in the sentence. It is an interval answer (ambiguous), never a restatement,
# so an earlier count cannot win by skipping it.
_RANGE_ASSERTED = re.compile(r"(?:(?:\b(?:is|are|was|were|be|equals?|comes?\s+to|came\s+to|totals?|gives|makes|answer)\b"
                             r"|=|≈|:)\s*|^\s*)(?:(?:somewhere|anywhere)\s+)?(?:from\s+)?$", re.I)
# The size of the population examined: "examined all 200 numbers", "after reviewing all 80 records",
# "checked each of the 50 rows". Unless the question asks how many items were examined, such a number
# is not the claim. A final sentence holding only such numbers states no answer, and in the sentence
# before it only numbers in an observed-result clause are candidates (see _observed).
_EXAMINE_VERB = (r"(?:examin(?:e|es|ed|ing)|check(?:s|ed|ing)?|scan(?:s|ned|ning)?|review(?:s|ed|ing)?|"
                 r"inspect(?:s|ed|ing)?|search(?:es|ed|ing)?|test(?:s|ed|ing)?|consider(?:s|ed|ing)?|"
                 r"enumerat(?:e|es|ed|ing)|(?:go|goes|going|went|gone)\s+through|look(?:s|ed|ing)?\s+(?:at|through))")
_EXAMINED = re.compile(rf"\b{_EXAMINE_VERB}\s+(?:all|each\s+of|every\s+one\s+of)\s+(?:of\s+)?(?:the\s+)?[*_]*$", re.I)
# The question asks for the population itself, with the examining verb as its main verb:
# "How many records were examined?", "How many rows did the scan check in total?"
_ASKS_EXAMINED = re.compile(
    rf"\bhow\s+many\b[^?]*?\b(?:(?:were|was|are|is|been|got)\s+(?:all\s+)?|(?:did|does|do|will|would)\b[^?]*?\b)"
    rf"{_EXAMINE_VERB}(?:\s+(?:by|in|during|across|altogether|overall)\b[^?]*)?\s*\?", re.I)
# After a skipped population note, each candidate number is judged by its OWN clause: the clause must
# report an observed result ("we found 18 matches", "there are 18", "the number of ... is 18") and must
# not frame the number as a target, estimate or limit ("our target was 20"). A clause ends at , ; : or
# a dash, or at "but/while/whereas/although/though/yet" that opens a new subject ("..., but we found").
# The number must also not count the examined population itself: "the first 18 records" (same noun
# as "examined all 80 records") is not a count of the "matches" the question asks for. Sharing the
# asked noun is not enough: the counted items must meet the asked condition. A condition word of the
# question ("contained", "match") used only plainly on one side and only negated on the other is a
# conflict: "18 records with no match" does not answer "How many records contained a match?", and
# "18 records with a match" does not answer "... contained no match?". A word used both ways ("divisible
# by 4 or 6 but not divisible by 9") decides nothing, and a negation attached to a word the question
# does not use ("18 matches and no errors") is a separate observation and is ignored. "The first/last N" is a subset examined, not a count. Nothing is read
# as 0 from "no matches". Among the numbers that pass, the usual choice applies (conclusion cue,
# alternatives); none -> no credit.
_CLAUSE_BREAK = re.compile(r"[;:]|,(?!\d)|\s[-–—]\s|\b(?:but|while|whereas|although|though|yet)\s+"
                           r"(?=(?:we|i|it|they|he|she|there|our|my|their|this|that|these|those|the|a|an)\b)", re.I)
# A negator and the word it attaches to: "no match", "not divisible", "**not** divisible", "without
# a match", "none of the records", "don't contain", "non-matching".
_NEGATED_WORD = re.compile(r"(?:\b(?:no|not|none|without|never|zero|neither|nor)\b|n't\b)[\s*_]*"
                           r"(?:of\s+)?(?:(?:a|an|the|any|single|one|these|those)\s+)?([^\W\d_][\w'-]*)"
                           r"|\bnon-?([^\W\d_][\w'-]*)", re.I)
_WORD = re.compile(r"[^\W\d_][\w'-]*")
_FUNCTION_WORDS = frozenset(
    "a an the of to in on at by for from with and or but nor is are was were be been being did do does have has "
    "had how many much what which that this these those there it its we our you your they their i any all each "
    "both than as so if then not no none never without zero neither".split())


def _stem(word: str) -> str:
    w = word.lower().strip("'-")
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def _condition_words(text: str) -> tuple[set[str], set[str]]:
    """(stems of content words used without a negator, stems used with one attached), by occurrence:
    "divisible by 4 or 6 but not divisible by 9" puts "divisible" in both."""
    negated_at = {m.start(1) if m.group(1) else m.start(2) for m in _NEGATED_WORD.finditer(text)}
    plain, negated = set(), set()
    for w in _WORD.finditer(text):
        if w.group().lower() in _FUNCTION_WORDS:
            continue
        (negated if w.start() in negated_at else plain).add(_stem(w.group()))
    return plain, negated


def _same_condition(clause: str, question: str) -> bool:
    """No condition word of the question is used only plainly on one side and only negated on the
    other ("with a match" vs "contained no match"). A word used both ways on either side, and a word
    the question does not use ("no errors"), decides nothing."""
    q_plain, q_negated = _condition_words(question)
    c_plain, c_negated = _condition_words(clause)
    only_plain = lambda p, n: p - n  # noqa: E731
    return not ((only_plain(c_plain, c_negated) & (q_negated - q_plain))
                or ((c_negated - c_plain) & only_plain(q_plain, q_negated)))


_SUBSET = re.compile(r"\b(?:first|last|initial|final|top|next|remaining)\s+[*_]*$", re.I)
_ASKED_NOUN = re.compile(r"\bhow\s+many\s+(?:of\s+(?:the|these|those)\s+)?([^\W\d_][\w'-]*)", re.I)
_STATED_RESULT = re.compile(r"\b(?:found|finds?|counted|counts?|there\s+(?:are|were|is|was)|number\s+of|total|"
                            r"answer|results?|comes?\s+to|came\s+to|identified|got|yield(?:s|ed)?|in\s+all|"
                            r"altogether)\b", re.I)
_NOT_A_RESULT = re.compile(r"\b(?:target(?:s|ed)?|goals?|expect(?:s|ed|ation)?|aim(?:s|ed)?|quotas?|estimate[sd]?|"
                           r"predict(?:s|ed|ion)?|forecast|requir(?:es|ed|ement)|limits?|thresholds?|hoped?|"
                           r"plan(?:s|ned)?|budget(?:s|ed)?)\b", re.I)
EXAMINED = "the number of items examined, not a result"
RULE = "restates the question's counting rule (its digit or divisor)"
ORDINAL = "the position the question asks about (an ordinal such as 8th), not a result"
NEGATED = "negated or compared against"
RANGE = "restates a range the question names (both endpoints)"


@dataclass
class _Mention:
    value: Decimal
    unit: str | None
    start: int
    end: int
    text: str
    excluded: str | None = None  # why it is not a claim
    word: str | None = None      # word right after a unitless number ("yards" in "450 yards")
    in_range: str | None = None  # an endpoint of a range the question does not name ("18–22")


def _ranges(text: str) -> list[tuple[Decimal, Decimal, int, int, str, bool]]:
    """Each range phrase in text (see _RANGE): (low, high, start of low, start of high, phrase, asserted);
    asserted = stated as the answer (see _RANGE_ASSERTED)."""
    masked = _RANGE_MASK.sub(lambda m: " " * len(m.group()), text)
    out = []
    for m in _RANGE.finditer(masked):
        lo, hi = [g for g in range(1, 7) if m.group(g) is not None]
        out.append((Decimal(m.group(lo).replace(",", "")), Decimal(m.group(hi).replace(",", "")),
                    m.start(lo), m.start(hi), " ".join(text[m.start():m.end()].split()),
                    bool(_RANGE_ASSERTED.search(masked[:m.start()])) and not _NUM.search(masked[m.end():])))
    return out


def _question_ranges(question: str) -> frozenset[tuple[Decimal, Decimal]]:
    """The ranges the question names, as (low, high) endpoint pairs."""
    return frozenset((lo, hi) for lo, hi, *_ in _ranges(question))


def _rule_numbers(question: str) -> frozenset[Decimal]:
    """The digits or divisors that the question's counting rule names (see _RULE_IN_QUESTION)."""
    return frozenset(Decimal(d) for group in _RULE_IN_QUESTION.findall(question)
                     for d in re.findall(r"\d+", group))


def _positions(question: str) -> frozenset[Decimal]:
    """The positions the question names as digit ordinals ("What is the 8th term?" -> 8)."""
    return frozenset(Decimal(d) for d in _ORDINAL_IN_QUESTION.findall(question))


def _mentions(sentence: str, examined_is_asked: bool = False,
              rule: frozenset[Decimal] = frozenset(),
              positions: frozenset[Decimal] = frozenset(),
              asked_ranges: frozenset[tuple[Decimal, Decimal]] = frozenset()) -> list[_Mention]:
    clocks = [m.span() for m in _CLOCK.finditer(sentence)]
    restated_range: set[int] = set()  # starts of endpoints that repeat a range the question names
    other_range: dict[int, str] = {}  # starts of endpoints of any other range -> the range phrase
    for lo, hi, lo_at, hi_at, phrase, asserted in _ranges(sentence):
        if (lo, hi) in asked_ranges and not asserted:
            restated_range.update((lo_at, hi_at))
        else:
            other_range.update({lo_at: phrase, hi_at: phrase})
    restate_at = min((m.start() for m in _RESTATE.finditer(sentence)), default=len(sentence) + 1)
    # LaTeX inline math "\( ... \)" is notation, not an aside: blank its balanced delimiters (same
    # length, so offsets hold) before counting parentheses. An unclosed "\(" still counts as "(".
    plain = _INLINE_MATH.sub(lambda im: "  " + im.group(1) + "  ", sentence)
    out = []
    for m in _NUM.finditer(sentence):
        if any(a <= m.start(2) < b for a, b in clocks):
            continue
        prefix = (m.group(1) or "").strip() or None
        value = Decimal(m.group(2).replace(",", "") + (m.group(3) or ""))
        unit = "percent" if sentence[m.end():m.end() + 1] == "%" else _unit_after(sentence[m.end():], prefix)
        before = sentence[:m.start()]
        mention = _Mention(value, unit, m.start(), m.end(), m.group(0).strip(), in_range=other_range.get(m.start(2)))
        if unit is None and prefix is None:
            w = re.match(r"\s*([^\W\d_][\w'-]*)", sentence[m.end():])
            mention.word = w.group(1).lower() if w else None
        if value in rule and prefix is None and _RULE_BEFORE.search(before):
            mention.excluded = RULE
        elif value in positions and prefix is None and _ORDINAL_SUFFIX.match(sentence, m.end()):
            mention.excluded = ORDINAL
        elif m.start(2) in restated_range:
            mention.excluded = RANGE
        elif not examined_is_asked and _EXAMINED.search(before):
            mention.excluded = EXAMINED
        elif _NEG.search(before):
            mention.excluded = NEGATED
        elif _PREP.search(before):
            mention.excluded = "preposition-led (context, not the claim)"
        elif plain[:m.start()].count("(") > plain[:m.start()].count(")"):
            mention.excluded = "parenthetical"
        elif m.start() > restate_at:
            mention.excluded = "restatement"
        out.append(mention)
    return out


def _clause(sentence: str, m: _Mention) -> str:
    """The clause of `sentence` that holds mention m (see _CLAUSE_BREAK)."""
    breaks = [b.span() for b in _CLAUSE_BREAK.finditer(sentence)]
    lo = max((e for s, e in breaks if e <= m.start), default=0)
    hi = min((s for s, e in breaks if s >= m.end), default=len(sentence))
    return sentence[lo:hi]


def _same_noun(a: str | None, b: str | None) -> bool:
    return bool(a and b) and a.lower().rstrip("s") == b.lower().rstrip("s")


def _observed(sentence: str, claims: list[_Mention], asked: str | None, population: set[str],
              question: str) -> list[_Mention]:
    """Candidates before a skipped population note: those whose own clause reports an observed
    result, without target/estimate wording, that count items meeting the asked condition, and that
    do not count the examined population or a subset of it. The usual choice (conclusion cue,
    alternatives) is then made among these only."""
    observed = []
    for m in claims:
        clause = _clause(sentence, m)
        if not _STATED_RESULT.search(clause) or _NOT_A_RESULT.search(clause):
            continue
        if _SUBSET.search(sentence[:m.start]):
            continue  # "in the first 18 records": a subset examined, not a count
        if not _same_condition(clause, question):
            continue  # "18 records with no match" for "... contained a match?": the opposite condition
        if any(_same_noun(m.word, p) for p in population) and not _same_noun(m.word, asked):
            continue  # "the first 18 records": part of the examined population, not the asked count
        observed.append(m)
    return observed


def _claim(reply: str, row_unit: str | None, examined_is_asked: bool = False,
           asked: str | None = None, question: str = "") -> tuple[_Mention | None, str]:
    sentences = [s for s in _SENT.split(reply.strip()) if s.strip()]
    rule, positions, asked_ranges = _rule_numbers(question), _positions(question), _question_ranges(question)
    examined_only = False  # a later sentence was skipped because it only sized the population examined
    restated_only = False  # a later sentence was skipped because it only restated the question (range, rule, position)
    population: set[str] = set()  # nouns of the examined populations ("records")
    for sentence in reversed(sentences):
        mentions = _mentions(sentence, examined_is_asked, rule, positions, asked_ranges)
        if not mentions:
            continue
        claims = [m for m in mentions if not m.excluded]
        if not claims and any(m.excluded in (RULE, ORDINAL, RANGE) for m in mentions):
            restated_only = True  # its numbers are the question's own range, rule or position: no answer here
            continue
        claims = claims or [m for m in mentions if m.excluded not in (NEGATED, EXAMINED)]
        if not claims:
            if all(m.excluded == EXAMINED for m in mentions):  # only says how many items were examined
                examined_only = True
                population.update(m.word for m in mentions if m.word)
                continue
            return None, "ambiguous: every number in the final sentence is negated"
        if examined_only:
            claims = _observed(sentence, claims, asked, population, question)
            if not claims:
                return None, "no stated result: no observed count before the note on items examined"
        cue_ends = [c.end() for c in _CUE.finditer(sentence) if any(m.start >= c.end() for m in claims)]
        if cue_ends:
            after = [m for m in claims if m.start >= max(cue_ends)]
            chosen = after[0]
            pool = after
        else:
            pool = claims
            distinct = {(m.value, m.unit) for m in claims}
            if len(distinct) == 1:
                chosen = claims[0]
            else:
                in_unit = [m for m in claims if m.unit is not None and m.unit == row_unit]
                if len({(m.value, m.unit) for m in in_unit}) != 1:
                    return None, "ambiguous: several numbers and no conclusion marks one as the answer"
                chosen = in_unit[0]
        if chosen.in_range:  # "between 18 and 22", "18–22": a set of possible answers, not one
            return None, f"ambiguous: a range of values ({chosen.in_range})"
        rivals = [m for m in pool if m is not chosen and m.value != chosen.value]
        for r in rivals:
            a, b = sorted((chosen, r), key=lambda m: m.start)
            if re.search(r"\bor\b", sentence[a.end:b.start], re.I):
                return None, f"ambiguous: alternatives {a.text} or {b.text}"
        return chosen, "final numeric claim"
    if examined_only:
        return None, "no count stated: the only numbers give how many items were examined"
    if restated_only:
        return None, "no answer stated: the only numbers restate the question (its range, rule or the position asked for)"
    return None, "no number in the answer"


_FINAL = re.compile(r"\b(?:final answer|answer)\s*(?:is|would be|will be|:|=)|\bfinal answer\b", re.I)


def _final_segment(reply: str) -> str | None:
    """Text of the reply's explicit final answer ("My final answer is Perth."):
    from the last answer marker to the end of that sentence. None if absent."""
    marks = list(_FINAL.finditer(reply))
    if not marks:
        return None
    rest = reply[marks[-1].end():]
    seg = _SENT.split(rest.strip(), maxsplit=1)[0] if rest.strip() else ""
    return seg.strip(" :=") or None


# A trailing aside is skipped only with evidence that it supports the answer already stated:
#  1. it opens with a check label ("(Check: ...)", "(Sanity check: ...)", "(Breakdown: ...)"); any
#     other label ("(Correction: ...)", "(Note: ...)") keeps it; or
#  2. it has no label and computes WITH the stated value: that value is an operand
#     ("51 - 19 = 32", "6 x 5 = 30") rather than a result or a new claim.
_LABEL = re.compile(r"\s*([A-Za-z][A-Za-z' -]{0,30}?)\s*:")
_CHECK_LABEL = re.compile(r"(?:^|[\s-])(?:check|checks|checking|verification|verify|proof|breakdown|working|"
                          r"workings|derivation)$", re.I)
_OP = r"(?:[-+*/×÷x−]|\\times|\\cdot)"


def _uses_as_operand(aside: str, value: Decimal) -> bool:
    for m in _NUM.finditer(aside):
        if Decimal(m.group(2).replace(",", "") + (m.group(3) or "")) != value:
            continue
        if re.search(_OP + r"\s*$", aside[:m.start()]) or re.match(r"\s*" + _OP + r"\s*[\d$(\\]", aside[m.end():]):
            return True
    return False


def _names_requested_quantity(m: _Mention, row_unit: str | None) -> bool:
    """The mention is explicitly in the quantity the question asks for: the requested
    measurement unit ("450 cm") or the counted noun ("7 children"). A bare number is not."""
    if not row_unit:
        return False
    if m.unit is not None:
        return m.unit == row_unit or m.unit in COMPATIBLE.get(row_unit, ())
    if m.word is None:
        return False
    word, first = m.word.lower(), row_unit.lower().split()[0]  # "business days" -> "business"
    return word == row_unit.lower() or word.rstrip("s") == first.rstrip("s")  # "person"/"persons"; plain plurals only


# Plain-number questions: the aside must itself BE a check. A check label or a check phrase
# opens it and directly introduces arithmetic, and no number follows that arithmetic
# ("(Dividing back, 110873 / 47 = 2359.)", "(Check: 2359 x 47 = 110873.)"). A check word elsewhere
# ("My check failed, so I revise my product to ...") is not evidence, so a replacement is read.
_CHECK_INTRO = re.compile(r"\s*(?:(?:dividing|multiplying|adding|subtracting|working|plugging|substituting) back|"
                          r"to (?:check|verify|confirm)|checking|verifying|as a check)\b\s*[,:]?", re.I)
_NUM_TOKEN = r"\$?\d[\d,]*(?:\.\d+)?"
_ARITHMETIC = re.compile(rf"\s*{_NUM_TOKEN}(?:\s*(?:{_OP}|=|≈)\s*{_NUM_TOKEN})+")


def _only_arithmetic_follows(body: str) -> bool:
    """body starts with an arithmetic chain and states no further number after it."""
    m = _ARITHMETIC.match(body)
    return m is not None and not _NUM.search(body[m.end():])


def _supports(aside: str, head: str, row_unit: str | None) -> bool:
    label = _LABEL.match(aside)
    if not row_unit:
        if label:
            return bool(_CHECK_LABEL.search(label.group(1).strip())) and _only_arithmetic_follows(aside[label.end():])
        intro, (stated, _) = _CHECK_INTRO.match(aside), _claim(head, row_unit)
        return (intro is not None and stated is not None and _uses_as_operand(aside, stated.value)
                and _only_arithmetic_follows(aside[intro.end():]))
    if label:
        return bool(_CHECK_LABEL.search(label.group(1).strip()))
    stated, _ = _claim(head, row_unit)
    if stated is None or not _uses_as_operand(aside, stated.value):
        return False
    # Computing with the stated value supports it only if the calculation concludes about a
    # different quantity ("13 - 6 = 7 adults", "... = 93"); one that concludes with a value of
    # the asked quantity ("5 + 1 = 6 children") is a revised answer and is read.
    result, _ = _claim(aside, row_unit)
    return result is None or not _names_requested_quantity(result, row_unit)


def _without_trailing_asides(reply: str, row_unit: str | None) -> str:
    """Drop parenthetical asides that END the reply, start their own sentence, and
    support the answer stated before them (see _supports). Anything else, including a
    conclusion or correction written in parentheses, is kept and read as usual."""
    text = reply.rstrip()
    while (m := re.search(r"\)\s*\.?$", text)):
        depth, i = 0, m.start()
        while i >= 0:
            depth += {")": 1, "(": -1}.get(text[i], 0)
            if depth == 0:
                break
            i -= 1
        head = text[:i]
        if i < 0 or not re.search(r"(?:[.!?]|\n)\s*$", head) or not _NUM.search(head) \
                or not _supports(text[i + 1:m.start()], head, row_unit):
            break
        text = head.rstrip()
    return text


_DANGLING = re.compile(r"(?:[,=+/×÷(&]|\\\\)$")  # not "*" or "-": Markdown emphasis and rules end in them


def _unfinished(reply: str) -> bool:
    """The reply stops mid-calculation: a display-math block left open, or a trailing operator,
    comma or LaTeX line break with nothing after it."""
    text = reply.rstrip()
    return (text.count(r"\[") > text.count(r"\]")
            or len(re.findall(r"\\begin\{", text)) > len(re.findall(r"\\end\{", text))
            or text.count("$$") % 2 == 1
            or bool(_DANGLING.search(text)))


def _score_number(row: dict, reply: str) -> ScoreResult:
    final = _final_segment(reply)
    if final and _NUM.search(final):  # an explicit final answer outranks later working or checks...
        if _unfinished(final):  # ...but only a complete one: "Final answer: 12 +" states no answer
            return _result("incorrect", "no final answer: the marked answer stops mid-calculation")
        reply = final
    elif _unfinished(reply):  # its last number is an intermediate value, not a conclusion
        return _result("incorrect", "no final answer: the reply stops mid-calculation")
    else:
        reply = _without_trailing_asides(reply, row.get("unit"))
    question = row.get("question") or ""
    asked = _ASKED_NOUN.search(question)
    claim, why = _claim(reply, row.get("unit"), bool(_ASKS_EXAMINED.search(question)),
                        asked.group(1) if asked else None, question)
    if claim is None:
        status = "ambiguous" if why.startswith("ambiguous") else "incorrect"
        return _result(status, why)
    unit_ok, unit_why = _unit_ok(row.get("unit"), claim.unit, claim.word)
    as_unit = claim.unit or (claim.word if unit_why.startswith("explicit unit") else None)
    shown = f"{claim.value}" + (f" {as_unit}" if as_unit else "")
    gold = Decimal(row["answer"])
    tol = Decimal(row.get("tolerance", "0"))
    if abs(claim.value - gold) > tol:
        return _result("incorrect", f"value {claim.value} != key {gold}" + (f" (tolerance {tol})" if tol else ""), shown)
    if not unit_ok:
        return _result("incorrect", unit_why, shown)
    return _result("correct", f"value matches the key; {unit_why}", shown)


# ---- text ---------------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return dataset.normalize(text)


_TEXT_CUE = re.compile(r"\b(?:so|therefore|thus|hence|but)\b")
_TEXT_NEG = re.compile(r"\b(?:not|than|rather than|instead of|never|isn t)\s+(?:(?:a|an|the|both|either)\s+)?$")
_COORD = re.compile(r"^\s*(?:and|or|nor)?\s*$")  # "than Basic and Unlimited": both are compared against
_HEDGE = re.compile(r"(?<!than )\beither\b|\b(?:maybe|perhaps|possibly|might|could be|unsure|not sure)\b")

# Comparative poles. The question's comparative fixes which pole selects; a
# reply comparative of the opposite pole points the other way:
# "Basic is more expensive than Unlimited" answers "which is cheaper?" with Unlimited.
COMPARATIVE_PAIRS = (
    (("cheaper", "cheapest", "less expensive", "least expensive", "lower cost", "lowest cost",
      "costs less", "cost less", "less costly"),
     ("more expensive", "most expensive", "pricier", "priciest", "costlier", "costliest",
      "costs more", "cost more", "more costly", "dearer")),
    (("faster", "fastest", "quicker", "quickest", "sooner"), ("slower", "slowest")),
    (("earlier", "earliest"), ("later", "latest")),
    (("older", "oldest"), ("younger", "youngest")),
    (("larger", "largest", "bigger", "biggest", "greater", "greatest", "higher", "highest", "more", "most"),
     ("smaller", "smallest", "lower", "lowest", "less", "least", "fewer", "fewest")),
)


def _comparatives(text: str) -> list[tuple[int, int, int, int]]:
    """(start, end, pair index, pole 0/1) for comparative phrases, longest first, no overlaps."""
    phrases = sorted(((p, i, pole) for i, pair in enumerate(COMPARATIVE_PAIRS)
                      for pole, words in enumerate(pair) for p in words), key=lambda x: -len(x[0]))
    found, taken = [], []
    for phrase, i, pole in phrases:
        for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                found.append((m.start(), m.end(), i, pole))
                taken.append(m.span())
    return sorted(found)


def _question_pole(question: str) -> tuple[int, int] | None:
    found = _comparatives(_norm(question))
    return (found[0][2], found[0][3]) if found else None


def _options(row: dict) -> list[tuple[str, bool]]:
    opts = [(_norm(a), True) for a in [row["answer"], *row.get("aliases", [])]]
    opts += [(_norm(c), False) for c in row.get("confusers", [])]
    return sorted(set(opts), key=lambda o: -len(o[0]))


def _find(span: str, options: list[tuple[str, bool]]) -> list[tuple[int, int, str, bool]]:
    found, taken = [], []
    for phrase, gold in options:  # longest first; overlapping shorter matches are dropped
        for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", span):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                found.append((m.start(), m.end(), phrase, gold))
                taken.append(m.span())
    return sorted(found)


def _selected(phrase: str, gold: bool, how: str = "selects") -> ScoreResult:
    if gold:
        return _result("correct", f"{how} {phrase}", phrase)
    return _result("incorrect", f"{how} {phrase}, not the key", phrase)


def _score_text(row: dict, reply: str) -> ScoreResult:
    options = _options(row)
    final = _final_segment(reply)
    if final and not _find(_norm(final), options):
        # An explicit final answer outranks earlier discussion, even when it
        # names something that is not a listed option.
        return _result("incorrect", f"final answer names no listed option: {_norm(final)[:40]!r}", _norm(final)[:40])
    sentences = [final] if final else [s for s in _SENT.split(reply.strip()) if s.strip()]
    sentence = next((s for s in reversed(sentences) if _find(_norm(s), options)), None)
    if sentence is None:
        return _result("incorrect", "no listed option (answer, alias or confuser) is named")
    if ":" in sentence and _find(_norm(sentence.rsplit(":", 1)[1]), options):
        sentence = sentence.rsplit(":", 1)[1]
    span = _norm(sentence)
    cues = [m.end() for m in _TEXT_CUE.finditer(span) if _find(span[m.end():], options)]
    if cues:
        span = span[max(cues):]
    if _HEDGE.search(span):
        return _result("ambiguous", f"ambiguous: hedged answer ({_HEDGE.search(span).group(0)})")
    found, prev = [], None  # (start, end, phrase, gold, excluded); prev = (end, excluded)
    for m in _find(span, options):
        excluded = bool(_TEXT_NEG.search(span[:m[0]])) or (
            prev is not None and prev[1] and bool(_COORD.match(span[prev[0]:m[0]])))
        found.append((*m, excluded))
        prev = (m[1], excluded)

    # Comparison direction, relative to the comparative the question asks about.
    pole = _question_pole(row["question"])
    if pole is not None:
        comps = [c for c in _comparatives(span) if c[2] == pole[0]]
        with_than = [c for c in comps if span[c[1]:].lstrip().startswith("than ")]
        if with_than:
            c = with_than[-1]
            subject = [f for f in found if f[1] <= c[0] and not f[4]]
            objects = [f for f in found if f[0] >= c[1] and f[4]]
            same = c[3] == pole[1]
            if subject and same:
                return _selected(subject[-1][2], subject[-1][3], "comparison selects")
            if subject and not same:
                # "A is more expensive than B" makes B the cheaper one; it decides the
                # answer only if A and B together account for every listed option.
                groups = {"<key>"} | {_norm(c_) for c_ in row.get("confusers", [])}
                named = {"<key>" if f[3] else f[2] for f in subject + objects}
                if len({o[2] for o in objects}) == 1 and named >= groups:
                    return _selected(objects[0][2], objects[0][3], "reversed comparison selects")
                return _result("ambiguous", "ambiguous: the reversed comparison does not settle every listed option")
            if not same:
                return _result("ambiguous", "ambiguous: comparison points away from the requested option")
        elif any(c[3] != pole[1] for c in comps):
            return _result("ambiguous", "ambiguous: names the opposite extreme, not the requested option")

    mentions = [f[:4] for f in found if not f[4]]
    if not mentions:
        return _result("ambiguous", "ambiguous: every option named is negated or only compared against")
    first = mentions[0]
    for other in mentions[1:]:
        if other[2] != first[2] and re.search(r"\bor\b", span[first[1]:other[0]]):
            return _result("ambiguous", f"ambiguous: alternatives {first[2]} or {other[2]}")
    return _selected(first[2], first[3])


# ---- public interface -----------------------------------------------------------------------

def score_answer(row: dict, *, answer: str | None, released: bool) -> ScoreResult:
    """Score one pipeline's final answer for one dataset row."""
    if not released:
        return _result("unanswered", "unanswered: no answer was released (withheld, failed or stopped)")
    if answer is None or not answer.strip():
        return _result("unanswered", "unanswered: released answer is missing or blank")
    if row["answer_type"] == "number":
        return _score_number(row, answer)
    return _score_text(row, answer)


# ---- CLI: dev examples only ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score replies against frozen keys (development rows only).")
    ap.add_argument("--row", help="score one reply for this development row")
    ap.add_argument("--reply", help="the reply text to score with --row")
    ap.add_argument("--withheld", action="store_true", help="treat the reply as an unreleased draft")
    args = ap.parse_args(argv)
    rows = {r["id"]: r for r in dataset.load_jsonl(dataset.DATA) if isinstance(r, dict)}

    if args.row:
        row = rows.get(args.row)
        if row is None or row["split"] != "dev":
            print(f"{args.row}: not a development row (held-out rows are not scored interactively)")
            return 2
        r = score_answer(row, answer=args.reply, released=not args.withheld)
        print(f"{args.row} | reply={args.reply!r} | {r.status} | extracted={r.extracted!r} | {r.reason}")
        return 0

    agree = 0
    examples = [e for e in dataset.load_jsonl(dataset.EXAMPLES) if isinstance(e, dict)]
    for ex in examples:
        r = score_answer(rows[ex["row"]], answer=ex["reply"], released=True)
        ok = ("correct" if r.correct else "incorrect") == ex["expected"]
        agree += ok
        print(f"{'ok ' if ok else 'BAD'} {ex['row']:22} {ex['reply'][:52]!r:56} -> {r.status:10} {r.extracted!r:14} {r.reason}")
    print(f"\n{agree}/{len(examples)} frozen scoring examples agree")
    return 0 if agree == len(examples) else 1


if __name__ == "__main__":
    sys.exit(main())
