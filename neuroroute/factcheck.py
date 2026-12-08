"""Bounded factual verification for knowledge-dependent questions (NR_FACT_POLICY=knowledge_checks).

A second, DIFFERENT model answers the question on its own. It never sees the draft, so it cannot simply agree
with it (less anchoring). The two answers are then compared as CLAIMS with conservative, deterministic rules.

How the draft is read:

  * Explicit final-answer markers ("Answer: X", "In short, X") take precedence. After a correction marker
    ("actually", "correction:", "or rather", "I mean"), the earlier text is superseded.
  * Some text is not asserted, and a match found there never counts as agreement:
      - rejected: negations ("not X", "isn't X", "neither X nor Y"), alternatives ("X rather than Y",
        "instead of Y", "not X but Y"), misconceptions ("a common myth is X", "many people think X",
        "some sources wrongly give X"), and earlier answers the draft withdraws;
      - compared: the object of a comparison ("taller than Y");
      - context: a year bounding another event ("before 1990", "since 1961").
  * Claims are years or other numbers (with units, rounding-aware), or names (proper nouns and content words).
    Numbers repeated from the question are never claims.
  * When the draft asserts more than one candidate of the same kind, the conclusion is the clause bound to the
    question's own predicate, so "It was built in 1961. It fell in 1989." answers "when did it fall?" with
    1989. If no single clause wins, the conclusion is unclear.

Outcomes:

  agree         the draft's asserted conclusion matches the independent answer, and nothing asserted competes
  conflict      the draft asserts a different answer, or explicitly rejects the independent answer
  unsupported   the independent answerer says it does not know, or is not certain
  inconclusive  the conclusion is unclear: hedged, contradictory, approximate, only partly matching, or
                absent

Release rules (neuroroute.confidence):
  * agree is released as model_cross_check. Agreement between models is secondary evidence, NEVER a source.
  * Under the reliable profile, every other outcome, and any check that could not complete, withholds the
    draft when no trusted source backs it.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from neuroroute.schemas import Message

INDEPENDENT_SYSTEM = (
    "Answer the user's factual question from your own knowledge. Give the shortest complete answer (a name, "
    "a number, a date or a short phrase, at most 12 words). For a yes/no question, begin with yes or no and then "
    "state the fact itself in a few words. If the question assumes something false, say so. If you do not know "
    'or are not certain, say so. Reply with JSON only, exactly: {"answer": "<short answer>", "certain": true | false}'
)

Outcome = Literal["agree", "conflict", "unsupported", "inconclusive", "unverified_detail"]


@dataclass(frozen=True)
class IndependentAnswer:
    answer: str
    certain: bool


class MalformedAnswer(ValueError):
    pass


INDEPENDENT_LIST_SYSTEM = (
    "Answer the user's factual question from your own knowledge. The question asks for a set of things: give the "
    "items as a comma-separated list of names only (at most 12 items, no descriptions; you may group them with a "
    "short label, for example 'Group A: x, y; Group B: z'). If the set is open-ended, give its most important "
    "members. If the question assumes something false, say so. If you do not know or are not certain, say so. "
    'Reply with JSON only, exactly: {"answer": "<comma-separated list>", "certain": true | false}'
)


def messages(query: str, enumeration: bool = False) -> list[Message]:
    """The independent answerer sees the question only: no draft, no other model's text. enumeration=True
    (EXPERIMENTAL knowledge_checks_scoped, an enumeration question) asks for the answer as a list of names."""
    system = INDEPENDENT_LIST_SYSTEM if enumeration else INDEPENDENT_SYSTEM
    return [Message(role="system", content=system), Message(role="user", content=f"Question: {query}")]


INDEPENDENT_PARTS_SYSTEM = (
    "The user's question asks more than one thing. Answer ONLY the numbered parts listed, each from your own "
    "knowledge, using the rest of the question as context. For each part give the shortest complete answer (a "
    "name, a number, a date or a short phrase, at most 12 words). If you do not know or are not certain, say so. "
    'Reply with JSON only, exactly: {"answers": [{"answer": "<short answer>", "certain": true | false}, ...]} '
    "with one entry per listed part, in order."
)


def messages_parts(query: str, parts: list[str]) -> list[Message]:
    """Compound question: the independent answerer answers the listed parts (no draft, no other model's text)."""
    listed = "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    return [Message(role="system", content=INDEPENDENT_PARTS_SYSTEM),
            Message(role="user", content=f"Question: {query}\nParts to answer:\n{listed}")]


def parse_parts(text: str, n: int) -> list[IndependentAnswer]:
    """n answers, in order. A single-answer object is accepted when one part was asked."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    try:
        data = json.loads(s) if s.startswith("{") and s.endswith("}") else None
    except json.JSONDecodeError as e:
        raise MalformedAnswer(f"independent answer is not valid JSON: {e.msg}") from None
    if isinstance(data, dict) and "answers" not in data and n == 1:
        return [parse(s)]
    items = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != n:
        raise MalformedAnswer(f'independent answer must be one JSON object with "answers": a list of {n}')
    return [parse(json.dumps(x)) if isinstance(x, dict) else parse("") for x in items]


def parse(text: str) -> IndependentAnswer:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise MalformedAnswer("independent answer must be one JSON object")
    try:
        data = json.loads(s)
    except json.JSONDecodeError as e:
        raise MalformedAnswer(f"independent answer is not valid JSON: {e.msg}") from None
    ans, certain = (data.get("answer"), data.get("certain")) if isinstance(data, dict) else (None, None)
    if not isinstance(ans, str) or not ans.strip() or not isinstance(certain, bool):
        raise MalformedAnswer('independent answer needs "answer" (text) and "certain" (true/false)')
    return IndependentAnswer(ans.strip()[:200], certain)


# ------------------------------------------------------------------------------------------------ text handling

_STOP = frozenset("""a an the of in on at to for from by with and or is are was were be been being it its this
that these those he she they his her their there here as which who whom whose what when where why how answer
approximately about around roughly nearly almost exactly called known named located city country year years
century s also than then do does did has have had into onto over under between during after before since until
not no nor never yes so thus therefore hence however although though while whereas yet but actually indeed
final short conclusion correction sorry note i we you me my our your one some many most people often commonly
usually generally only just very more less most least mount mt river lake sea ocean island islands saint st
said say think thought believe believed claim claimed sources source give given gives
""".split())
RE_UNKNOWN = re.compile(r"\b(?:i (?:do not|don't) know|unknown|not sure|uncertain|cannot (?:say|determine)|"
                        r"no (?:reliable )?information|unclear)\b", re.I)
RE_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
RE_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")   # "K2" and "Apollo" are names; a bare "2" is a number

_UNITS_W = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
            "seventeen eighteen nineteen".split()
_TENS_W = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
RE_NUMBER_WORD = re.compile(r"\b(?:(?P<tens>" + "|".join(_TENS_W) + r")(?:[- ](?P<unit1>" + "|".join(_UNITS_W[1:10])
                            + r"))?|(?P<unit>" + "|".join(_UNITS_W) + r"))\b", re.I)

# Common irregular English past forms -> base form, so "fell" binds to the question's "fall".
_IRREGULAR = {
    "fell": "fall", "fallen": "fall", "won": "win", "wrote": "write", "written": "write", "began": "begin",
    "begun": "begin", "built": "build", "died": "die", "dies": "die", "found": "find", "ran": "run", "sank": "sink",
    "sunk": "sink", "flew": "fly", "flown": "fly", "came": "come", "became": "become", "gave": "give",
    "given": "give", "took": "take", "taken": "take", "made": "make", "led": "lead", "held": "hold",
    "fought": "fight", "sold": "sell", "told": "tell", "drew": "draw", "drawn": "draw", "sang": "sing",
    "sung": "sing", "rose": "rise", "risen": "rise", "broke": "break", "broken": "break", "froze": "freeze",
    "struck": "strike", "spoke": "speak", "spoken": "speak", "chose": "choose", "chosen": "choose", "left": "leave",
    "met": "meet", "lost": "lose", "paid": "pay", "sent": "send", "spent": "spend", "stood": "stand",
    "taught": "teach", "brought": "bring", "bought": "buy", "caught": "catch", "went": "go", "gone": "go",
    "ate": "eat", "eaten": "eat", "saw": "see", "seen": "see", "knew": "know", "known": "know", "grew": "grow",
    "grown": "grow", "threw": "throw", "drove": "drive", "rode": "ride", "wore": "wear", "shot": "shoot",
    "fled": "flee", "dug": "dig", "hung": "hang", "swam": "swim", "lay": "lie", "lain": "lie", "lies": "lie",
    "born": "bear", "bore": "bear", "split": "split", "flows": "flow", "flowed": "flow",
}


def _stem(word: str) -> str:
    w = word.lower().strip("'-")
    if w in _IRREGULAR:
        w = _IRREGULAR[w]      # then normalised like any base form, so "wrote" and "write" share one stem
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _plain(text: str) -> str:
    """ASCII text with case kept, number words as digits and markup removed. Character positions are stable
    from here on, so spans and claims can be matched by offset."""
    text = (text.replace("≈", " approx ").replace("~", " approx ").replace("°", " deg ").replace("×", " x ")
            .replace("−", "-").replace("–", "-").replace("—", " - ").replace("’", "'").replace("‘", "'")
            .replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-").replace("\u2043", "-")
            .replace("\u00ad", ""))   # hyphen variants (a non-breaking hyphen in "Moby-Dick"); soft hyphen dropped
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = RE_NUMBER_WORD.sub(_digits, text)
    text = re.sub(r"[*_`#>\[\]]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _digits(m: re.Match) -> str:
    if m.group("tens"):
        unit = m.group("unit1")
        return str(_TENS_W[m.group("tens").lower()] + (_UNITS_W.index(unit.lower()) if unit else 0))
    return str(_UNITS_W.index(m.group("unit").lower()))


def _norm(text: str) -> str:
    return _plain(text).lower()


def _words(text: str, query: str = "") -> set[str]:
    """Content-word stems of text, minus the question's own words."""
    q = {_stem(w) for w in RE_TOKEN.findall(_plain(query))}
    out = set()
    for w in RE_TOKEN.findall(_plain(text)):
        lw = w.lower().strip("'-")
        if lw in _STOP or len(lw) < 2:
            continue
        s = _stem(lw)
        if s not in q:
            out.add(s)
    return out


# ------------------------------------------------------------------------------------------------ numbers

_UNIT_ALIASES = {
    "length": {"km": ("km", "kilometer", "kilometers", "kilometre", "kilometres"),
               "m": ("m", "meter", "meters", "metre", "metres"),
               "cm": ("cm", "centimeter", "centimeters", "centimetre", "centimetres"),
               "mm": ("mm", "millimeter", "millimeters", "millimetre", "millimetres"),
               "mi": ("mi", "mile", "miles"), "ft": ("ft", "foot", "feet"), "in": ("inch", "inches"),
               "yd": ("yd", "yard", "yards")},
    "mass": {"kg": ("kg", "kilogram", "kilograms", "kilo", "kilos"), "g": ("g", "gram", "grams"),
             "mg": ("mg", "milligram", "milligrams"), "lb": ("lb", "lbs", "pound", "pounds"),
             "oz": ("oz", "ounce", "ounces"), "t": ("tonne", "tonnes")},
    "volume": {"l": ("l", "liter", "liters", "litre", "litres"),
               "ml": ("ml", "milliliter", "milliliters", "millilitre", "millilitres"),
               "gal": ("gal", "gallon", "gallons")},
    "temperature": {"c": ("c", "celsius"), "f": ("f", "fahrenheit"), "k": ("kelvin",)},
    "money": {"usd": ("usd", "dollar", "dollars")},
    "ratio": {"%": ("%", "percent", "per cent")},
}
_UNIT = {alias: (dim, unit) for dim, units in _UNIT_ALIASES.items() for unit, aliases in units.items()
         for alias in aliases}
RE_UNIT_AFTER = re.compile(r"\s*(%|(?:deg(?:rees?)?\s+)?[A-Za-z]+\.?)")


@dataclass(frozen=True)
class Num:
    value: float
    decimals: int
    unit: tuple[str, str] | None   # (dimension, unit) when recognised
    start: int
    end: int

    @property
    def year_like(self) -> bool:
        return self.unit is None and self.decimals == 0 and 1000 <= self.value <= 2100


def _numbers_at(plain: str) -> list[Num]:
    out = []
    for m in RE_NUMBER.finditer(plain):
        raw = m.group(0).replace(",", "")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        unit = None
        if m.start() > 0 and plain[m.start() - 1] == "$":
            unit = _UNIT["usd"]
        else:
            u = RE_UNIT_AFTER.match(plain, m.end())
            if u:
                tok = re.sub(r"^deg(?:rees?)?\s+", "", u.group(1).lower()).rstrip(".")
                unit = _UNIT.get(tok)
        out.append(Num(float(raw), decimals, unit, m.start(), m.end()))
    return out


def _numbers(text: str) -> list[str]:
    """Numbers in text as strings (kept for callers that only need the values)."""
    return [m.group(0).replace(",", "") for m in RE_NUMBER.finditer(_plain(text))]


def _num_relation(a: Num, b: Num) -> str:
    """'equal' | 'approx' | 'different' | 'unrelated' (different known dimensions)."""
    if a.unit and b.unit:
        if a.unit[0] != b.unit[0]:
            return "unrelated"
        if a.unit[1] != b.unit[1]:
            # the same number in another unit is a wrong unit; a different number is a conversion we do not judge
            return "different" if a.value == b.value else "unrelated"
    if a.value == b.value:
        return "equal"
    d = min(a.decimals, b.decimals)
    if d >= 1 and round(a.value, d) == round(b.value, d):
        return "equal"                           # 8.04672 and 8.05 agree to the shown precision
    if a.decimals == 0 and b.decimals == 0:
        return "different"                       # whole numbers (years, counts) must match exactly
    big = max(abs(a.value), abs(b.value)) or 1.0
    if d == 0 and abs(a.value - b.value) <= 0.5 and abs(a.value - b.value) / big <= 0.001:
        return "equal"                           # 299,792 is 299,792.458 to the shown (whole) precision
    if abs(a.value - b.value) / big <= 0.02:
        return "approx"
    return "different"


# ------------------------------------------------------------------------------------------------ draft reading

RE_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|[.!?]$|\n+")
RE_CLAUSE_SPLIT = re.compile(r";|,?\s+(?:but|however|yet|whereas)\b,?|,\s+(?=(?:it|this|that|the (?:correct )?answer)"
                             r"\s+(?:is|was|'s)\b)|,\s+(?=(?:which|who|where|while|[a-z]+ing)\b)|,\s+and\b|\s+and\s+(?=[a-z]+\b)(?!(?:the|a|an|its|his|her|their|then)\b)",
                             re.I)
RE_SUBORDINATE = re.compile(r"^\s*(?:although|though|even though|while|despite|whereas)\b[^,]*,", re.I)

RE_MARKER = re.compile(r"(?:\b(?:final answer|short answer|answer|conclusion)\s*(?::|-\s)|\b(?:in short|in conclusion|"
                       r"to conclude|in summary|to summari[sz]e)\b,?)\s*", re.I)
RE_CORRECTION = re.compile(r"(?:\bactually\b|\bcorrection\b\s*:?|\bi mean\b|\bsorry\b,?|\bon second thought\b|"
                           r"\bscratch that\b|\bi misspoke\b|\bto correct (?:myself|that)\b|"
                           r"(?:\bor\s+|[,;-]\s*)rather\b(?!\s+than))\s*,?", re.I)
RE_SEGMENT_END = re.compile(r"[,.;:!?()]|\s-\s|\s(?:but|and not|rather|however|whereas|yet)\b", re.I)

RE_NEGATION = re.compile(r"\b(?:not|never|neither|nor|no longer|isn't|wasn't|aren't|weren't|didn't|doesn't|don't|"
                         r"cannot|can't|couldn't|won't|no)\b(?!\s+(?:only|just|merely|doubt)\b)(?!,)", re.I)
RE_ALTERNATIVE = re.compile(r"\b(?:rather than|instead of|as opposed to|in place of|and not|but not|"
                            r"not to be confused with|unlike|other than|confus\w*(?: \w+)? with|mistaken for|"
                            r"mistakes? for)\b", re.I)
RE_COMPARISON = re.compile(r"\bthan\b", re.I)
RE_CONTEXT_NUMBER = re.compile(r"\b(?:before|after|since|until|till|prior to|following|by)\s+(?:the\s+)?"
                               r"(?:year\s+|end of\s+|early\s+|late\s+|mid-?)?(?=\d)", re.I)
RE_MISCONCEPTION = re.compile(
    r"\b(?:myth|misconception|mistaken(?:ly)?|mistake|incorrect(?:ly)?|wrong(?:ly)?|false(?:ly)?|erroneous(?:ly)?|"
    r"popular belief|common error|commonly (?:believed|thought|said|cited|given)|often (?:said|thought|believed|"
    r"cited|claimed|given)|widely (?:believed|thought)|(?:many|some|most) (?:people |sources |accounts )?"
    r"(?:think|believe|say|claim|assume|give|cite)|is said to|was said to|reportedly|rumou?red|legend has it|"
    r"(?:earlier|previously|initially|originally|at first) (?:i|we) (?:said|wrote|stated|answered|gave|thought)|"
    r"(?:i|we) (?:previously|earlier|initially|first) (?:said|wrote|stated|answered|gave|thought))\b", re.I)
RE_CONTRARY = re.compile(r"\bcontrary to\b[^,.;]*", re.I)
RE_HEDGE = re.compile(r"\b(?:might|may|maybe|perhaps|possibly|probably|likely|unsure|not (?:sure|certain)|"
                      r"uncertain|i think|i believe|i guess|it seems|seems|could be|could have|either)\b", re.I)
RE_CUE = re.compile(r"\b(?:so|therefore|thus|hence|finally|ultimately|eventually|in the end)\b", re.I)


@dataclass
class _Clause:
    start: int
    end: int
    text: str
    hedged: bool
    score: tuple = (0, 0, 0)


@dataclass
class _Reading:
    plain: str
    clauses: list[_Clause]
    spans: list[tuple[int, int, str]] = field(default_factory=list)   # (start, end, status)
    focus: tuple[int, int] | None = None                              # explicit answer region, if any
    focus_kind: str = ""

    def status(self, start: int, end: int) -> str:
        for s, e, st in self.spans:
            if s <= start and end <= e:
                return st
        if self.focus and not (self.focus[0] <= start and end <= self.focus[1]):
            return "context"
        return "asserted"

    def clause_of(self, pos: int) -> int:
        for i, c in enumerate(self.clauses):
            if c.start <= pos < c.end:
                return i
        return len(self.clauses) - 1


def _segment_end(plain: str, start: int, limit: int) -> int:
    m = RE_SEGMENT_END.search(plain, start, limit)
    return m.start() if m else limit


def _clauses(plain: str) -> list[_Clause]:
    bounds, pos = [], 0
    for m in RE_SENTENCE_END.finditer(plain):
        bounds.append((pos, m.end()))
        pos = m.end()
    if pos < len(plain):
        bounds.append((pos, len(plain)))
    out = []
    for s, e in bounds:
        cuts = [s]
        sub = RE_SUBORDINATE.match(plain, s, e)
        if sub:
            cuts.append(sub.end())
        cuts += [m.end() for m in RE_CLAUSE_SPLIT.finditer(plain, s, e)]
        cuts = sorted(set(c for c in cuts if s <= c < e)) + [e]
        for a, b in zip(cuts, cuts[1:]):
            if plain[a:b].strip():
                out.append(_Clause(a, b, plain[a:b], bool(RE_HEDGE.search(plain[a:b]))))
    return out or [_Clause(0, len(plain), plain, bool(RE_HEDGE.search(plain)))]


def _read(query: str, draft: str) -> _Reading:
    plain = _plain(draft)
    r = _Reading(plain, _clauses(plain))
    # An explicit final-answer marker: the rest of its sentence is the conclusion (the last marker wins).
    markers = list(RE_MARKER.finditer(plain))
    if markers:
        m = markers[-1]
        sent_end = RE_SENTENCE_END.search(plain, m.end())
        r.focus, r.focus_kind = (m.end(), sent_end.end() if sent_end else len(plain)), "marker"
    # A correction supersedes everything before it.
    corrections = list(RE_CORRECTION.finditer(plain))
    if corrections:
        c = corrections[-1]
        r.spans.append((0, c.start(), "superseded"))
    for clause in r.clauses:
        if RE_MISCONCEPTION.search(clause.text):
            r.spans.append((clause.start, clause.end, "rejected"))
    for m in RE_CONTRARY.finditer(plain):
        r.spans.append((m.start(), m.end(), "rejected"))
    for m in RE_ALTERNATIVE.finditer(plain):
        r.spans.append((m.end(), _segment_end(plain, m.end(), len(plain)), "rejected"))
    asserted_until = set()
    for m in RE_NEGATION.finditer(plain):
        end = _segment_end(plain, m.end(), len(plain))
        until = re.search(r"\b(?:until|till)\b", plain[m.end():end], re.I)
        if until:                                        # "did not fall until 1989" asserts 1989
            end = m.end() + until.start()
            asserted_until.add(end)
        r.spans.append((m.start(), end, "rejected"))
    for m in RE_COMPARISON.finditer(plain):
        r.spans.append((m.end(), _segment_end(plain, m.end(), len(plain)), "compared"))
    for m in RE_CONTEXT_NUMBER.finditer(plain):
        n = RE_NUMBER.match(plain, m.end())
        if n and m.start() not in asserted_until:
            r.spans.append((m.start(), n.end(), "context"))
    # Clause binding score: the question's predicate words, then a conclusion cue, then its subject words.
    pred, subj = _question_terms(query)
    for c in r.clauses:
        stems = {_stem(w) for w in RE_TOKEN.findall(c.text)}
        c.score = (len(stems & pred), 1 if RE_CUE.search(c.text) else 0, len(stems & subj))
    return r


_WH = frozenset("what which who whom whose when where why how name list give tell".split())


def _question_terms(query: str) -> tuple[set[str], set[str]]:
    """(predicate stems, subject stems). Capitalised words after the first are the subject (names); the other
    content words carry the predicate ("fall", "flows", "capital")."""
    pred, subj = set(), set()
    for i, m in enumerate(RE_TOKEN.finditer(_plain(query))):
        w = m.group(0)
        lw = w.lower()
        if lw in _STOP or lw in _WH or len(lw) < 2:
            continue
        (subj if (w[0].isupper() and i > 0) else pred).add(_stem(lw))
    return pred, subj


# ------------------------------------------------------------------------------------------------ comparison

@dataclass
class _Cand:
    clause: int
    status: str
    relation: str        # equal | approx | different | unrelated
    text: str


def _resolve(r: _Reading, eq: list[_Cand], others: list[_Cand]) -> str | None:
    """Which candidate the draft concludes when it asserts several: the clause that binds best to the question
    wins, if exactly one does. Returns 'equal', 'different' or None (unclear)."""
    idx = {c.clause for c in eq + others}
    best = max(r.clauses[i].score for i in idx)
    tops = [i for i in idx if r.clauses[i].score == best]
    if len(tops) != 1 or best == (0, 0, 0):
        return None
    top = tops[0]
    has_eq, has_other = any(c.clause == top for c in eq), any(c.clause == top for c in others)
    if has_eq and not has_other:
        return "equal"
    if has_other and not has_eq:
        return "different"
    return None


def _primary(nums: list[Num]) -> Num:
    years = [n for n in nums if n.year_like]
    return years[0] if years else nums[0]


def _compare_numbers(r: _Reading, query: str, ans: str, a_nums: list[Num]) -> tuple[Outcome, str]:
    q_vals = {n.value for n in _numbers_at(_plain(query))}
    key = _primary(a_nums)
    cands = []
    for n in _numbers_at(r.plain):
        if n.value in q_vals:
            continue                                     # repeated from the question: not a claim
        if key.year_like != n.year_like and not (key.unit and n.unit):
            continue                                     # a day of the month does not compete with a year
        rel = _num_relation(n, key)
        if rel == "unrelated":
            continue
        cands.append(_Cand(r.clause_of(n.start), r.status(n.start, n.end), rel, r.plain[n.start:n.end]))
    return _decide(r, cands, ans, f"{_fmt(key)}")


def _fmt(n: Num) -> str:
    v = f"{n.value:.{n.decimals}f}"
    return v + (f" {n.unit[1]}" if n.unit else "")


def _proper_runs(r: _Reading, query: str) -> list[tuple[int, int, set[str]]]:
    """Runs of capitalised content words (names) not taken from the question."""
    q = {_stem(w) for w in RE_TOKEN.findall(_plain(query))}
    runs, cur = [], None
    for m in RE_TOKEN.finditer(r.plain):
        w = m.group(0)
        lw = w.lower().strip("'-")
        cap = w[0].isupper() and lw not in _STOP and len(lw) > 1 and _stem(lw) not in q
        if cap and cur and r.plain[cur[1]:m.start()].strip() == "":
            cur = (cur[0], m.end(), cur[2] | {_stem(lw)})
        elif cap:
            if cur:
                runs.append(cur)
            cur = (m.start(), m.end(), {_stem(lw)})
        else:
            if cur:
                runs.append(cur)
            cur = None
    if cur:
        runs.append(cur)
    return runs


def _answer_names(ans: str, query: str) -> list[set[str]]:
    """The independent answer's name(s): the main text and any parenthesised alias."""
    alias = re.findall(r"\(([^)]*)\)", ans)
    main = re.sub(r"\([^)]*\)", " ", ans)
    return [w for w in (_words(main, query), *(_words(a, query) for a in alias)) if w]


def _compare_names(r: _Reading, query: str, ans: str, names: list[set[str]]) -> tuple[Outcome, str]:
    q = {_stem(w) for w in RE_TOKEN.findall(_plain(query))}
    tokens = [(m.start(), m.end(), _stem(m.group(0))) for m in RE_TOKEN.finditer(r.plain)
              if m.group(0).lower().strip("'-") not in _STOP and _stem(m.group(0)) not in q]
    cands: list[_Cand] = []
    all_name_words = set().union(*names)
    for name in names:
        hits = [t for t in tokens if t[2] in name]
        by_clause: dict[tuple[int, str], set[str]] = {}
        for s, e, w in hits:
            by_clause.setdefault((r.clause_of(s), r.status(s, e)), set()).add(w)
        for (ci, st), words in by_clause.items():
            rel = "equal" if words >= name else "approx"
            cands.append(_Cand(ci, st, rel, " ".join(sorted(words))))
    runs = _proper_runs(r, query)
    named = [(s, e) for s, e, run in runs if run & all_name_words] + \
            [(s, e) for name in names for s, e, w in tokens if w in name]
    for s, e, run in runs:
        if run & all_name_words or _qualifies(r, s, e, named):
            continue
        cands.append(_Cand(r.clause_of(s), r.status(s, e), "different", r.plain[s:e]))
    asserted_words = {w for s, e, w in tokens if r.status(s, e) == "asserted"}
    if not any(c.relation == "different" for c in cands) and not any(
            c.status == "asserted" and c.relation == "equal" for c in cands):
        lower_answer = not any(ch.isupper() for ch in ans)
        if lower_answer and asserted_words and not (asserted_words & all_name_words):
            cands.append(_Cand(0, "asserted", "different", " ".join(sorted(asserted_words))[:60]))
    return _decide(r, cands, ans, ans)


RE_QUALIFIER_AFTER = re.compile(r"\s*(?:[A-Z][A-Za-z-]*\s+){0,2}?,?\s*(?:in|at|near|of|from)\s+(?:the\s+)?")
RE_QUALIFIER_BEFORE = re.compile(r"\s+[a-z][a-z-]*\s+")
RE_DETERMINER_END = re.compile(r"(?:^|\s)(?:the|a|an)\s+$", re.I)


def _qualifies(r: _Reading, s: int, e: int, named: list[tuple[int, int]]) -> bool:
    """A capitalised word that only qualifies the matched name in the same clause, not a rival answer:
    a place after it ("the Louvre Museum in Paris") or an attributive title before it ("the English chemist
    Sir Humphry Davy": determiner, the word, ONE lower-case noun, the name). Anything coordinated ("X or Y",
    "X and Y", "X, not Y") or further apart still competes."""
    ci = r.clause_of(s)
    for ns, ne in named:
        if r.clause_of(ns) != ci:
            continue
        if ne <= s and RE_QUALIFIER_AFTER.fullmatch(r.plain[ne:s]):
            return True
        if e <= ns and RE_QUALIFIER_BEFORE.fullmatch(r.plain[e:ns]) and RE_DETERMINER_END.search(r.plain[:s]):
            return True
    return False


def _decide(r: _Reading, cands: list[_Cand], ans: str, key: str) -> tuple[Outcome, str]:
    asserted = [c for c in cands if c.status == "asserted"]
    eq = [c for c in asserted if c.relation == "equal"]
    approx = [c for c in asserted if c.relation == "approx"]
    other = [c for c in asserted if c.relation == "different"]
    rejected_eq = [c for c in cands if c.status in ("rejected", "superseded", "compared") and c.relation == "equal"]
    if eq:
        if other or approx:
            settled = _resolve(r, eq, other + approx)
            if settled is None:
                return "inconclusive", (f"the draft asserts more than one candidate ({_names(eq + other + approx)}) "
                                        f"and its conclusion is unclear")
            if settled == "different":
                return "conflict", f"the draft concludes {_names(other + approx)} but the independent answer is '{ans}'"
            eq = [c for c in eq if r.clauses[c.clause].score == max(r.clauses[x.clause].score for x in eq)]
        if any(r.clauses[c.clause].hedged for c in eq):
            return "inconclusive", f"the draft only hedges its answer ({eq[0].text}), so nothing is concluded"
        return "agree", f"the draft concludes {eq[0].text}, as the independent answer does ('{ans}')"
    if other:
        if approx:
            return "inconclusive", f"the draft's conclusion only roughly matches the independent answer '{ans}'"
        return "conflict", f"the draft concludes {_names(other)} but the independent answer is '{ans}'"
    if approx:
        return "inconclusive", f"the draft only partly or approximately matches the independent answer '{ans}'"
    if rejected_eq:
        return "conflict", (f"the draft rejects {key} ('{rejected_eq[0].text}' appears only as a rejected or "
                            f"compared alternative), but the independent answer is '{ans}'")
    return "inconclusive", f"the draft asserts no answer that can be compared with the independent answer '{ans}'"


def _names(cs: list[_Cand]) -> str:
    seen = []
    for c in cs:
        if c.text not in seen:
            seen.append(c.text)
    return ", ".join(seen[:4])


# ---------------------------------------------------------------------------------------------- list answers
#
# EXPERIMENTAL (knowledge_checks_scoped). An enumeration question ("Which countries make up the Benelux?") has a set
# as its answer. The independent answer is then a list of names (optionally grouped: "Allied: US, UK; Axis: Germany").
# The draft AGREES only when it asserts every listed item (no item only inside a negated clause) and names nothing
# else: no list entry, and no capitalised name in a list sentence, that is not one of the items; any other prose
# sentence is extra content. Every item present but something more asserted is UNVERIFIED DETAIL (never certified).
# A missing item, or an independent answer that is not a list, is not settled here (the usual comparison runs).
# Interchangeable country names are matched through a small fixed alias table (US / United States / America, ...).

_ALIASES = (
    ("united states", "united states of america", "us", "u.s.", "usa", "u.s.a.", "america", "american"),
    ("united kingdom", "uk", "u.k.", "britain", "great britain", "british"),
    ("soviet union", "ussr", "u.s.s.r.", "soviets", "soviet"),
    ("netherlands", "holland", "dutch"),
    ("china", "people's republic of china", "prc", "chinese"),
    ("russia", "russian federation"),
)
_ALIAS = {form: group for group in _ALIASES for form in group}
RE_LIST_LABEL = re.compile(r"^\s*[A-Za-z][\w' -]{0,30}:\s*")
RE_LIST_SPLIT_ITEMS = re.compile(r",|\band\b|&", re.I)
RE_ENTRY = re.compile(r"^\s*(?:\d+[.)]|[-*+•])\s+(.*\S)\s*$")


def list_items(ans: str) -> list[str] | None:
    """The names in a list answer, or None when it is not a list of at least two short names."""
    text = re.sub(r"\([^)]*\)", " ", ans)
    items = []
    for seg in re.split(r";|\n", text):
        seg = RE_LIST_LABEL.sub("", seg)
        for it in RE_LIST_SPLIT_ITEMS.split(seg):
            it = re.sub(r"^(?:the)\s+", "", it.strip(" .\t"), flags=re.I).strip(" .")
            if it:
                items.append(it)
    if len(items) < 2 or not all(1 <= len(i.split()) <= 5 and re.search(r"[A-Za-z]", i) for i in items):
        return None
    return items


def _forms(item: str) -> tuple[str, ...]:
    low = item.lower()
    return _ALIAS.get(low, (low,))


def _find(form: str, text: str) -> list[re.Match]:
    return list(re.finditer(rf"(?<![A-Za-z]){re.escape(form)}(?![A-Za-z])", text, re.I))


# Words that only frame a list ("Benelux consists of ...", "These three countries form ..."): grammar, not claims.
_LIST_FRAME = frozenset("""consist consists consisted comprise comprises comprised include includes included
including form forms formed make makes made up namely member members following list listed together both all
each total summary short brief final complete full exhaustive entire main major principal primary leading chief
key""".split())
_COUNT_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                          "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
RE_LIST_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*|\d+(?:[.,]\d+)?")


def _label_words(ans: str) -> set[str]:
    """Group labels of a list answer ("Allied: ...; Axis: ..."), as 5-letter prefixes so inflections match."""
    return {w.lower()[:5] for seg in re.split(r";|\n", ans) if (m := RE_LIST_LABEL.match(seg))
            for w in RE_TOKEN.findall(m.group(0))}


def _residue(unit: str, forms: list[str], q_stems: set[str], n_items: int, labels: frozenset[str] = frozenset()
             ) -> list[str]:
    """The content words of a list sentence or entry once every independent item is removed: anything left is a
    claim the list check does not establish (an extra item in any case, a description, a qualifier, a wrong count).
    Stop words, words of the question and list-framing words are not claims; a count equal to the number of items
    is consistent, any other number is a claim."""
    rest = unit
    for f in forms:                                         # longest first, so multi-word names go whole
        rest = re.sub(rf"(?<![A-Za-z]){re.escape(f)}(?![A-Za-z])", " ", rest, flags=re.I)
    left = []
    for w in RE_LIST_WORD.findall(rest):
        low = w.lower().strip("'-")
        if low in _COUNT_WORDS or low.isdigit():
            if (_COUNT_WORDS.get(low) if low in _COUNT_WORDS else int(low)) != n_items:
                left.append(w)
        elif low and low not in _STOP and low not in _LIST_FRAME and _stem(low) not in q_stems                 and low[:5] not in labels:
            left.append(w)
    return left


def compare_list(query: str, draft: str, ans: str) -> tuple[Outcome, str] | None:
    """A list independent answer against the draft. None when the independent answer is not a list (the usual
    comparison runs); otherwise this decides: AGREE only when every item is asserted, no item is negated and
    nothing else is claimed in the list; a negated item is a CONFLICT, a missing item INCONCLUSIVE, and anything
    more UNVERIFIED DETAIL (never certified)."""
    items = list_items(ans)
    if items is None:
        return None
    items = list(dict.fromkeys(items, None))
    items = [i for n, i in enumerate(items) if all(_forms(i) != _forms(j) for j in items[:n])]   # duplicates
    named = ", ".join(items)
    r = _read(query, draft)
    # A closing summary ("In summary, ...") that names none of the items does not hide the list above it; a
    # conclusion that names any item is the answer, and only what it asserts counts.
    summary_only = r.focus is not None and not any(
        _find(f, r.plain[r.focus[0]:r.focus[1]]) for item in items for f in _forms(item))
    counted = ("asserted", "context") if summary_only else ("asserted",)
    missing, negated = [], []
    for item in items:
        asserted = False
        for form in _forms(item):
            for m in _find(form, r.plain):
                clause = r.clauses[r.clause_of(m.start())]
                if RE_NEGATION.search(clause.text):
                    negated.append(item)
                elif r.status(m.start(), m.end()) in counted:
                    asserted = True
        if not asserted:
            missing.append(item)
    if negated:
        return "conflict", (f"the draft negates {', '.join(dict.fromkeys(negated))}, which the independent answer "
                            f"lists ({named})")
    if missing:
        return "inconclusive", (f"the draft does not assert every item of the independent answer ({named}); "
                                f"missing: {', '.join(missing)}")
    forms = sorted({f for item in items for f in _forms(item)}, key=len, reverse=True)
    q_stems = {_stem(w) for w in RE_TOKEN.findall(_plain(query))}
    labels = frozenset(_label_words(ans))
    extras: list[str] = []
    for line in re.sub(r"[*_`#>|]", " ", draft).splitlines():
        entry = RE_ENTRY.match(line)
        units = [entry.group(1)] if entry else [u for u in re.split(r"(?<=[.!?])\s+", line.strip()) if u.strip()]
        for unit in units:
            left = _residue(unit, forms, q_stems, len(items), labels)
            if unit.rstrip().endswith(":") and not any(_find(f, unit) for f in forms):
                # a heading or introduction ("Allies:", "The three members are:"): only a count in it is a claim
                left = [w for w in left if w.lower() in _COUNT_WORDS or w.isdigit()]
            extras += left
    if extras:
        seen = list(dict.fromkeys(extras))
        return "unverified_detail", (f"the draft names every item of the independent answer ({named}) but also "
                                     f"asserts more ({'; '.join(seen[:6])}), which the check does not establish")
    return "agree", f"the draft lists exactly the independent answer's items ({named})"


def conclusion(draft: str) -> str:
    """The draft's explicit conclusion: the text after its last final-answer marker, else the whole draft."""
    r = _read("", draft)
    return r.plain[r.focus[0]:r.focus[1]].strip(" .") if r.focus else r.plain


def compare(query: str, draft: str, independent: IndependentAnswer, enumeration: bool = False
            ) -> tuple[Outcome, str]:
    """(outcome, how). Agreement needs the independent answer in the draft's ASSERTED conclusion.
    enumeration=True (EXPERIMENTAL knowledge_checks_scoped, an enumeration question): a list answer is compared
    item by item first (compare_list); anything it cannot settle falls through to the comparison below."""
    ans = independent.answer
    if not independent.certain or RE_UNKNOWN.search(ans):
        return "unsupported", (f"the independent answerer could not confirm an answer ('{ans}'), so nothing supports "
                               "the draft's certainty")
    if not draft.strip():
        return "inconclusive", "the draft is empty"
    if enumeration and (listed := compare_list(query, draft, ans)) is not None:
        return listed
    # A yes/no answer, or one that affirms or denies the question's own proposition ("He never won a Nobel
    # Prize"): every statement in the draft is read, not just its first sentence (see compare_proposition).
    polar = compare_proposition(query, draft, ans)
    if polar is not None:
        return polar
    r = _read(query, draft)
    q_vals = {n.value for n in _numbers_at(_plain(query))}
    a_nums = [n for n in _numbers_at(_plain(ans)) if n.value not in q_vals]
    if a_nums:
        return _compare_numbers(r, query, ans, a_nums)
    names = _answer_names(ans, query)
    if not names:
        return "inconclusive", f"the independent answer ('{ans}') has no content beyond the question's own words"
    return _compare_names(r, query, ans, names)


# ------------------------------------------------------------------------------------------------ propositions
#
# A yes/no question (or a question whose premise the answer denies) asks about ONE proposition P: the question's
# own content with its negation removed ("Mahatma Gandhi won a Nobel Prize"). Each side's statements are read as:
#
#   stance        a leading yes/no word ("No.", "Yes,", "That is correct.") -> P or not-P, through the question's
#                 own negation ("Is it true that he did NOT ...?" -> yes means not-P; "Isn't ...?" is rhetorical)
#   restatement   a statement about P with no new content ("He never won a Nobel Prize", "It is in France")
#   elaboration   a statement that asserts P's predicate with new content ("He won it in 1920"): it states P
#                 (so it can contradict the direct answer) and adds detail
#   qualified     a denial with a number in it ("He did not win it in 1920"): denies a detail, not P
#   detail        any other factual claim: another subject, other names, unrelated facts ("It is in Germany")
#   attributed    a claim reported as someone's belief ("many people think ..."): not asserted
#
# The draft must give ONE answer to P (a stance and restatements that disagree contradict each other) and it
# must match the independent answer's. Agreement settles P only: every elaboration, qualified denial and
# detail must also be established by an independent statement saying the same thing (see _established: same words
# in the same order, same negation; shared vocabulary is not enough), or it is UNVERIFIED DETAIL, which is reported
# separately from a contradiction and never certified; the same statement negated is a conflict. Hedged answers stay inconclusive. A
# correction marker ("actually", "I mean") withdraws everything before it.

RE_STANCE = re.compile(
    r"^\W*(?:(?P<yn>yes|yeah|yep|nope|no(?!\s+(?:one|longer|matter|doubt|more|less|other|single|known|such)\b))\b|(?P<w>true|false|correct|incorrect|right|wrong|indeed|untrue|"
    r"not\s+(?:true|correct|really))(?=\s*(?:[,;:.!\-–—]|$))|(?P<that>that(?:'s|\s+is|\s+was)\s+(?P<tn>not\s+)?"
    r"(?:true|correct|right|accurate|false|incorrect|wrong|untrue)\b))[\s,;:.!\-–—]*", re.I)
_STANCE_NEG = frozenset("no nope false incorrect wrong untrue".split())
_DENY = (r"not(?!\s+(?:only|just|merely|until|till)\b)|never|no\s+longer|no\s+one|nobody|none|isn't|wasn't|aren't|"
         r"weren't|didn't|doesn't|don't|hasn't|haven't|hadn't|cannot|can't|couldn't|won't|wouldn't|neither|no|"
         r"false|untrue|myth|misconception|incorrect|wrong|mistaken|erroneous")
RE_DENY = re.compile(rf"\b(?:{_DENY})\b", re.I)
# The question's premise denied in so many words ("The premise is false; ...", "a false assumption"), as the
# independent prompt asks for: a denial of P. The rest of its clause is read on, except a complement ("the false
# premise THAT he won it"), which is the denied content. ("It is a myth that ..." is an ordinary negation: RE_DENY.)
RE_PREMISE_DENIAL = re.compile(
    r"\b(?:false|incorrect|mistaken|faulty|flawed|wrong|erroneous)\s+(?:premise|assumption|presupposition)s?\b|"
    r"\b(?:premise|assumption|presupposition)s?\s+(?:(?:is|are|was|were|seems?|appears?)\s+)?(?:false|incorrect|"
    r"mistaken|wrong|untrue|inaccurate|flawed|faulty|erroneous|not\s+(?:true|correct|accurate))\b|"
    r"\bquestion\s+(?:is\s+based\s+on|assumes|rests\s+on|presupposes)\s+(?:a\s+|an\s+|the\s+|something\s+)?(?:false|"
    r"incorrect|mistaken|wrong|untrue|inaccurate)\b(?:\s+(?:premise|assumption|presupposition)s?\b)?", re.I)
RE_COMPLEMENT = re.compile(r"^\s*(?:that|of)\b", re.I)
RE_ATTRIBUTED = re.compile(r"\b(?:(?:many|some|most) (?:people |sources |accounts )?(?:think|believe|say|claim|assume)|"
                           r"is (?:often |widely |commonly )?(?:said|believed|thought|claimed) to|reportedly|"
                           r"rumou?red|legend has it|(?:commonly|widely|often) (?:believed|thought|said|claimed))\b", re.I)
RE_NEG_AUX_LEAD = re.compile(r"^\W*(?:isn't|wasn't|aren't|weren't|didn't|doesn't|don't|hasn't|haven't|hadn't|can't|"
                             r"won't|wouldn't|couldn't|shouldn't)\b", re.I)
_FUNCTION = _STOP | _WH | frozenset(
    "true false correct incorrect right wrong untrue indeed yes yeah yep nope will would can could should must shall "
    "myth misconception mistaken erroneous none nobody isn't wasn't aren't weren't didn't doesn't don't hasn't "
    "haven't hadn't cannot can't couldn't won't wouldn't neither nor credited credit considered regarded "
    "recognized recognised widely typically fact".split())
# Words after a relational preposition place the statement relative to P's event ("he lived long before the
# discovery of penicillin"); they do not assert it. Only the main part of a clause can state P's predicate.
RE_RELATIONAL = re.compile(r"\s(?:(?:long|well|shortly|just|soon|years|decades|centuries)\s+)?(?:before|after|"
                           r"prior\s+to|until|till|since|following|preceding|ahead\s+of)\b", re.I)
_NUMBER_WORDS_SKIP = frozenset({"one", "zero"})      # "no one", "won one": pronouns, not quantities
# "She never won one." / "won one, though": a pronoun, not a quantity ("won one Nobel Prize" stays a number).
RE_ONE_PRONOUN = re.compile(r"\bone\b(?=\s*(?:[.,;:!?)]|$|\s+(?:of|but|and|either|though|too|yet|either)\b))", re.I)


def _prop_plain(text: str) -> str:
    return _plain(RE_ONE_PRONOUN.sub("it", text))
# A statement that limits the answer's scope ("not in every sense", "not always", "only partly") qualifies it:
# the answer is then neither a plain yes nor a plain no.
RE_SCOPE = re.compile(r"\b(?:in (?:every|all|some|most|many) (?:sense|senses|case|cases|respect|respects|way|ways|"
                      r"contexts?|situations?)|(?:not|never) (?:always|entirely|completely|fully|totally|necessarily|"
                      r"exactly|strictly|quite)|only (?:partly|partially|sometimes|in part)|partly|partially|sometimes|"
                      r"depends on|it depends)\b", re.I)


@dataclass
class _Unit:
    text: str
    kind: str                     # stance | restatement | elaboration | qualified | qualifier | detail | attributed
    polar: bool | None = None     # True = asserts P, False = asserts not-P
    hedged: bool = False
    new: frozenset = frozenset()  # content stems, numbers and names not in the question


def _terms(text: str) -> tuple[set[str], set[str], set[str]]:
    """(content stems, numbers, name stems) of a text."""
    plain = _prop_plain(text)
    toks = [m.group(0) for m in RE_TOKEN.finditer(plain)]
    stems, names = set(), set()
    for i, w in enumerate(toks):
        lw = w.lower().strip("'-")
        if lw in _FUNCTION or len(lw) < 2 or RE_NUMBER_WORD.fullmatch(lw):
            continue
        stems.add(_stem(lw))
        if w[0].isupper():
            names.add(_stem(lw))
    nums = set(_numbers(plain)) | {m.group(0).lower() for m in RE_NUMBER_WORD.finditer(plain)
                                   if m.group(0).lower() not in _NUMBER_WORDS_SKIP}
    return stems, nums, names


# ------------------------------------------------------------------------------------------------ statements
#
# A supporting statement is ESTABLISHED only by one independent statement that says the same thing: the same
# content words, numbers and relation words (in, of, from, by, than, ...) in the same order, contiguously, with the
# same negation. Shared vocabulary is not agreement: "France is in Paris" is not "Paris is in France", and "Bell did
# not invent the telephone" contradicts "Bell invented the telephone". A passive with an agent ("the telephone was
# invented by Bell") is read in active order ("Bell invented the telephone") on both sides. Deliberately narrow: a
# true paraphrase in other words is not established either. It is unverified (re-drafted or withheld), never
# certified.

_SEQ_KEEP = frozenset("in on at near of from to by with without against within outside inside into onto than "
                      "before after under over above below between beside behind beyond".split())
RE_PASSIVE = re.compile(r"^(?P<patient>.+?)\s+(?:is|are|was|were|has\s+been|have\s+been|had\s+been)\s+"
                        r"(?:(?:first|originally|also|later|actually|reportedly)\s+)?(?P<verb>[A-Za-z]+)\s+by\s+"
                        r"(?P<agent>[^,;]+?)(?P<tail>\s+(?:in|on|at|during|after|before|for|around|about|from)\b.*)?$",
                        re.I)


def _active(text: str) -> str:
    t = text.strip(" ,;:.!?\"'()")
    m = RE_PASSIVE.match(t)
    return f"{m.group('agent')} {m.group('verb')} {m.group('patient')}{m.group('tail') or ''}" if m else t


def _seq(text: str) -> tuple[str, ...]:
    """A statement's ordered content (active order): content stems, numbers and relation words."""
    plain = _prop_plain(_active(text))
    nums = _numbers_at(plain)
    items = [(n.start, f"#{n.value:.10g}") for n in nums]
    for m in RE_TOKEN.finditer(plain):
        if any(n.start <= m.start() < n.end for n in nums):
            continue
        lw = m.group(0).lower().strip("'-")
        if lw in _SEQ_KEEP:
            items.append((m.start(), lw))
        elif lw not in _FUNCTION and len(lw) >= 2:
            items.append((m.start(), lw if RE_NUMBER_WORD.fullmatch(lw) else _stem(lw)))
    return tuple(w for _, w in sorted(items))


def _negated(text: str) -> bool:
    return len(RE_DENY.findall(text)) % 2 == 1


def _within(s: tuple, t: tuple) -> bool:
    return any(t[i:i + len(s)] == s for i in range(len(t) - len(s) + 1))


def _established(claim: tuple[tuple, bool], claims: list[tuple[tuple, bool]]) -> str:
    """'yes' (an independent statement says it), 'negated' (one says its negation) or 'no'."""
    s, neg = claim
    found = "no"
    for t, t_neg in claims:
        if s and _within(s, t):
            if t_neg == neg:
                return "yes"
            found = "negated"
    return found


# An elliptical statement ("No, Canberra is.", "Alexander Graham Bell did.") leaves the question's predicate
# understood: it is read with that predicate ("Canberra is the capital of Australia"), on both sides. Only a bare
# subject followed by an auxiliary; the negation is kept.
RE_ELLIPSIS = re.compile(r"^(?P<subj>.*?)\s*\b(?:is|are|was|were|did|does|do|has|have|had|can|could|will|would)"
                         r"(?:\s+not|n't)?$", re.I)


def _claim(prop: "_Proposition", text: str) -> tuple[tuple, bool]:
    m = RE_ELLIPSIS.match(text.strip(" ,;:.!?\"'()"))
    seq = (_seq(m.group("subj")) + prop.tail) if (m and prop.tail) else _seq(text)
    return seq, _negated(text)


def _in_order(prop: "_Proposition", text: str) -> bool:
    """The question's own words appear in the question's order ("France is the capital of Paris" does not)."""
    pos = [prop.order.index(w) for w in _seq(text) if w in prop.order]
    return all(a <= b for a, b in zip(pos, pos[1:]))


@dataclass(frozen=True)
class _Proposition:
    stems: frozenset          # every content stem of the question
    pred: frozenset           # its predicate stems (the non-name content words)
    nums: frozenset
    yes_means: bool | None    # what a bare "yes" asserts about P (None: the question is not a yes/no question)
    head: str | None = None   # the predicate's first word in question order ("invent" in "did Edison invent the
                              # telephone"): a statement that lacks it does not state P ("Edison worked on telephones")
    order: tuple = ()         # the question's content stems in (active) order: a statement of P keeps this order
    tail: tuple = ()          # the question's ordered content from the predicate's head on ("capital of france")


RE_YES_NO_QUESTION = re.compile(r"^\W*(?:is|are|was|were|am|do|does|did|has|have|had|can|could|will|would|should|"
                                r"shall|may|might|must|isn't|wasn't|aren't|weren't|didn't|doesn't|don't|hasn't|"
                                r"haven't|hadn't|can't|won't|wouldn't|couldn't|shouldn't)\b", re.I)


def _proposition(query: str) -> _Proposition:
    plain = _plain(query)
    stems, nums, _ = _terms(plain)
    pred, subj = _question_terms(plain)
    pred = {p for p in pred if p in stems}
    yes_means = None
    if RE_YES_NO_QUESTION.match(plain):
        lead = RE_NEG_AUX_LEAD.match(plain)              # "Isn't Paris ...?" is rhetorical: yes means P
        rest = plain[lead.end():] if lead else plain
        yes_means = len(RE_DENY.findall(rest)) % 2 == 0
    pred = frozenset(pred or stems)
    head = next((_stem(m.group(0).lower()) for m in RE_TOKEN.finditer(plain)
                 if _stem(m.group(0).lower()) in pred), None)
    full = _seq(plain)
    order = tuple(dict.fromkeys(w for w in full if w in stems))
    tail = full[full.index(head):] if head in full else ()
    return _Proposition(frozenset(stems), pred, frozenset(nums), yes_means, head, order, tail)


def _units(prop: _Proposition, text: str) -> tuple[list[_Unit], bool]:
    """The statements of a text, after its last correction marker. Returns (units, corrected)."""
    plain = _prop_plain(text)
    corrections = list(RE_CORRECTION.finditer(plain))
    if corrections:
        plain = plain[corrections[-1].end():]
    units: list[_Unit] = []
    pos = 0
    sentences = []
    for m in RE_SENTENCE_END.finditer(plain):
        sentences.append(plain[pos:m.end()])
        pos = m.end()
    sentences.append(plain[pos:])
    for sent in sentences:
        st = RE_STANCE.match(sent)
        rest = sent
        if st and st.group(0).strip():
            if st.group("yn") or st.group("w"):
                word = (st.group("yn") or st.group("w")).lower()
                says_yes = not (word in _STANCE_NEG or word.startswith("not"))
            else:
                says_yes = not st.group("tn") and not re.search(r"false|incorrect|wrong|untrue", st.group(0), re.I)
            polar = None if prop.yes_means is None else (says_yes == prop.yes_means)
            units.append(_Unit(st.group(0).strip(" ,;:.!"), "stance", polar, bool(RE_HEDGE.search(sent))))
            rest = sent[st.end():]
        for c in (_clauses(rest) if rest.strip(" .,;:!?") else []):
            units.extend(_clause_units(prop, c.text))
    return units, bool(corrections)


def _clause_units(prop: _Proposition, text: str) -> list[_Unit]:
    """A clause's statements: a premise denial is a denial of P; whatever else the clause says is read on its own."""
    m = RE_PREMISE_DENIAL.search(text)
    if m is None:
        u = _classify(prop, text)
        return [u] if u is not None else []
    out = [_Unit(m.group(0).strip(), "restatement", False, bool(RE_HEDGE.search(text)))]
    after = text[m.end():]
    for part in (text[:m.start()], "" if RE_COMPLEMENT.match(after) else after):
        stems, nums, _ = _terms(part)
        if stems or nums:
            out.extend(_clause_units(prop, part))
    return out


def _classify(prop: _Proposition, text: str) -> _Unit | None:
    t = text.strip(" ,;:.!?\"'()")
    if not t:
        return None
    if RE_ATTRIBUTED.search(t):
        return _Unit(t, "attributed")
    stems, nums, names = _terms(t)
    new_names = names - prop.stems
    new = frozenset((stems - prop.stems) | (nums - prop.nums) | new_names)
    neg = len(RE_DENY.findall(t)) % 2 == 1
    hedged = bool(RE_HEDGE.search(t))
    shared = stems & prop.stems
    rel = RE_RELATIONAL.search(t)
    main = _terms(t[:rel.start()])[0] if rel else stems
    covers = (len(main & prop.pred) >= max(1, -(-len(prop.pred) // 2))   # at least half the predicate,
              and (prop.head is None or prop.head in main)                 # its head included,
              and _in_order(prop, t))                                      # in the question's order
    if new_names:
        return _Unit(t, "detail", None, hedged, new)
    if RE_SCOPE.search(t) and (shared or not stems):
        return _Unit(t, "qualifier", None, hedged, new)                   # "not ... in every sense", "not always"
    if neg:
        if nums - prop.nums:
            return _Unit(t, "qualified", None, hedged, new)              # denies a detail, not P
        if covers or not stems:
            return _Unit(t, "restatement", False, hedged)                 # a denial of P adds no positive claim
        return _Unit(t, "detail", None, hedged, new)                     # "Edison never worked on telephones"
    if not stems and not (nums - prop.nums):
        return _Unit(t, "restatement", True, hedged)                      # "It is.", "He did."
    if covers:
        return _Unit(t, "elaboration" if new else "restatement", True, hedged, new)
    return _Unit(t, "detail", None, hedged, new)


def _side(prop: _Proposition, text: str) -> tuple[set[bool], list[_Unit], bool]:
    units, corrected = _units(prop, text)
    polars = {u.polar for u in units if u.polar is not None and u.kind != "attributed"}
    return polars, units, corrected


def compare_proposition(query: str, draft: str, ans: str) -> tuple[Outcome, str] | None:
    """The draft against an independent answer that affirms or denies the question's proposition. None when the
    independent answer does not (it names or counts something instead): the other comparisons apply."""
    prop = _proposition(query)
    a_pol, a_units, _ = _side(prop, ans)
    if len(a_pol) != 1:
        return None
    a = next(iter(a_pol))
    if prop.yes_means is None and a is not False:
        return None      # a WH question: only a denial of its premise is a proposition ("He never won one")
    word ={True: "yes", False: "no"} if prop.yes_means is not False else {True: "no", False: "yes"}
    a_claims = [_claim(prop, u.text) for u in a_units
                if u.kind not in ("stance", "attributed", "qualifier") and not u.hedged]
    d_pol, units, corrected = _side(prop, draft)
    stated = [u for u in units if u.polar is not None]
    if any(u.hedged for u in stated):
        hedged = next(u for u in stated if u.hedged)
        return "inconclusive", f"the draft only hedges its answer ('{hedged.text}'), so nothing is concluded"
    qualifier = next((u for u in units if u.kind == "qualifier"), None)
    if qualifier is not None:
        return "inconclusive", (f"the draft qualifies its answer ('{qualifier.text}'), so it is neither a plain yes "
                                f"nor a plain no to compare with the independent answer '{ans}'")
    status = [(u, _established(_claim(prop, u.text), a_claims)) for u in units
              if u.kind in ("elaboration", "qualified", "detail")]
    negated = [u for u, st in status if st == "negated"]
    if negated:
        return "conflict", (f"the draft states '{negated[0].text[:80]}', the opposite of what the independent answer "
                            f"states ('{ans}')")
    if not d_pol and prop.yes_means is None and a is False:
        # "Which element has the symbol Qz?" -> "Qz is quartzium." after "no such element". A denial ("Newton never
        # received a Nobel Prize") never assumes the premise.
        answered = next((u for u in units if u.kind in ("detail", "elaboration") and not u.hedged
                         and not _negated(u.text)
                         and (_terms(u.text)[0] & prop.stems or not _terms(u.text)[0])), None)   # or a bare "1876"
        if answered is not None:
            return "conflict", (f"the draft answers as if the question's premise held ('{answered.text}'), but the "
                                f"independent answer denies it ('{ans}')")
    if not d_pol:
        unestablished = [u for u, st in status if st != "yes"]
        if unestablished and not any(RE_SCOPE.search(u.text) for u in units):
            # statements, but no direct answer: one concise re-draft within the budget, never certified
            # ("it depends ..." is a qualified answer, not a missing one: it stays inconclusive)
            claims = "; ".join(f"'{u.text[:80]}'" for u in unestablished[:3])
            return "unverified_detail", (
                f"the draft gives no direct answer to the question (yes or no, or a statement of it), and it asserts "
                f"{claims}, which the independent check ('{ans}') does not establish (unverified, not shown to be "
                "wrong); a cross-check must not certify it, so answer with only the direct answer to what was asked")
        return "inconclusive", (f"the draft gives no direct answer to the question (yes or no, or a statement of "
                                f"it) to compare with the independent answer '{ans}'")
    if len(d_pol) > 1:
        yes = next(u for u in stated if u.polar is True)
        no = next(u for u in stated if u.polar is False)
        return "conflict", (f"the draft contradicts itself: '{yes.text}' and '{no.text}' give opposite answers "
                            f"(the independent answer is '{ans}')")
    d = next(iter(d_pol))
    if d != a:
        return "conflict", (f"the draft's answer ('{word[d]}': '{stated[0].text}') contradicts the independent "
                            f"answer '{ans}'")
    unverified = [u for u, st in status if st != "yes"]
    if unverified:
        claims = "; ".join(f"'{u.text[:80]}'" for u in unverified[:3])
        return "unverified_detail", (
            f"the direct answer ('{word[d]}') agrees with the independent answer '{ans}', but the draft also asserts "
            f"{claims}, which the independent check does not establish (unverified, not shown to be wrong); a "
            "cross-check must not certify it, so answer with only the direct answer to what was asked")
    extra = [u for u in units if u.kind in ("elaboration", "qualified", "detail")]
    how = f"the draft answers '{word[d]}', as the independent answer does ('{ans}')"
    if extra:
        how += "; each of its other statements is stated, in the same order, by the independent answer"
    if corrected:
        how += " (after the draft's own correction)"
    return "agree", how
