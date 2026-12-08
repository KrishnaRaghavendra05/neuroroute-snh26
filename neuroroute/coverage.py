"""Evidence coverage of a draft (NR_FACT_POLICY=knowledge_checks; deterministic, local, no model call).

A trusted record or tool result answers ONE requested part. It must never validate the rest of the draft:

  1. Parts: neuroroute.parts splits the question into its requested parts ("What is the symbol for iron" and
     "who discovered it"). Each part is looked up on its own in the trusted collections and the calculator.
  2. Evidence: a part with a local answer is SUPPORTED only when a segment of the draft gives that answer;
     a draft that gives another answer CONTRADICTS it; one that gives none leaves it UNSUPPORTED.
  3. Addressing: the draft's other segments are assigned to the parts with no local answer (by shared words;
     to the only such part when there is one). A part with nothing assigned is MISSING.
  4. Extra claims: a remaining segment that states a name or number that neither the question nor the
     evidence contains is UNREQUESTED: nothing backs it, so it is never released on the record's authority.

neuroroute.confidence acts on the result: a missing or contradicted part and unrequested claims are rejected
(the draft is regenerated within budget, else withheld); an addressed factual part needs the independent
check's agreement for that part (planning.knowledge_aware budgets it). Rules are structural: no question
text, answer or phrase list is stored here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

from neuroroute import factcheck, parts as parts_mod

REF_TOOL = "trusted_reference"
CALC_TOOL = "calculator"
DERIVED = "comparison"   # a yes/no comparison of an earlier part's local answer with a stated number
RE_DIGIT = re.compile(r"\d")
# A request verb that asks for a fact, not an explanation ("give its number of moons", "name the author").
RE_FACT_REQUEST = re.compile(r"^(?:give|name|list|state|identify|tell(?:\s+me)?)\b(?!.*\b(?:why|how|ideas?|tips?|"
                             r"advice|example|story|reason)\b)", re.I)
RE_ELLIPTICAL = re.compile(r"^(?:the|its|their|his|her)\s", re.I)   # a part that reuses the first part's question
RE_NUMBER_ONLY = re.compile(r"^-?\d+(?:\.\d+)?$")
# Explanatory clauses answer an "explain" part even when the sentence also states the evidence-backed result.
RE_REASON = re.compile(r",?\s+(?=(?:because|since|as a result|which means|so that|so)\b)", re.I)
# Comparison operators (a closed grammatical class, like the calculator's operator words).
_MORE = (r"more than|greater than|larger than|bigger than|higher than|heavier than|longer than|taller than|"
         r"hotter than|warmer than|faster than|over|above|exceeds?|at least")
_LESS = (r"less than|smaller than|fewer than|lower than|lighter than|shorter than|colder than|cooler than|"
         r"slower than|under|below|at most")
_EQUAL = r"equal to|the same as|exactly"
_NUMTXT = r"-?\d[\d,]*(?:\.\d+)?"
_UNIT_TXT = r"(?:degrees?\s+)?[A-Za-z]+(?:\s+[A-Za-z]+)?"
_IT = r"(?:it|that|this|them|the (?:result|answer|total|product|sum))"
RE_DERIVED = re.compile(rf"^(?:is|was|are|does)\s+{_IT}\s+(?:(?P<more>{_MORE})|(?P<less>{_LESS})|(?P<equal>{_EQUAL}))\s+"
                        rf"(?P<n>{_NUMTXT})"
                        rf"(?:\s*(?P<unit>{_UNIT_TXT}))?$", re.I)
RE_COMPARE_PART = re.compile(rf"^(?:compare|contrast)\s+{_IT}\s+(?:with|to|against)\s+(?P<n>{_NUMTXT})\s*(?P<unit>{_UNIT_TXT})$",
                             re.I)
RE_COMPARATIVE = re.compile(r"(?P<neg>\bnot\s+(?:\w+\s+)?)?\b(?:(?P<more>more|greater|larger|bigger|heavier|longer|taller|"
                            r"higher|hotter|warmer|exceeds?)|(?P<less>less|fewer|smaller|lighter|shorter|lower|colder|"
                            r"cooler))\b|(?P<same>\bthe same\b|\bequal\b)", re.I)
RE_STATED = re.compile(rf"(?P<neg>\bnot\s+(?:\w+\s+)?)?\b(?:(?P<more>{_MORE})|(?P<less>{_LESS}))\s+(?P<n>{_NUMTXT})",
                       re.I)
RE_YES_NO = re.compile(r"^(?P<w>yes|no)\b", re.I)


@dataclass(frozen=True)
class Part:
    text: str
    source: str | None = None          # REF_TOOL | CALC_TOOL | None
    evidence: object | None = None     # ReferenceEvidence (REF_TOOL)
    calc_output: str = ""              # calculator output (CALC_TOOL); the comparison's statement (DERIVED)
    needs_evidence: bool = False
    truth: bool | None = None          # DERIVED: the comparison's answer (yes = True)
    more: bool = True                  # DERIVED: the question asks "more than" (False: "less than")
    bound: str = ""                    # DERIVED: the number compared with (in the earlier part's unit)
    sides: tuple = ()                  # DERIVED quantity comparison: (earlier part's values, the other's values)
    larger: str = ""                   # DERIVED quantity comparison: "first" | "second" | "equal"
    op: str = ""                       # DERIVED yes/no comparison: "more" | "less" | "equal"
    clarify: str = ""                  # a comparison that cannot be made as asked: what to ask the user
    basis: tuple = ()                  # DERIVED: (earlier part, number, unit text, op, inclusive) for the recheck
    stems: frozenset = frozenset()     # content-word stems and numbers of the part

    @property
    def label(self) -> str:
        if self.source == REF_TOOL:
            return f"trusted reference {self.evidence.record_id}: {self.evidence.answer}"
        if self.source == CALC_TOOL:
            return f"calculator: {self.calc_output}"
        if self.source == DERIVED:
            return f"comparison of an earlier part's result: {self.calc_output}"
        return ""


@dataclass
class PartResult:
    part: Part
    status: str                        # schemas.PartStatus
    detail: str = ""
    text: str = ""                     # the draft text assigned to this part (no local answer)


@dataclass
class Coverage:
    compound: bool
    parts: list[PartResult] = field(default_factory=list)
    unrequested: list[str] = field(default_factory=list)

    def needing_check(self) -> list[PartResult]:
        """Addressed factual parts with no local answer: the independent check must agree on each."""
        return [p for p in self.parts if p.status == "addressed" and p.part.needs_evidence]


def _stems(text: str) -> frozenset:
    plain = factcheck._plain(text)
    words = {factcheck._stem(w) for w in factcheck.RE_TOKEN.findall(plain)
             if w.lower() not in factcheck._STOP and w.lower() not in factcheck._WH and len(w) > 1}
    return frozenset(words | set(factcheck._numbers(plain)))


def _part(text: str, context: str) -> Part:
    from neuroroute import knowledge
    from neuroroute.confidence import calculator_result
    from neuroroute.tools import calculator, facts

    needs = (knowledge.assess(text).evidence_required or bool(RE_DIGIT.search(text))
             or bool(RE_FACT_REQUEST.match(text)))
    stems = _stems(text)
    r = facts.lookup(text)
    if r.status == "matched" and r.evidence is not None:
        return Part(text, REF_TOOL, r.evidence, needs_evidence=True, stems=stems)
    c = None
    for asked in (f"{context} {text}?".strip(), f"What is {text}?"):   # a bare "3 times 4" reads as a question
        try:
            c = calculator.calculate(asked, [], word_operators=True)
        except Exception:   # a part the calculator cannot read is simply not calculator-backed
            c = None
        if c is not None and c.status == "ok":
            break
    if c is not None and c.status == "ok" and calculator_result(c.output) is not None:
        return Part(text, CALC_TOOL, calc_output=c.output, needs_evidence=True, stems=stems)
    return Part(text, needs_evidence=needs, stems=stems)


def _value(p: Part) -> Decimal | None:
    """The DISPLAYED value of a part's local numeric answer (to read numbers a draft states; never to compare)."""
    from neuroroute.confidence import calculator_result
    if p.source == REF_TOOL and p.evidence.answer_kind == "number" and p.evidence.value:
        return Decimal(p.evidence.value.replace(",", ""))
    if p.source == CALC_TOOL:
        r = calculator_result(p.calc_output)
        return r[0] if r else None
    return None


@dataclass(frozen=True)
class Quantity:
    """An earlier part's local numeric answer for comparison: the exact value, the interval the true value is known
    to lie in (zero width when the source is exact), its dimension and unit (None: a plain number)."""
    value: Fraction
    lo: Fraction
    hi: Fraction
    dimension: str | None
    unit: object | None          # facts.Unit
    exact: bool


def _places(d: Decimal) -> int:
    return max(-d.as_tuple().exponent, 0)


def quantity(p: Part) -> Quantity | None:
    """Calculation precision, not display precision: unit answers use the exact fraction of the source factors
    (widened by the source's own rounding when a factor is rounded there); calculator answers marked '≈' are known
    only to half a unit in their last displayed place."""
    from neuroroute.confidence import calculator_result
    from neuroroute.tools import facts
    if p.source == REF_TOOL and p.evidence.answer_kind == "number" and p.evidence.value:
        ev = p.evidence
        if ev.collection != "units":
            v = Fraction(Decimal(ev.value.replace(",", "")))
            return Quantity(v, v, v, None, None, True)
        try:
            frm_id, to_id = ev.record_id.rsplit("#", 1)[1].split("->")
        except ValueError:
            return None
        table = facts.units()
        frm, to = table.by_id.get(frm_id), table.by_id.get(to_id)
        if frm is None or to is None:
            return None
        if ev.exact_value:
            v = Fraction(ev.exact_value)
            rel = Fraction(0) if frm.exact and to.exact else SOURCE_ROUNDING
        else:   # an older record without the exact amount: only the display is known
            d = Decimal(ev.value.replace(",", ""))
            v = Fraction(d)
            rel = Fraction(0) if ev.exact else Fraction(1, 2 * 10 ** _places(d)) / max(abs(v), Fraction(1, 10 ** 12))
        width = abs(v) * rel
        return Quantity(v, v - width, v + width, to.dimension, to, rel == 0)
    if p.source == CALC_TOOL:
        r = calculator_result(p.calc_output)
        if r is None:
            return None
        d, exact = r
        v = Fraction(d)
        half = Fraction(0) if exact else Fraction(1, 2 * 10 ** _places(d))
        return Quantity(v, v - half, v + half, None, None, exact)
    return None


# A factor rounded in the source (7 significant digits): each can be off by half a unit in the 7th digit.
SOURCE_ROUNDING = Fraction(1, 10 ** 6)
# Comparison words that only make sense for some kinds of quantity (a closed grammatical class, like operators).
DIMENSION_WORDS = {
    "hotter": ("temperature",), "warmer": ("temperature",), "colder": ("temperature",), "cooler": ("temperature",),
    "heavier": ("mass",), "lighter": ("mass",),
    "taller": ("length",), "longer": ("length", "time"), "shorter": ("length", "time"),
    "faster": ("speed",), "slower": ("speed",),
}
DIMENSION_NAME = {"temperature": "a temperature", "mass": "a mass", "length": "a length", "time": "a duration",
                  "volume": "a volume", "area": "an area", "speed": "a speed", None: "a plain number"}
DIMENSION_PLURAL = {"temperature": "temperatures", "mass": "masses (weights)", "length": "lengths",
                    "time": "durations", "speed": "speeds"}


def _required(op: str) -> tuple[str, ...] | None:
    word = op.split()[0].lower()
    return DIMENSION_WORDS.get(word)


def _digits(v: Fraction, sig: int) -> Decimal:
    d = Decimal(v.numerator) / Decimal(v.denominator)
    if d == 0:
        return Decimal(0)
    return round(d, max(sig - d.adjusted() - 1, 0)).normalize()


def show(q: Quantity, against: Fraction | None = None) -> str:
    """The quantity as displayed, with enough precision that the displayed numbers order exactly as the true
    values do (a close comparison shows more digits: 2.2046226 pounds against 2.20462 pounds)."""
    from neuroroute.tools import facts
    text, exact = facts._render(q.value, q.exact)
    if against is not None and against != 0 and abs(q.value - against) / abs(against) < Fraction(1, 1000):
        # a close comparison: at least two more decimal places than the number compared with, to explain it
        a_places = _places(Decimal(against.numerator) / Decimal(against.denominator))
        if (not exact) and _places(Decimal(text.replace(",", ""))) < min(a_places, 12) + 2:
            d = Decimal(q.value.numerator) / Decimal(q.value.denominator)
            text = format(round(d, min(a_places, 12) + 2).normalize(), "f")
    if against is not None:
        truth = (q.value > against) - (q.value < against)
        shown = Decimal(text.replace(",", ""))
        a = Decimal(against.numerator) / Decimal(against.denominator)
        if ((shown > a) - (shown < a)) != truth:
            for sig in range(7, 30):
                d = _digits(q.value, sig)
                if ((d > a) - (d < a)) == truth:
                    text = format(_digits(q.value, sig + 1), "f")
                    break
    approx = not exact or Fraction(Decimal(text.replace(",", ""))) != q.value
    unit = f" {facts._plural(q.unit.display, q.value)}" if q.unit is not None else ""
    return f"{'≈' if approx else ''}{text}{unit}"


def _decide(op: str, inclusive: bool, q: Quantity, b_lo: Fraction, b_hi: Fraction) -> bool | None:
    """The comparison's answer from what is KNOWN (intervals), or None when the source's precision cannot
    settle it."""
    if op == "more":
        return True if (q.lo >= b_hi if inclusive else q.lo > b_hi) else \
            False if (q.hi < b_lo if inclusive else q.hi <= b_lo) else None
    if op == "less":
        return True if (q.hi <= b_lo if inclusive else q.hi < b_lo) else \
            False if (q.lo > b_hi if inclusive else q.lo >= b_hi) else None
    if q.lo == q.hi == b_lo == b_hi:
        return True
    return False if q.hi < b_lo or q.lo > b_hi else None


def _incompatible(base: Part, q: Quantity, what: str) -> str:
    return (f"{what}, but {show(q)} (the answer to '{base.text}') is {DIMENSION_NAME.get(q.dimension, 'a quantity')}. "
            f"What would you like to compare?")


def _bound(n: str, unit: str | None, q: Quantity, base: Part):
    """(low, high, value in the base unit, conversion record, words naming it, clarification, usable) of the
    number compared with. No unit: read in the earlier part's unit, and said so."""
    from neuroroute.tools import facts
    value = Fraction(Decimal(n.replace(",", "")))
    if not unit:
        named = n if q.unit is None else f"{n} (read as {n} {facts._plural(q.unit.display, value)})"
        return value, value, value, None, named, "", True
    u, ask = facts.units()._unit(unit)
    if ask:
        return None, None, None, None, "", ask, False
    if u is None:   # not a unit the registry knows: nothing is assumed (the part is left to the model and checks)
        return None, None, None, None, "", "", False
    if q.unit is None or u.dimension != q.dimension:
        what = f"{n} {unit} is {DIMENSION_NAME.get(u.dimension, 'a quantity')}"
        return None, None, None, None, "", _incompatible(base, q, what), False
    other = facts.convert_fraction(value, u, q.unit)
    rel = Fraction(0) if u.exact and q.unit.exact else SOURCE_ROUNDING
    width = abs(other) * rel
    conv = None
    if u is not q.unit:
        r = facts.lookup(f"Convert {n} {unit} to {q.unit.display}")
        if r.status != "matched" or r.evidence is None or r.evidence.assumptions:
            return None, None, None, None, "", "", False
        conv = r.evidence
    named = f"{n} {unit}"
    if conv is not None:
        oq = Quantity(other, other - width, other + width, q.dimension, q.unit, rel == 0)
        named += f" (= {show(oq, q.value)})"
    return other - width, other + width, other, conv, named, "", True


def _derived(p: Part, earlier: list[Part]) -> Part:
    """A part settled by the previous part's local numeric answer: '... and is it more than 10000?', or
    '... and compare it with 12 pounds'. Dimension-aware (a comparison word or unit that does not fit the earlier
    quantity is a clarification, never an answer) and decided on exact values, never on rounded display text."""
    text = p.text.strip()
    base_part = next((e for e in reversed(earlier) if quantity(e) is not None), None)
    if base_part is None:
        return p
    q = quantity(base_part)
    c = RE_COMPARE_PART.match(text)
    m = None if c else RE_DERIVED.match(text)
    if c is None and m is None:
        return p
    g = c or m
    op_word = None if c else (m.group("more") or m.group("less") or m.group("equal"))
    req = _required(op_word) if op_word else None
    if req is not None and q.dimension not in req:
        need = " or ".join(DIMENSION_PLURAL[d] for d in req)
        return Part(p.text, None, needs_evidence=True, stems=p.stems,
                    clarify=_incompatible(base_part, q, f"'{op_word.split()[0].lower()}' compares {need}"))
    lo, hi, other, conv, named, clarify, ok = _bound(g.group("n"), g.group("unit"), q, base_part)
    if clarify:
        return Part(p.text, None, needs_evidence=True, stems=p.stems, clarify=clarify)
    if not ok:
        return p
    first = tuple(sorted({str(_value(base_part)), *factcheck._numbers(base_part.text)}))
    if c:
        larger = "first" if q.lo > hi else "second" if q.hi < lo else "equal" if q.lo == q.hi == lo == hi else None
        if larger is None:
            return p   # too close to settle at the source's precision: left to the model and its checks
        rel = {"first": "less than", "second": "more than", "equal": "equal to"}[larger]
        stmt = f"{named} is {rel} {show(q, other)}."
        return Part(p.text, DERIVED, conv, calc_output=stmt, needs_evidence=True, stems=p.stems,
                    sides=(first + (format(_digits(q.value, 12), 'f'),), (g.group("n").replace(",", ""), str(other))),
                    larger=larger, basis=(base_part, g.group("n"), g.group("unit") or "", "compare", False))
    op = "more" if m.group("more") else "less" if m.group("less") else "equal"
    inclusive = op_word.lower() in ("at least", "at most")
    truth = _decide(op, inclusive, q, lo, hi)
    if truth is None:
        return p
    stmt = f"{'Yes' if truth else 'No'}: {show(q, other)} is {'' if truth else 'not '}{op_word.lower()} {named}."
    return Part(p.text, DERIVED, conv, calc_output=stmt, needs_evidence=True, stems=p.stems, truth=truth,
                more=op == "more", op=op, bound="|".join(sorted({g.group("n").replace(",", ""), str(_digits(other, 15))})),
                basis=(base_part, g.group("n"), g.group("unit") or "", op, inclusive))


def recheck(p: Part) -> tuple[bool, str]:
    """An independent second computation of a comparison's answer (deterministic completion validates it before
    release): 40-digit decimal arithmetic straight from the unit table's factors and the textbook temperature
    formulas, not the code path that produced the answer. A trusted record existing is not enough."""
    import decimal
    from neuroroute.tools import facts
    base, n, unit, op, inclusive = p.basis
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        ev = base.evidence if base.source == REF_TOOL else None
        if ev is not None and ev.collection == "units":
            table = facts.units()
            frm_id, to_id = ev.record_id.rsplit("#", 1)[1].split("->")
            frm, to = table.by_id[frm_id], table.by_id[to_id]
            amount = Decimal(ev.question.split(" ", 1)[0].replace(",", ""))

            def conv(x: Decimal, a, b) -> Decimal:
                if a.dimension != b.dimension:
                    raise ValueError("dimension")
                if a.dimension == "temperature":
                    c = x if a.id == "celsius" else x - Decimal("273.15") if a.id == "kelvin" else (x - 32) * 5 / 9
                    return c if b.id == "celsius" else c + Decimal("273.15") if b.id == "kelvin" else c * 9 / 5 + 32
                fa, fb = a.to_base, b.to_base
                return x * Decimal(fa.numerator) / Decimal(fa.denominator) * Decimal(fb.denominator) / Decimal(fb.numerator)
            try:
                value = conv(amount, frm, to)
                bound = Decimal(n.replace(",", ""))
                if unit:
                    u, ask = table._unit(unit)
                    if u is None or ask:
                        return False, "recheck: the compared unit is not in the registry"
                    bound = conv(bound, u, to)
            except ValueError:
                return False, "recheck: the compared quantities have different dimensions"
            close = (not (frm.exact and to.exact)) and abs(value - bound) <= abs(bound) * Decimal("0.000001")
        else:
            if unit:
                return False, "recheck: a plain number compared with a unit"
            value = Decimal(str(_value(base)))
            bound = Decimal(n.replace(",", ""))
            q = quantity(base)
            close = q is not None and not q.exact and q.lo <= Fraction(bound) <= q.hi
        if close:
            return False, "recheck: too close to settle at the source's precision"
        if op == "compare":
            expect = "first" if value > bound else "second" if value < bound else "equal"
            ok = expect == p.larger
            return ok, f"recheck (40-digit decimal): {value:.12g} vs {bound:.12g} -> {expect}" + ("" if ok else " MISMATCH")
        expect = (value >= bound if inclusive else value > bound) if op == "more" else \
            (value <= bound if inclusive else value < bound) if op == "less" else value == bound
        ok = expect == p.truth
        return ok, f"recheck (40-digit decimal): {value:.12g} {op} {bound:.12g} -> {expect}" + ("" if ok else " MISMATCH")


RE_ITS = re.compile(r"\bits\s+((?:[a-z-]+\s+){0,2}?[a-z-]+)\b(?=\s*\??\s*$)", re.I)
RE_IT = re.compile(r"\bit\b", re.I)


def _resolve_pronoun(text: str, first: Part) -> str | None:
    """A later part that refers back with "it"/"its" to the single element the first part's trusted evidence
    identifies, rewritten to name it ("what is its atomic number" -> "what is the atomic number of Potassium").
    Only the element collection names an entity; the rewritten part must still match a record on its own."""
    if first.source != REF_TOOL or first.evidence.collection != "elements":
        return None
    from neuroroute.tools import facts
    try:
        name = facts.elements().by_number[int(first.evidence.record_id.rsplit("#", 1)[1])].name
    except (KeyError, ValueError, IndexError):
        return None
    if m := RE_ITS.search(text):
        return f"{text[:m.start()]}the {m.group(1)} of {name}{text[m.end():]}"
    if len(RE_IT.findall(text)) == 1:
        return RE_IT.sub(name, text)
    return None


def _unclaimed_join(query: str) -> tuple[str, str] | None:
    """A request the grammar did not split, but whose trusted record is matched by the text BEFORE a join alone:
    what follows the join adds nothing to that record, so it is a further request ("... gold, and its melting
    point", "Convert 5 kilograms to grams and pounds"). Evidence for the first never covers the second."""
    from neuroroute.tools import facts
    text = re.sub(r"\s+", " ", query).strip()
    if not parts_mod.RE_JOIN.search(text):
        return None
    whole = facts.lookup(text)
    if whole.status != "matched" or whole.evidence is None:
        return None
    for m in parts_mod.RE_JOIN.finditer(text):
        left, right = text[:m.start()].strip(" ,;"), text[m.end():].strip(" ,;.?!")
        if not right or not _stems(right):
            continue
        r = facts.lookup(left)
        if r.status == "matched" and r.evidence is not None and r.evidence.model_dump() == whole.evidence.model_dump():
            return left, right
    return None


@lru_cache(maxsize=512)
def question_parts(query: str) -> tuple[Part, ...]:
    """The requested parts of a question with their local evidence (one Part for a single-part question)."""
    texts, context = parts_mod.analyse(query)
    extra: set[str] = set()
    if len(texts) <= 1:
        unclaimed = _unclaimed_join(query)
        if unclaimed is None:
            return (Part(query.strip(), stems=_stems(query)),)
        texts, extra = list(unclaimed), {unclaimed[1]}
    out: list[Part] = []
    for t in texts:
        p = _part(t, context)
        if p.source is None and out and (resolved := _resolve_pronoun(t, out[0])):
            r = _part(resolved, context)       # "... and what is its atomic number?": the first part's element
            if r.source == REF_TOOL:
                p = Part(t, REF_TOOL, r.evidence, needs_evidence=True, stems=p.stems)
        if p.source is None and t in extra and not p.needs_evidence:
            p = Part(p.text, needs_evidence=True, stems=p.stems)   # asked beside a trusted fact: as factual as it
        if p.source is None and out and RE_ELLIPTICAL.match(t) and out[0].needs_evidence and not p.needs_evidence:
            p = Part(p.text, needs_evidence=True, stems=p.stems)   # "... and the melting point of water": as asked
        out.append(_derived(p, out) if p.source is None else p)
    return tuple(out)


def independent_parts(query: str) -> list[str]:
    """Compound question: the factual parts no local source answers (the independent check answers these)."""
    ps = question_parts(query)
    return [p.text for p in ps if p.source is None and p.needs_evidence] if len(ps) > 1 else []


# ---------------------------------------------------------------------------------------------- the draft

def segment_spans(plain: str) -> list[tuple[int, str]]:
    """(offset in plain, text) of each claim: sentences split at clause boundaries (factcheck's reading of a
    draft) and before explanatory clauses ("..., because ...")."""
    out = []
    for c in (factcheck._clauses(plain) if plain else []):
        cuts = [0] + [m.end() for m in RE_REASON.finditer(c.text)] + [len(c.text)]
        for a, b in zip(cuts, cuts[1:]):
            piece = c.text[a:b]
            lead = len(piece) - len(piece.lstrip(" .,;:!?-"))
            text = piece.strip(" .,;:!?-")
            if text:
                out.append((c.start + a + lead, text))
    return out


def segments(draft: str) -> list[str]:
    """The draft's claims (text only)."""
    return [t for _, t in segment_spans(factcheck._plain(draft))]


def _capitalised_mid_sentence(word: str, text: str) -> bool:
    for m in re.finditer(rf"\b{re.escape(word)}\b", text):
        before = text[:m.start()].rstrip()
        if before and not before.endswith((".", "!", "?", ":")):
            return True
    return False


def material(seg: str, known: frozenset, draft: str = "") -> list[str]:
    """Names and numbers the segment states that neither the question nor the evidence contains. A capitalised
    first word is a name only when a capitalised word follows it ("Albert Einstein") or the draft capitalises it
    mid-sentence too; otherwise it is just the start of a sentence ("Ask your clinician")."""
    out = []
    tokens = list(factcheck.RE_TOKEN.finditer(seg))
    for i, m in enumerate(tokens):
        w = m.group(0)
        lw = w.lower().strip("'-")
        if not (w[0].isupper() and lw not in factcheck._STOP and len(lw) > 1 and factcheck._stem(lw) not in known
                and lw not in known):
            continue
        before = seg[:m.start()].rstrip()
        if not before or before.endswith((".", "!", "?", ":")):   # first word of a sentence
            nxt = tokens[i + 1].group(0) if i + 1 < len(tokens) else ""
            if not (nxt[:1].isupper() and nxt.lower() not in factcheck._STOP) \
                    and not _capitalised_mid_sentence(w, draft or seg):
                continue
        out.append(w)
    values = [Decimal(k) for k in known if RE_NUMBER_ONLY.match(k)]
    for n in factcheck._numbers(seg):
        v = Decimal(n)
        if n not in known and not any(v == k or (k != 0 and abs(v - k) / abs(k) <= Decimal("0.005")) for k in values):
            out.append(n)   # a rounded form of a backed value ("5443" for 5443.108) is backed, not new
    return out


def _overlap_needed(p: Part) -> int:
    return min(2, len([w for w in p.stems if not RE_NUMBER_ONLY.match(w)]) or 1)


def _entity_hits(ev, seg: str) -> list[tuple[int, int, bool]]:
    """(start, end, is the expected answer) of each collection member the segment names (facts.check_entity's
    matching: case-sensitive for symbols)."""
    case = ev.question.startswith("symbol of")
    out = []
    for terms, expected in ((ev.expected_terms, True), (ev.other_terms, False)):
        for t in terms:
            for m in re.finditer(rf"(?<![A-Za-z]){re.escape(t)}(?![a-z])", seg, 0 if case else re.I):
                out.append((m.start(), m.end(), expected))
    return out


def _support(p: Part, seg: str, at: int, reading, question_numbers: set[str]) -> str:
    """'agrees' | 'contradicts' | 'unclear': one segment (at offset `at` of the draft's plain text) against the
    part's local answer. Only ASSERTED claims count: a negated ("not 12"), superseded (before "correction:") or
    misconception claim neither supports nor contradicts. A segment that gives the answer is not also counted
    against it for its other numbers (working, a related quantity)."""
    from neuroroute.confidence import _places, calculator_result, numbers_agree

    if p.source == DERIVED:
        return _stated_quantities(p, seg) if p.sides else _stated_comparison(p, seg)

    def asserted(a: int, b: int) -> bool:
        return reading.status(at + a, at + b) == "asserted"

    about = len(_stems(seg) & p.stems) >= _overlap_needed(p) or len(seg.split()) <= 3
    if p.source == REF_TOOL and p.evidence.answer_kind == "entity":
        hits = [(a, b, e) for a, b, e in _entity_hits(p.evidence, seg) if asserted(a, b)]
        if any(e for _, _, e in hits):
            return "agrees"
        return "contradicts" if hits and about else "unclear"
    if p.source == REF_TOOL:
        from neuroroute.tools import facts
        value, exact = facts.precise_value(p.evidence)
        exact = exact and _places(value) == 0
    else:
        value, exact = calculator_result(p.calc_output)
    verdicts = []
    for m in factcheck.RE_NUMBER.finditer(seg):
        n = m.group(0).replace(",", "")
        if n in question_numbers or not asserted(m.start(), m.end()):
            continue
        try:
            verdicts.append(numbers_agree(Decimal(n), value, exact))
        except Exception:
            continue
    if any(v is True for v in verdicts):
        return "agrees"
    return "contradicts" if any(v is False for v in verdicts) and about else "unclear"


def _stated_comparison(p: Part, seg: str) -> str:
    """Does the segment state the comparison's answer? 'more than 10,000', 'not over 10000', or a leading yes/no."""
    bounds = {Decimal(b) for b in p.bound.split("|") if b}   # the number as asked, and in the earlier unit
    for m in RE_STATED.finditer(seg):
        try:
            if Decimal(m.group("n").replace(",", "")) not in bounds:
                continue
        except Exception:
            continue
        if p.op == "equal":
            continue
        said = bool(m.group("more")) == p.more
        if m.group("neg"):
            said = not said
        return "agrees" if said == p.truth else "contradicts"
    if (yn := RE_YES_NO.match(seg.strip())) and (_stems(seg) & p.stems or len(seg.split()) <= 3):
        return "agrees" if (yn.group("w").lower() == "yes") == p.truth else "contradicts"
    return "unclear"


def _side(x: str, sides: tuple) -> int | None:
    """Which side of the comparison a number in the draft refers to (0 = the earlier part's quantity): an exact
    match, else the nearest side within 1%. When both sides are within 1% of the number (a close comparison such
    as 2.2046226 against 2.20462) only an exact match counts."""
    try:
        v = Decimal(x)
    except Exception:
        return None
    near = []
    for i, values in enumerate(sides):
        for w in values:
            w = Decimal(w)
            if v == w:
                return i
            if w != 0 and abs(v - w) / abs(w) <= Decimal("0.01"):
                near.append(i)
    return near[0] if len(set(near)) == 1 else None


def _stated_quantities(p: Part, seg: str) -> str:
    """Does the segment say which quantity is larger, correctly? The subject is the quantity before the
    comparative ('12 pounds is heavier'), else the other side of a 'than' ('which is less than 12 pounds'), else a
    pronoun's referent (the earlier part's quantity)."""
    nums = [(m.start(), m.group(0).replace(",", "")) for m in factcheck.RE_NUMBER.finditer(seg)]
    for m in RE_COMPARATIVE.finditer(seg):
        if m.group("same"):
            stated = "equal"
        else:
            before = [_side(x, p.sides) for pos, x in nums if pos < m.start()]
            before = [b for b in before if b is not None]
            after = re.match(r"\s*than\s+(?:about\s+|approximately\s+|roughly\s+)?(?P<n>[\d,.]+)", seg[m.end():], re.I)
            if before:
                subject = before[-1]
            elif after and (obj := _side(after.group("n").replace(",", "").rstrip("."), p.sides)) is not None:
                subject = 1 - obj
            elif re.match(r"^(?:it|which|this|that)\b", seg.strip(), re.I):
                subject = 0
            else:
                continue
            bigger = subject if m.group("more") else 1 - subject
            if m.group("neg"):
                bigger = 1 - bigger
            stated = ("first", "second")[bigger]
        return "agrees" if stated == p.larger else "contradicts"
    return "unclear"


def _known(query: str, ps: tuple[Part, ...]) -> frozenset:
    words = set(_stems(query))
    for w in factcheck.RE_TOKEN.findall(factcheck._plain(query)):
        words.add(w.lower())
    for p in ps:
        if p.source == REF_TOOL:
            ev = p.evidence
            for t in (ev.answer, ev.question, *(ev.expected_terms or [])):
                words |= _stems(t) | {w.lower() for w in factcheck.RE_TOKEN.findall(factcheck._plain(t))}
        elif p.source in (CALC_TOOL, DERIVED):
            words |= set(factcheck._numbers(factcheck._plain(p.calc_output)))
            if p.evidence is not None:
                words |= set(factcheck._numbers(factcheck._plain(p.evidence.answer)))
    return frozenset(words)


def assess(query: str, draft: str, single_evidence=None) -> Coverage | None:
    """Coverage of `draft`. Compound questions: every part. A single-part question is assessed only when a
    trusted record backs it (`single_evidence`, the record): then only for unrequested claims. None otherwise."""
    ps = question_parts(query)
    compound = len(ps) > 1
    if not compound:
        if single_evidence is None:
            return None
        ps = (Part(ps[0].text, REF_TOOL, single_evidence, needs_evidence=True, stems=ps[0].stems),)
    reading = factcheck._read(query, draft)
    spans = segment_spans(reading.plain)
    segs = [t for _, t in spans]
    qnums = set(factcheck._numbers(factcheck._plain(query)))
    known = _known(query, ps)
    used: set[int] = set()
    results: list[PartResult] = []
    table = {k: [_support(p, t, at, reading, qnums) for at, t in spans] for k, p in enumerate(ps) if p.source}
    for k, p in enumerate(ps):
        if p.source is None:
            results.append(PartResult(p, "missing"))
            continue
        others = {i for j, row in table.items() if j != k for i, v in enumerate(row) if v == "agrees"}
        agree = [i for i, v in enumerate(table[k]) if v == "agrees"]
        # a segment that gives ANOTHER part's answer ("Au." for gold) is not a claim about this part
        against = [i for i, v in enumerate(table[k]) if v == "contradicts" and i not in others]
        if against:   # an asserted contrary claim is never outvoted by an agreeing one elsewhere in the draft
            used.update(against + agree[:1])
            results.append(PartResult(p, "contradicted", f"the draft says '{segs[against[0]][:80]}', but the "
                                                          f"{p.label}"))
        elif agree:
            used.add(agree[0])   # later agreeing segments (working, an explanation) stay free for other parts
            results.append(PartResult(p, "supported", f"the draft gives the {p.label.split(':')[0]} answer "
                                                       f"('{segs[agree[0]][:80]}')"))
        else:
            results.append(PartResult(p, "unsupported", f"the draft does not give the answer of the {p.label}"))
    if not compound:   # a single-part question: everything the record did not back is extra
        rest = [s for i, s in enumerate(segs) if i not in used and material(s, known, reading.plain)]
        return Coverage(False, results, rest)
    open_parts = [r for r in results if r.part.source is None]
    assigned: dict[int, list[str]] = {id(r): [] for r in open_parts}
    unrequested: list[str] = []
    for i, s in enumerate(segs):
        if i in used:
            continue
        if len(open_parts) == 1:
            target = open_parts[0]
        else:
            scored = sorted(((len(_stems(s) & r.part.stems), k) for k, r in enumerate(open_parts)), reverse=True)
            best = scored[0] if scored else (0, 0)
            ties = [k for sc, k in scored if sc == best[0]]
            target = open_parts[best[1]] if best[0] > 0 and len(ties) == 1 else None
        if target is not None:
            assigned[id(target)].append(s)
        elif material(s, known, reading.plain):
            unrequested.append(s)
    for r in open_parts:   # one sentence may answer two parts ("... raises the bleeding risk of warfarin",
        if not assigned[id(r)]:   # "5000 grams, or about 11.0231 pounds" for grams AND pounds)
            assigned[id(r)] = [s for s in segs if _stems(s) & r.part.stems]   # even one a sourced part used
            unrequested = [u for u in unrequested if u not in assigned[id(r)]]
    empty = [r for r in open_parts if not assigned[id(r)]]
    taken = {s for v in assigned.values() for s in v}
    leftover = [s for i, s in enumerate(segs) if i not in used and s not in taken]
    if len(empty) > 1 and len(leftover) == len(empty):
        # answers in the order asked ("Lima; about 34 million", "Jane Austen wrote it; it was published in 1815"):
        # one segment per empty part, in order. Each still needs the independent check's agreement, so a wrong
        # pairing is never released.
        for r, s in zip(empty, leftover):
            assigned[id(r)] = [s]
        unrequested = [u for u in unrequested if u not in leftover]
    for r in open_parts:
        text = ". ".join(assigned[id(r)])
        if factcheck.RE_TOKEN.search(text) or RE_DIGIT.search(text):
            r.status, r.text = "addressed", text
            r.detail = f"the draft answers it: '{text[:100]}'"
        else:
            r.detail = "the draft does not answer this part"
    return Coverage(True, results, unrequested)
