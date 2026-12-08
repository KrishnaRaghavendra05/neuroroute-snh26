"""Trusted local factual references: chemical elements and unit conversions (offline, deterministic).

    from neuroroute.tools import facts
    facts.recognise("Which element has the chemical symbol Fe?")   # -> "elements" (cheap; no lookup)
    r = facts.lookup("Which element has the chemical symbol Fe?")  # -> FactResult
    r.status    # matched | ambiguous | not_found | none
    r.evidence  # schemas.ReferenceEvidence when matched: answer, source, record id, what confirms it

Collections (bundled by scripts/build_reference_data.py from authoritative downloads; never fetched at run time):
  data/references/elements.json  all 118 elements (atomic number, symbol, name), PubChem / NCBI
  data/references/units.json     length, mass, volume, time, area, speed, temperature; NIST SP 811 + SI prefixes

What is supported (forward and reverse lookups):
  elements  symbol -> element, name -> symbol, atomic number -> element, element -> atomic number (protons)
  units     "convert 5 miles to km", "what is 98.6 °F in °C", "how many grams are in 3 pounds", "feet in a mile"

Rules:
  * A symbol matches exactly (case-sensitive). A case-insensitive-only match is AMBIGUOUS when the text could
    also be read as a formula ("CO" = carbon + oxygen, or cobalt "Co"); otherwise it matches with a recorded
    assumption, which rules out a direct (zero-call) answer.
  * Names match case-insensitively on the bundled (PubChem, U.S.) spelling only. Other spellings are not found
    (the model answers; nothing is claimed from the reference).
  * A conversion needs one number and two known units of the same dimension. "ton" alone and an ounce
    converted to a volume are AMBIGUOUS (a clarification is asked). A bare customary volume name ("gallon")
    is read as the U.S. unit: a recorded assumption, so never a direct answer.
  * Arithmetic is exact (fractions). A result is exact only when every factor is exact in the source and the
    decimal terminates within 10 places; otherwise it is shown rounded and marked approximate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Literal

from neuroroute.config import DATA_DIR
from neuroroute.schemas import Passage, ReferenceEvidence, ToolResult

TOOL_NAME = "trusted_reference"
ELEMENTS_FILE = DATA_DIR / "references" / "elements.json"
UNITS_FILE = DATA_DIR / "references" / "units.json"
MAX_EXACT_PLACES = 10
APPROX_SIG_DIGITS = 6

Status = Literal["matched", "ambiguous", "not_found", "none"]


class FactDataError(ValueError):
    """A bundled reference file is missing or malformed."""


@dataclass(frozen=True)
class FactResult:
    status: Status
    domain: Literal["elements", "units"] | None = None
    detail: str = ""
    evidence: ReferenceEvidence | None = None
    clarification: str = ""
    candidates: tuple[str, ...] = field(default_factory=tuple)


# ---- elements -------------------------------------------------------------------------------

_Q = r"['\"“”‘’]?"
_SYM = rf"{_Q}(?P<sym>[A-Za-z]{{1,3}}){_Q}"
_NAME = r"(?:the element )?(?P<name>[A-Za-z]+)"
_NUM = r"(?P<num>\d{1,3})"
ELEMENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple((kind, re.compile(p, re.I)) for kind, p in (
    ("symbol_to_element", rf"\b(?:which|what) (?:chemical )?element (?:has|is represented by|is denoted by|uses|goes by|"
                          rf"corresponds to|has got)? ?(?:the |a )?(?:chemical |atomic |element(?:al)? )?symbol (?:of )?{_SYM}(?=[\s?.!,]|$)"),
    ("symbol_to_element", rf"\belement (?:with|whose|that has) (?:the |a )?(?:chemical |atomic )?symbol (?:is )?{_SYM}(?=[\s?.!,]|$)"),
    ("symbol_to_element", rf"\bwhat (?:does|do) (?:the )?(?:chemical |element(?:al)? )?symbol {_SYM} (?:stand for|represent|mean)\b"),
    ("symbol_to_element", rf"\b(?:the )?(?:chemical |element(?:al)? )?symbol {_SYM} (?:stands for|represents|is for|denotes) "
                          r"(?:which|what) (?:chemical )?element\b"),
    ("symbol_to_element", rf"\b{_SYM} is the (?:chemical |atomic )?symbol (?:for|of) (?:which|what) (?:chemical )?element\b"),
    ("symbol_to_element", rf"\b(?:which|what) (?:chemical )?element is {_Q}(?P<sym>[A-Z][a-z]{{0,2}}){_Q}\s*\?"),
    ("element_to_symbol", rf"\bwhat(?:'s| is) the (?:chemical |atomic |element(?:al)? )?symbol (?:for|of) {_NAME}\b"),
    ("element_to_symbol", r"\b(?P<name>[A-Za-z]+)(?:'s|’s) (?:chemical |atomic |element(?:al)? )?symbol\b"),
    ("element_to_symbol", rf"\bwhich (?:chemical )?symbol (?:represents|stands for|is used for|denotes) {_NAME}\b"),
    ("element_to_symbol", rf"\b(?:chemical |element(?:al)? )?symbol (?:for|of) {_NAME}\b"),
    ("number_to_element", rf"\b(?:which|what) (?:chemical )?element (?:has|with|is) (?:an |the )?atomic number (?:of )?{_NUM}\b"),
    ("number_to_element", rf"\b(?:which|what) element is (?:element )?(?:number |no\.? ){_NUM}\b"),
    ("number_to_element", rf"\belement (?:with )?(?:atomic )?number {_NUM}\b"),
    ("number_to_element", rf"\batomic number {_NUM} (?:is|belongs to|corresponds to|refers to) (?:which|what) element\b"),
    ("element_to_number", rf"\bwhat(?:'s| is) the atomic number (?:of|for) {_NAME}\b"),
    ("element_to_number", r"\b(?P<name>[A-Za-z]+)(?:'s|’s) atomic number\b"),
    ("element_to_number", rf"\bhow many protons (?:does|do|are in|are there in) (?:an? |one )?(?:atom of |single )?"
                          rf"{_NAME}(?: atoms?)?\b"),
))
RE_ELEMENT_CUE = re.compile(r"\b(?:element|chemical symbol|atomic symbol|atomic number|periodic table|protons)\b", re.I)
_NOT_NAMES = frozenset("the a an this that which what element chemical atomic its their his her".split())


@dataclass(frozen=True)
class Element:
    number: int
    symbol: str
    name: str


class ElementIndex:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else ELEMENTS_FILE
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.source = data["source"]
            self.elements = tuple(Element(int(e["number"]), e["symbol"], e["name"]) for e in data["elements"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise FactDataError(f"element collection unusable ({self.path.name}): {e}") from None
        self.validate()
        self.by_symbol = {e.symbol: e for e in self.elements}
        self.by_name = {e.name.lower(): e for e in self.elements}
        self.by_number = {e.number: e for e in self.elements}

    def validate(self) -> None:
        """Evidence validation: a complete, consistent collection or nothing."""
        nums = [e.number for e in self.elements]
        if nums != list(range(1, len(nums) + 1)):
            raise FactDataError("element collection must list atomic numbers 1..N without gaps")
        if len({e.symbol for e in self.elements}) != len(nums) or len({e.name.lower() for e in self.elements}) != len(nums):
            raise FactDataError("element symbols and names must be unique")
        if any(not re.fullmatch(r"[A-Z][a-z]{0,2}", e.symbol) for e in self.elements):
            raise FactDataError("element symbols must be one capital letter followed by up to two lower-case letters")
        if not (self.source.get("url") and self.source.get("retrieved")):
            raise FactDataError("element collection needs a source URL and a retrieval date")

    def resolve(self, token: str) -> tuple[Status, Element | None, str, tuple[str, ...]]:
        """(status, element, assumption or detail, candidates) for a symbol or name as written."""
        if token in self.by_symbol:
            return "matched", self.by_symbol[token], "", ()
        if token.lower() in self.by_name:
            return "matched", self.by_name[token.lower()], "", ()
        ci = [e for e in self.elements if e.symbol.lower() == token.lower()]
        if ci:
            e = ci[0]
            # Could the letters also be read as a formula of one-letter symbols ("CO" = C + O, "NO", "HF")?
            parts = [c for c in token.upper()] if len(token) > 1 else []
            if parts and all(p in self.by_symbol for p in parts):
                return ("ambiguous", None, f"'{token}' is written in a case that matches the element symbol {e.symbol} "
                        f"({e.name}) but could also be read as {' + '.join(parts)}", (e.symbol, "+".join(parts)))
            return "matched", e, f"symbol written as '{token}' was read as {e.symbol}", ()
        return "not_found", None, f"'{token}' is not a symbol or name in the element collection", ()

    def record(self, e: Element) -> str:
        return f"{self.path.name}#{e.number}"

    def lookup(self, query: str) -> FactResult:
        for kind, rx in ELEMENT_PATTERNS:
            m = rx.search(query)
            if not m:
                continue
            if kind == "number_to_element":
                n = int(m.group("num"))
                if n not in self.by_number:
                    return FactResult("not_found", "elements", f"no element has atomic number {n} in the collection "
                                      f"(it lists 1 to {len(self.elements)})")
                return self._answer(kind, self.by_number[n], f"element with atomic number {n}", "")
            token = m.group("sym") if "sym" in m.groupdict() and m.group("sym") else m.group("name")
            if token.lower() in _NOT_NAMES:
                continue
            status, e, note, cands = self.resolve(token)
            if status == "ambiguous":
                return FactResult("ambiguous", "elements", note, candidates=cands,
                                  clarification=f"Do you mean the element {cands[0]} or the formula {cands[1]}?")
            if status == "not_found":
                return FactResult("not_found", "elements", note)
            asked = {"symbol_to_element": f"element with symbol {token}", "element_to_symbol": f"symbol of {token}",
                     "element_to_number": f"atomic number of {token}"}[kind]
            return self._answer(kind, e, asked, note)
        return FactResult("none")

    def _answer(self, kind: str, e: Element, asked: str, assumption: str) -> FactResult:
        others_names = [x.name for x in self.elements if x is not e]
        common = dict(collection="elements", record_id=self.record(e), question=asked,
                      source_name=self.source["name"], source_urls=[self.source["url"], self.source.get("data_url", "")],
                      retrieved=self.source["retrieved"], assumptions=[assumption] if assumption else [],
                      complete=not assumption)
        full = f"{e.name} (symbol {e.symbol}, atomic number {e.number})"
        if kind in ("symbol_to_element", "number_to_element"):
            ev = ReferenceEvidence(answer=full, answer_kind="entity", expected_terms=[e.name], other_terms=others_names,
                                   **common)
        elif kind == "element_to_symbol":
            ev = ReferenceEvidence(answer=f"{e.symbol} ({e.name}, atomic number {e.number})", answer_kind="entity",
                                   expected_terms=[e.symbol],
                                   other_terms=[x.symbol for x in self.elements if x is not e and len(x.symbol) > 1],
                                   **common)
        else:
            ev = ReferenceEvidence(answer=f"{e.number} ({e.name}, symbol {e.symbol})", answer_kind="number",
                                   value=str(e.number), exact=True, **common)
        ev.source_urls = [u for u in ev.source_urls if u]
        return FactResult("matched", "elements", f"{asked}: {ev.answer}", evidence=ev)


# ---- units --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Unit:
    id: str
    dimension: str
    display: str
    names: tuple[str, ...]
    symbols: tuple[str, ...]
    to_base: Fraction | None        # linear units: base value of 1 unit
    exact: bool
    source: str
    assumption: str = ""            # stated when the unit is named without a qualifier


AMBIGUOUS_UNITS = {
    "ton": ("Do you mean short tons (2,000 lb) or metric tons (1,000 kg)?", "'ton' can mean a short ton or a metric ton"),
    "tons": ("Do you mean short tons (2,000 lb) or metric tons (1,000 kg)?", "'tons' can mean short tons or metric tons"),
}
_NUMBER = r"(?P<num>[-+−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+−]?\d+(?:\.\d+)?|[-+−]?\.\d+)"
_ONE = r"(?P<one>a|an|one)"


def _frac(text: str) -> Fraction:
    text = text.strip()
    if "/" in text:
        a, b = text.split("/")
        return Fraction(Decimal(a)) / Fraction(Decimal(b))
    return Fraction(Decimal(text))


class UnitTable:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else UNITS_FILE
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.source = data["source"]
            self.units = tuple(
                Unit(u["id"], u["dimension"], u["display"], tuple(n.lower() for n in u["names"]), tuple(u["symbols"]),
                     _frac(u["to_base"]) if u.get("to_base") else None, bool(u["exact"]), u["source"],
                     u.get("assumption_if_bare", ""))
                for u in data["units"])
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as e:
            raise FactDataError(f"unit collection unusable ({self.path.name}): {e}") from None
        self.by_id = {u.id: u for u in self.units}
        if not (self.source.get("urls") and self.source.get("retrieved")):
            raise FactDataError("unit collection needs source URLs and a retrieval date")
        words: dict[str, Unit] = {}
        for u in self.units:
            if u.dimension != "temperature" and u.to_base is None:
                raise FactDataError(f"unit {u.id} has no conversion factor")
            for n in u.names:
                if n in words and words[n] is not u:
                    raise FactDataError(f"unit name '{n}' is used by two units")
                words[n] = u
        self.words = words
        self.symbols = {s: u for u in self.units for s in u.symbols}
        alts = sorted(set(words) | set(AMBIGUOUS_UNITS), key=len, reverse=True)
        names = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in alts)
        syms = "|".join(re.escape(s) for s in sorted(self.symbols, key=len, reverse=True))
        # names: case-insensitive words; symbols: case-sensitive, standalone. "degrees" may precede either.
        unit = rf"(?:(?:degrees?\s+)?(?i:{names})\b|(?:degrees?\s+|°\s*)?(?:{syms})(?![A-Za-z]))"
        self.unit_rx = unit
        u_from, u_to = unit.replace("(?:", "(?P<frm>(?:", 1) + ")", unit.replace("(?:", "(?P<to>(?:", 1) + ")"
        lead = r"(?i:convert|change|turn)\s+"
        self.patterns = (
            re.compile(rf"\b{lead}{_NUMBER}\s*{u_from}\s+(?i:to|into|in)\s+{u_to}"),
            re.compile(rf"\b(?i:how many|how much)\s+{u_to}\s+(?i:are|is)?\s*(?i:there\s+)?(?i:in|equals?|make\s+up)"
                       rf"\s+(?:{_ONE}\s+|{_NUMBER}\s*){u_from}"),
            re.compile(rf"(?<![\w.]){_NUMBER}\s*{u_from}\s+(?i:in|to|into|equals?|is equal to|in terms of|"
                       rf"is how many|are how many|=)\s+(?i:how many\s+)?{u_to}(?![A-Za-z])"),
            re.compile(rf"\b(?i:how many)\s+{u_to}\s+(?i:in)\s+(?:{_ONE}\s+){u_from}"),
        )

    def _unit(self, text: str) -> tuple[Unit | None, str | None]:
        """(unit, ambiguity question) for the unit text as written."""
        t = re.sub(r"^(?:degrees?\s+|°\s*)", "", text.strip(), flags=re.I)
        key = re.sub(r"\s+", " ", t.lower())
        if key in AMBIGUOUS_UNITS:
            return None, AMBIGUOUS_UNITS[key][0]
        if key in self.words:
            return self.words[key], None
        if t in self.symbols:
            return self.symbols[t], None
        return None, None

    def lookup(self, query: str) -> FactResult:
        q = query.replace("−", "-")
        for rx in self.patterns:
            m = rx.search(q)
            if not m:
                continue
            frm_text, to_text = m.group("frm"), m.group("to")
            num = m.groupdict().get("num")
            value = Fraction(1) if not num else Fraction(Decimal(num.replace(",", "")))
            frm, ask1 = self._unit(frm_text)
            to, ask2 = self._unit(to_text)
            if ask1 or ask2:
                return FactResult("ambiguous", "units", f"ambiguous unit in '{m.group(0).strip()}'",
                                  clarification=ask1 or ask2)
            if frm is None or to is None:
                continue
            if frm.dimension != to.dimension:
                if {frm.id, to.id} & {"ounce"} and "volume" in (frm.dimension, to.dimension):
                    return FactResult("ambiguous", "units", "an ounce converted to a volume",
                                      clarification="Do you mean fluid ounces (volume) or ounces of weight?")
                return FactResult("not_found", "units", f"cannot convert {frm.dimension} ({frm.display}) to "
                                  f"{to.dimension} ({to.display})")
            return self._convert(value, num is not None, frm, to, frm_text, to_text)
        return FactResult("none")

    def _convert(self, value: Fraction, stated: bool, frm: Unit, to: Unit, frm_text: str, to_text: str) -> FactResult:
        if frm.dimension == "temperature":
            k = _to_kelvin(value, frm.id)
            result = _from_kelvin(k, to.id)
        else:
            result = value * frm.to_base / to.to_base
        exact_src = frm.exact and to.exact
        text, exact = _render(result, exact_src)
        assumptions = [u.assumption for u, written in ((frm, frm_text), (to, to_text))
                       if u.assumption and not re.search(r"\bu\.?s\.?\b", written, re.I)]
        amount = _render(value, True)[0]
        asked = f"{amount} {frm.display} in {to.display}"
        label = "=" if exact else "≈"
        answer = f"{amount} {_plural(frm.display, value)} {label} {text} {_plural(to.display, result)}"
        ev = ReferenceEvidence(
            collection="units", record_id=f"{self.path.name}#{frm.id}->{to.id}", question=asked, answer=answer,
            answer_kind="number", value=text, exact=exact, unit=to.display, complete=not assumptions,
            exact_value=f"{result.numerator}/{result.denominator}",
            assumptions=assumptions, source_name=self.source["name"],
            source_urls=_urls(frm.source, to.source, self.source["urls"]), retrieved=self.source["retrieved"])
        note = "" if exact_src else "; a factor is rounded to 7 significant digits in the source, so the result is approximate"
        return FactResult("matched", "units", f"{asked}: {answer}{note}", evidence=ev)


def precise_value(ev: ReferenceEvidence) -> tuple[Decimal, bool]:
    """(value, exact) to check a draft's number against: 24 significant digits of the exact conversion when every
    source factor is exact (so a draft's extra digits are checked too), else the displayed value (a factor rounded
    in the source is not known beyond its own digits)."""
    shown = Decimal(ev.value.replace(",", ""))
    if ev.collection != "units" or not ev.exact_value or ev.exact:
        return shown, ev.exact
    try:
        frm_id, to_id = ev.record_id.rsplit("#", 1)[1].split("->")
        frm, to = units().by_id[frm_id], units().by_id[to_id]
    except (KeyError, ValueError):
        return shown, ev.exact
    if not (frm.exact and to.exact):
        return shown, ev.exact
    f = Fraction(ev.exact_value)
    with localcontext() as ctx:
        ctx.prec = 24
        return +(Decimal(f.numerator) / Decimal(f.denominator)), False


def convert_fraction(value: Fraction, frm: Unit, to: Unit) -> Fraction:
    """value in unit frm, in unit to, exactly from the table's factors (affine for temperatures)."""
    if frm.dimension != to.dimension:
        raise ValueError(f"cannot convert {frm.dimension} to {to.dimension}")
    if frm.dimension == "temperature":
        return _from_kelvin(_to_kelvin(value, frm.id), to.id)
    return value * frm.to_base / to.to_base


def _to_kelvin(v: Fraction, uid: str) -> Fraction:
    if uid == "kelvin":
        return v
    c = v if uid == "celsius" else (v - 32) / Fraction(18, 10)
    return c + Fraction(27315, 100)


def _from_kelvin(k: Fraction, uid: str) -> Fraction:
    if uid == "kelvin":
        return k
    c = k - Fraction(27315, 100)
    return c if uid == "celsius" else c * Fraction(18, 10) + 32


def _terminates(f: Fraction) -> int | None:
    """Decimal places needed for an exact decimal, or None if it repeats."""
    d, places = f.denominator, 0
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return None
    while (f * 10 ** places).denominator != 1:
        places += 1
    return places


def _render(f: Fraction, exact_src: bool) -> tuple[str, bool]:
    places = _terminates(f)
    if exact_src and places is not None and places <= MAX_EXACT_PLACES:
        d = Decimal(f.numerator) / Decimal(f.denominator)
        text = format(d.quantize(Decimal(1).scaleb(-places)) if places else Decimal(int(f)), "f")
        return text, True
    d = Decimal(f.numerator) / Decimal(f.denominator)
    if d == 0:
        return "0", not exact_src
    digits = APPROX_SIG_DIGITS - d.adjusted() - 1
    text = format(round(d, max(digits, 0)).normalize(), "f")
    return text, False


def _plural(display: str, value: Fraction) -> str:
    if value == 1 or display in ("kelvin",) or display.startswith("degree"):
        return display if not display.startswith("degree") or value == 1 else display.replace("degree", "degrees", 1)
    if display.endswith(("inch",)):
        return display + "es"
    if display == "foot":
        return "feet"
    if " per " in display:
        head, tail = display.split(" per ", 1)
        return f"{_plural(head, value)} per {tail}"
    return display + "s"


def _urls(*parts) -> list[str]:
    out: list[str] = []
    for p in parts:
        for u in (p if isinstance(p, list) else re.findall(r"https?://[^\s)]+", p)):
            if u not in out:
                out.append(u)
    return out


# ---- public API ---------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def elements() -> ElementIndex:
    return ElementIndex()


@lru_cache(maxsize=1)
def units() -> UnitTable:
    return UnitTable()


def _names_an_element(query: str) -> bool:
    """No element cue word, but a symbol/atomic-number question about a full element name ("What is the symbol of
    potassium?"): the name itself is the cue. A symbol alone never is ("What is CO?" stays unrecognised)."""
    for kind, rx in ELEMENT_PATTERNS:
        if kind not in ("element_to_symbol", "element_to_number"):
            continue
        m = rx.search(query)
        if m and (m.groupdict().get("name") or "").lower() in elements().by_name:
            return True
    return False


def recognise(query: str) -> Literal["elements", "units"] | None:
    """Which trusted collection a question is about, if any (pattern match only; no answer is looked up)."""
    if ((RE_ELEMENT_CUE.search(query) and any(rx.search(query) for _, rx in ELEMENT_PATTERNS))
            or _names_an_element(query)):
        return "elements"
    if any(rx.search(query.replace("−", "-")) for rx in units().patterns):
        return "units"
    return None


def lookup(query: str) -> FactResult:
    """Look the question up in the trusted collections (elements first, then units)."""
    if RE_ELEMENT_CUE.search(query) or _names_an_element(query):
        r = elements().lookup(query)
        if r.status != "none":
            return r
    return units().lookup(query)


def reference_tool(query: str, passages: list[Passage], domain: str | None = None) -> ToolResult:
    """Tool handler (plan step tool="trusted_reference"). ok + evidence = matched; error ambiguous = ask;
    not_applicable = nothing the trusted collections settle (the model answers, nothing is claimed).
    domain (the plan's hint) is advisory: the lookup itself decides which collection answers."""
    r = lookup(query)
    if r.status == "matched":
        ev = r.evidence
        note = f"; assumption: {'; '.join(ev.assumptions)}" if ev.assumptions else ""
        return ToolResult(status="ok", evidence=ev,
                          output=f"trusted reference ({ev.record_id}): {ev.answer}{note}. Source: {ev.source_name}, "
                                 f"retrieved {ev.retrieved}")
    if r.status == "ambiguous":
        return ToolResult(status="error", error_kind="ambiguous", detail=r.detail, clarification=r.clarification)
    detail = r.detail or "no question the trusted reference collections answer"
    return ToolResult(status="not_applicable", detail=f"not settled by a trusted reference: {detail}")


# ---- checking a model draft against the reference ---------------------------------------------

_NEG = re.compile(r"\b(?:not|no|isn't|is not|never|rather than|instead of)\s+(?:\w+\s+){0,2}$", re.I)


def check_entity(ev: ReferenceEvidence, draft: str) -> tuple[Literal["agrees", "contradicts", "unclear"], str]:
    """Does the draft's answer name the reference entity? The first non-negated mention of any candidate
    (the expected answer or another member of the collection) decides; no mention is unclear."""
    def finds(terms, case):
        out = []
        for t in terms:
            flags = 0 if case else re.I
            for m in re.finditer(rf"(?<![A-Za-z]){re.escape(t)}(?![a-z])", draft, flags):
                if not _NEG.search(draft[max(0, m.start() - 40):m.start()]):
                    out.append((m.start(), t))
        return out
    symbols = ev.question.startswith("symbol of")
    hits = sorted([(p, t, True) for p, t in finds(ev.expected_terms, symbols)]
                  + [(p, t, False) for p, t in finds(ev.other_terms, symbols)])
    if not hits:
        return "unclear", f"the draft does not name {ev.answer.split(' (')[0]} or any other member of the collection"
    pos, term, expected = hits[0]
    if expected:
        return "agrees", f"the draft names {term}, as the trusted reference does ({ev.record_id})"
    return "contradicts", f"the draft names {term}, but the trusted reference gives {ev.answer} ({ev.record_id})"
