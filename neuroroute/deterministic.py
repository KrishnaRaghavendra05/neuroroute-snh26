"""EXPERIMENTAL deterministic tool-only completion (NR_COMPLETION_POLICY=deterministic; opt-in).

    from neuroroute.deterministic import complete
    done, why = complete(trace, estimate)   # DeterministicCompletion | None, reason

When a question is FULLY answered by one deterministic source, the answer is released with no model call (0
tokens, $0), and the trace records the source, the evidence and the independent checks that passed. Otherwise
the planned model path runs exactly as before, and `why` says why it was not completed deterministically.

Eligible sources (exactly one must have produced a result for this question):
  calculator        a whole-question arithmetic expression ("What is 125 times 8?", "Compute 734 * 19"),
                    a range count, or a money word problem stated entirely in the question
  trusted_reference an element lookup or a unit conversion that is complete (no assumption such as
                    "gallon read as the U.S. gallon") and unambiguous
  vision_red_blue / audio_half_levels
                    the measurement of an attached PNG (red vs blue coverage) or WAV (louder half), when the
                    question is exactly that one supported measurement question (neuroroute.media_completion)

Never completed without a model: a risky question (estimate risk >= RISK_LIMIT, or a planned verify step); a
request for an explanation, reasoning or a long-form answer; a question with more than one part; a question
with other planned tools or a document; a failed tool step or a calculation the calculator could
not interpret; no source or more than one; a source whose validation does not pass in full.

Validation (all must pass; each one is recorded):
  every source      re-running the tool on the same question gives the identical result (determinism)
  arithmetic        the rendered expression is re-evaluated independently and gives the same value
  range count       recounted in closed form (inclusion-exclusion) or with a digit-by-digit scan
  money             every step's product, discount and change is recomputed from the amounts shown
  elements          the record is found again by symbol, by name and by atomic number (round trip)
  units             the result converted back gives the original amount (exactly when the source is exact)
  references        the record names its source, its URLs and its retrieval date
  media             the counts / energies are internally consistent, an independent recount of the same bytes
                    agrees, and the released sentence restates the measured verdict and numbers
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from neuroroute.media_completion import MEDIA_TOOLS, complete_media
from neuroroute.schemas import DeterministicCompletion, Estimate, ReferenceEvidence, ToolResult, Trace

RISK_LIMIT = 0.5
RE_EXPLAIN_REQUEST = re.compile(
    r"\b(?:explain|explanation|why|justify|prove|derive|show (?:your|the|me the) (?:work|working|steps)|"
    r"step[- ]by[- ]step|walk (?:me|us) through|how (?:do|did|does|would|can) (?:you|i|we|it|one)|reasoning|"
    r"in detail|describe)\b", re.I)
# A second question or request joined to the first: the tool would answer only one part.
RE_MULTI_PART = re.compile(r"\?\s*\S|;\s*\S|\b(?:and|also|then|plus)\s+(?:what|who|which|where|when|why|how|"
                           r"tell|list|name|give|explain)\b", re.I)
CALC_TOOL, REF_TOOL = "calculator", "trusted_reference"
SOURCE_LABEL = {CALC_TOOL: "calculator", REF_TOOL: "trusted reference", "vision_red_blue": "vision tool",
                "audio_half_levels": "audio tool"}
# Any joined second request ("and compare it with 12 pounds", "and 0 C to F", ", then 3 + 3"): one lookup or one
# calculation would answer only part of it, so the model answers the whole question instead.
RE_CONJUNCTION = re.compile(r"\b(?:and|also|then|plus|as well as|along with|compare[sd]?|comparing|versus|vs|"
                            r"while|whereas|but|or|both)\b|[,;]\s*\S", re.I)
RE_COUNT_PREDICATE = re.compile(r"\bdivisible by \d+ (?:or|and) \d+", re.I)   # one counting predicate, not two parts
RE_QUANTITY = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")


def second_part(query: str, source: str, kind: str) -> str | None:
    """The conjunction or extra quantity that shows a second request, or None. References: the whole question
    must be one lookup of at most one quantity. Calculator: the asked sentence must hold one request (a word
    problem's setup sentences may use "and"); spoken "plus" is an operator for arithmetic."""
    text = query.strip().rstrip("?.! ")
    if source == REF_TOOL:
        if m := RE_CONJUNCTION.search(text):
            return m.group(0).strip()
        quantities = RE_QUANTITY.findall(text)
        return f"{len(quantities)} quantities" if len(quantities) > 1 else None
    asked = re.split(r"(?<=[.!?])\s+", text)[-1]
    asked = RE_COUNT_PREDICATE.sub(" ", asked)
    for m in RE_CONJUNCTION.finditer(asked):
        if kind == "arithmetic" and m.group(0).lower() == "plus":
            continue
        return m.group(0).strip()
    return None


def eligibility(trace: Trace, estimate: Estimate | None) -> str | None:
    """None = may be completed deterministically; otherwise why not (recorded)."""
    plan = trace.plan
    if plan is None or plan.completion_policy != "deterministic":
        return "deterministic completion is off"
    q = trace.query
    if any(s.kind == "verify" for s in plan.steps):
        return "the plan has a mandatory verify step (high-risk or source-checked question)"
    if any(s.kind == "retrieval" for s in plan.steps):
        return "the question needs a document or reference passage, which a model reads"
    if estimate is not None:
        if estimate.risk >= RISK_LIMIT:
            return f"high-risk question (risk {estimate.risk:.2f})"
        if estimate.long_form:
            return f"a long-form answer was asked for ('{estimate.long_form}')"
    if plan.answer_length == "detailed":
        return "a detailed answer was requested"
    if m := RE_EXPLAIN_REQUEST.search(q):
        return f"an explanation was asked for ('{m.group(0)}')"
    body = q.strip().rstrip("?.! ")
    if m := RE_MULTI_PART.search(body):
        return f"the question has more than one part ('{m.group(0).strip()}')"
    tools = [s.tool for s in plan.steps if s.kind == "tool"]
    other = [t for t in tools if t not in (CALC_TOOL, REF_TOOL, *MEDIA_TOOLS)]
    if other:
        return f"another tool is needed ({', '.join(other)})"
    media = [t for t in tools if t in MEDIA_TOOLS]
    if media and len(tools) > 1:
        return f"more than one tool is planned ({', '.join(tools)}); the model reconciles them"
    return None


# ---- calculator validation ---------------------------------------------------------------------------

RE_ARITH_OUT = re.compile(r"^(?P<lhs>[\d.,+\-×÷()\s]+?)\s*(?P<rel>[=≈])\s*(?P<val>-?[\d,]+(?:\.\d+)?)$")
RE_PERCENT_OUT = re.compile(r"^(?P<p>[\d,]+(?:\.\d+)?)% of (?P<n>[\d,]+(?:\.\d+)?) (?P<rel>[=≈]) (?P<val>-?[\d,]+(?:\.\d+)?)$")
RE_COUNT_OUT = re.compile(r"^count = (?P<n>[\d,]+) \((?P<body>.+)\)$")
RE_MONEY_OUT = re.compile(r"^(?P<label>total|change|sale price) (?P<rel>[=≈]) \$(?P<val>[\d,]+(?:\.\d+)?) \((?P<steps>.+)\)$")


def _dec(text: str) -> Decimal:
    return Decimal(text.replace(",", "").replace("$", ""))


def _safe_eval(expr: str) -> Fraction:
    """Independent exact evaluator (shunting-yard over Fractions): + - × ÷ * / and parentheses only."""
    toks = re.findall(r"\d[\d,]*(?:\.\d+)?|\.\d+|[-+×÷*/()]", expr)
    if "".join(toks) != re.sub(r"\s+", "", expr):
        raise ValueError(f"unreadable expression {expr!r}")
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "×": 2, "÷": 2}
    out: list[Fraction] = []
    ops: list[str] = []
    prev = None

    def apply():
        op = ops.pop()
        if op == "neg":
            out.append(-out.pop())
            return
        b, a = out.pop(), out.pop()
        if op in "/÷" and b == 0:
            raise ZeroDivisionError("division by zero")
        out.append(a + b if op == "+" else a - b if op == "-" else a * b if op in "*×" else a / b)

    for t in toks:
        if t[0].isdigit() or t[0] == ".":
            out.append(Fraction(Decimal(t.replace(",", ""))))
        elif t == "(":
            ops.append(t)
        elif t == ")":
            while ops[-1] != "(":
                apply()
            ops.pop()
        elif t == "-" and (prev is None or prev in prec or prev == "("):
            ops.append("neg")
        else:
            while ops and ops[-1] != "(" and (ops[-1] == "neg" or prec[ops[-1]] >= prec[t]):
                apply()
            ops.append(t)
        prev = t
    while ops:
        apply()
    if len(out) != 1:
        raise ValueError("malformed expression")
    return out[0]


def _matches(value: Fraction, shown: str, rel: str) -> bool:
    d = _dec(shown)
    if rel == "=":
        return value == Fraction(d)
    places = max(0, -d.as_tuple().exponent)
    return abs(value - Fraction(d)) <= Fraction(1, 2 * 10 ** places)


def _validate_arithmetic(out: str) -> tuple[bool, str]:
    if m := RE_PERCENT_OUT.match(out):
        v = Fraction(_dec(m.group("p"))) * Fraction(_dec(m.group("n"))) / 100
        ok = _matches(v, m.group("val"), m.group("rel"))
        return ok, f"re-evaluated {m.group('p')}% of {m.group('n')} independently: {'same value' if ok else 'MISMATCH'}"
    m = RE_ARITH_OUT.match(out)
    if not m:
        return False, "the calculator output is not a single expression and value"
    try:
        v = _safe_eval(m.group("lhs"))
    except (ValueError, ZeroDivisionError, IndexError, InvalidOperation) as e:
        return False, f"independent re-evaluation failed: {e}"
    ok = _matches(v, m.group("val"), m.group("rel"))
    return ok, f"re-evaluated '{m.group('lhs').strip()}' with an independent exact evaluator: {'same value' if ok else 'MISMATCH'}"


RE_RULE_DIV = re.compile(r"counted if divisible by (?P<a>[\d,]+)(?: or by (?P<b>[\d,]+) \(once if by both\))?"
                         r"(?:, and not divisible by (?P<c>[\d,]+))?")
RE_RULE_DIGIT = re.compile(r"counted if the digit (?P<d>\d) appears")
RE_INTERVAL = re.compile(r"(?:so )?(?P<lo>[\d,]+) to (?P<hi>[\d,]+)(?: inclusive)?, (?P<n>[\d,]+) checked")


def _validate_count(out: str) -> tuple[bool, str]:
    m = RE_COUNT_OUT.match(out)
    if not m:
        return False, "the count output is not in the expected form"
    body, n = m.group("body"), int(m.group("n").replace(",", ""))
    iv = list(RE_INTERVAL.finditer(body))
    if not iv:
        return False, "the counted interval could not be read back"
    lo, hi = int(iv[-1].group("lo").replace(",", "")), int(iv[-1].group("hi").replace(",", ""))

    def multiples(d: int) -> int:
        return hi // d - (lo - 1) // d

    def lcm(*ds: int) -> int:
        return math.lcm(*ds)

    if r := RE_RULE_DIV.search(body):
        a = int(r.group("a").replace(",", ""))
        b = int(r.group("b").replace(",", "")) if r.group("b") else None
        c = int(r.group("c").replace(",", "")) if r.group("c") else None
        count = multiples(a) + (multiples(b) - multiples(lcm(a, b)) if b else 0)
        if c:
            count -= multiples(lcm(a, c)) + (multiples(lcm(b, c)) - multiples(lcm(a, b, c)) if b else 0)
        ok = count == n
        return ok, f"recounted in closed form (inclusion-exclusion over {lo:,}..{hi:,}): {count:,}" + ("" if ok else " MISMATCH")
    if r := RE_RULE_DIGIT.search(body):
        d = int(r.group("d"))

        def has(k: int) -> bool:
            if k == 0:
                return d == 0
            k = abs(k)
            while k:
                k, rem = divmod(k, 10)
                if rem == d:
                    return True
            return False
        count = sum(1 for k in range(lo, hi + 1) if has(k))
        ok = count == n
        return ok, f"recounted with a digit-by-digit scan over {lo:,}..{hi:,}: {count:,}" + ("" if ok else " MISMATCH")
    return False, "the counting rule could not be recounted independently"


MONEY = r"\$(?P<{0}>[\d,]+(?:\.\d+)?)"
_STEP_RULES = (
    ("bundle", re.compile(r"^(?P<q>\d+) .+? at (?P<n>\d+) for " + MONEY.format("a") + r" = (?P<s>\d+) × \$(?P<a2>[\d,]+(?:\.\d+)?) = "
                          + MONEY.format("y") + "$")),
    ("qty_price", re.compile(r"^(?P<q>\d+) × " + MONEY.format("p") + r" .+? = " + MONEY.format("y") + "$")),
    ("qty_item_price", re.compile(r"^(?P<q>\d+) .+? × " + MONEY.format("p") + " = " + MONEY.format("y") + "$")),
    ("rate", re.compile("^" + MONEY.format("p") + r" per \w+ × (?P<q>\d+) \w+ = " + MONEY.format("y") + "$")),
    ("lot", re.compile(r"^(?P<q>\d+) .+? for " + MONEY.format("y") + "$")),
    ("percent_off", re.compile(r"^− (?P<pc>[\d.]+)% of " + MONEY.format("b") + " = − " + MONEY.format("y") + "$")),
    ("amount_off", re.compile("^− " + MONEY.format("y") + " off$")),
    ("total", re.compile("^total " + MONEY.format("y") + "$")),
    ("paid", re.compile("^paid " + MONEY.format("y") + "$")),
    ("price", re.compile("^price " + MONEY.format("y") + "$")),
    ("fee", re.compile(r"^(?:one-time )?.*?" + MONEY.format("y") + "$")),
)
CENT = Decimal("0.01")


def _validate_money(out: str) -> tuple[bool, str]:
    m = RE_MONEY_OUT.match(out)
    if not m:
        return False, "the money output is not in the expected form"
    running, paid, total_shown = Decimal(0), None, None
    for step in m.group("steps").split("; "):
        step = step.strip()
        for kind, rx in _STEP_RULES:
            s = rx.match(step)
            if not s:
                continue
            y = _dec(s.group("y"))
            if kind == "bundle" and (int(s.group("s")) * _dec(s.group("a")) != y
                                     or -(-int(s.group("q")) // int(s.group("n"))) != int(s.group("s"))):
                return False, f"step '{step}' does not recompute"
            if kind in ("qty_price", "qty_item_price", "rate") and abs(int(s.group("q")) * _dec(s.group("p")) - y) > CENT / 2:
                return False, f"step '{step}' does not recompute"
            if kind == "percent_off":
                if abs(_dec(s.group("b")) * Decimal(s.group("pc")) / 100 - y) > CENT / 2:
                    return False, f"step '{step}' does not recompute"
                running -= y
            elif kind == "amount_off":
                running -= y
            elif kind == "total":
                total_shown = y
            elif kind == "paid":
                paid = y
            else:
                running += y
            break
        else:
            return False, f"step '{step}' could not be recomputed independently"
    if total_shown is not None and abs(total_shown - running) > CENT:
        return False, f"the steps add up to {running}, not the total {total_shown} shown"
    result = (paid - running) if m.group("label") == "change" and paid is not None else running
    if m.group("label") == "change" and paid is None:
        return False, "change without an amount paid"
    ok = abs(result - _dec(m.group("val"))) <= CENT
    return ok, (f"recomputed every step from the amounts shown: {m.group('label')} ${result:,.2f}"
                + ("" if ok else " MISMATCH"))


def _calc_kind(out: str) -> str | None:
    if RE_COUNT_OUT.match(out):
        return "range count"
    if RE_MONEY_OUT.match(out):
        return "money"
    if RE_PERCENT_OUT.match(out) or RE_ARITH_OUT.match(out):
        return "arithmetic"
    return None


# ---- reference validation ---------------------------------------------------------------------------

def _validate_reference(ev: ReferenceEvidence) -> list[tuple[bool, str]]:
    from neuroroute.tools import facts

    checks = [(bool(ev.source_name and ev.source_urls and ev.retrieved),
               f"source recorded: {ev.source_name}, {len(ev.source_urls)} URL(s), retrieved {ev.retrieved}")]
    if ev.collection == "elements":
        idx = facts.elements()
        num = int(ev.record_id.rsplit("#", 1)[1])
        e = idx.by_number.get(num)
        ok = (e is not None and idx.by_symbol.get(e.symbol) is e and idx.by_name.get(e.name.lower()) is e
              and e.name in ev.answer and e.symbol in ev.answer)
        checks.append((ok, f"round trip: element {num} found again by symbol {e.symbol if e else '?'} and by name "
                           f"{e.name if e else '?'}" + ("" if ok else " MISMATCH")))
    else:
        units = facts.units()
        pair = ev.record_id.rsplit("#", 1)[1]
        frm_id, to_id = pair.split("->")
        frm, to = units.by_id.get(frm_id), units.by_id.get(to_id)
        try:
            amount = Fraction(Decimal(ev.question.split(" ", 1)[0].replace(",", "")))
            got = Fraction(Decimal(ev.value.replace(",", "")))
        except (InvalidOperation, AttributeError, ValueError):
            return checks + [(False, "the converted value could not be read back")]
        if frm is None or to is None:
            return checks + [(False, "the units are no longer in the collection")]
        if frm.dimension == "temperature":
            back = facts._from_kelvin(facts._to_kelvin(got, to.id), frm.id)
        else:
            back = got * to.to_base / frm.to_base
        if ev.exact:
            ok = back == amount
            how = "exactly"
        else:
            ok = amount == 0 and back == 0 or amount != 0 and abs((back - amount) / amount) < Fraction(1, 10 ** 5)
            how = "within the rounding of the source factor"
        checks.append((ok, f"round trip: {ev.value} {to.display} converted back gives {float(back):.10g} {frm.display} "
                           f"({how})" + ("" if ok else " MISMATCH")))
    return checks


# ---- completion -------------------------------------------------------------------------------------

def complete(trace: Trace, estimate: Estimate | None, tool_results: list[tuple[str, ToolResult]],
             rerun, recheck=None) -> tuple[DeterministicCompletion | None, str]:
    """(completion, reason). `tool_results` are the ok tool results of this request; `rerun(name)` runs that
    tool again on the same question (for the determinism check); `recheck(name)` returns that tool handler's
    independent recount of its attachment, or None (media tools only)."""
    why = eligibility(trace, estimate)
    from neuroroute.coverage import question_parts
    media = [s.tool for s in trace.plan.steps if s.kind == "tool" and s.tool in MEDIA_TOOLS] if trace.plan else []
    if media:  # an attached image or recording: one measurement question, or the model path
        if why:
            return None, why
        if len(question_parts(trace.query)) > 1:
            return None, "the question has more than one part; the measurement answers only one"
        failed = [s for s in trace.steps if s.step.kind == "tool" and s.status != "ok"]
        if failed:
            return None, f"tool step '{failed[0].step.tool}' did not produce a measurement ({failed[0].status})"
        result = dict(tool_results).get(media[0])
        if result is None:
            return None, f"the {media[0]} tool produced no result"
        return complete_media(trace, media[0], result, rerun, recheck(media[0]) if recheck else None)
    if len(question_parts(trace.query)) > 1 and (why is None or why.startswith("the question has more than one part")):
        done, why_not = compound(trace, estimate)  # every part answered locally: still zero calls
        if done is not None:
            return done, "completed part by part from local evidence with no model call"
        return None, f"the question has more than one part; {why_not}"
    if why:
        return None, why
    failed = [s for s in trace.steps if s.step.kind == "tool" and s.status == "failed"]
    if failed:
        return None, f"tool step '{failed[0].step.tool}' failed"
    from neuroroute.confidence import uninterpreted_calculation
    if uninterpreted_calculation(trace) is not None:
        return None, "the calculator could not interpret the calculation, so the model answers"
    results = dict(tool_results)
    sources = [n for n in (CALC_TOOL, REF_TOOL) if n in results]
    if len(sources) != 1:
        return None, ("no deterministic source answered the question" if not sources
                      else "more than one deterministic source answered; the model reconciles them")
    name = sources[0]
    r = results[name]
    again = rerun(name)
    same = (again.status == r.status and again.output == r.output
            and (again.evidence.model_dump() if again.evidence else None) == (r.evidence.model_dump() if r.evidence else None))
    checks: list[tuple[bool, str]] = [(same, "re-running the tool on the same question gave the identical result"
                                             + ("" if same else " (it did NOT)"))]
    if name == CALC_TOOL:
        kind = _calc_kind(r.output)
        if kind is None:
            return None, f"the calculator result '{r.output[:60]}' is not a form that can be completed without a model"
        if extra := second_part(trace.query, CALC_TOOL, kind):
            return None, f"the question has more than one part ('{extra}'); the calculator answers only one"
        if kind == "arithmetic":
            from neuroroute.tools.calculator import word_expression
            spoken = word_expression(trace.query) is not None
            sig = estimate.signals if estimate is not None else None
            if not spoken and not (sig is not None and sig.bare_arithmetic):
                return None, "the expression is part of a longer question, which the model answers"
        checks.append({"arithmetic": _validate_arithmetic, "range count": _validate_count,
                       "money": _validate_money}[kind](r.output))
        answer = format_calculator(r.output, kind)
        done = DeterministicCompletion(source="calculator", detail=kind, answer=answer, evidence=r.output,
                                       validation=[c for _, c in checks])
    else:
        ev = r.evidence
        if ev is None:
            return None, "the reference result carries no evidence record"
        if extra := second_part(trace.query, REF_TOOL, ev.collection):
            return None, f"the question has more than one part ('{extra}'); the reference answers only one lookup"
        if not ev.complete or ev.assumptions:
            return None, f"the reference answer rests on an assumption ({'; '.join(ev.assumptions) or 'incomplete'})"
        checks.extend(_validate_reference(ev))
        answer = format_reference(ev)
        done = DeterministicCompletion(source="trusted_reference", detail=ev.collection, answer=answer,
                                       evidence=f"{ev.record_id}: {ev.answer}", validation=[c for _, c in checks],
                                       source_urls=list(ev.source_urls))
    bad = [c for ok, c in checks if not ok]
    if bad:
        return None, f"validation did not pass: {bad[0]}"
    return done, f"completed by the {name.replace('_', ' ')} ({done.detail}) with no model call"


def format_calculator(out: str, kind: str) -> str:
    if kind == "arithmetic":
        return f"{out}"
    if kind == "range count":
        m = RE_COUNT_OUT.match(out)
        return f"{m.group('n')} ({m.group('body')})"
    m = RE_MONEY_OUT.match(out)
    label = m.group("label")
    return f"The {label} is {'≈ ' if m.group('rel') == '≈' else ''}${m.group('val')} ({m.group('steps')})."


def format_reference(ev: ReferenceEvidence) -> str:
    return f"{ev.answer}. Source: {ev.source_name} (retrieved {ev.retrieved})."


def compound(trace: Trace, estimate: Estimate | None) -> tuple[DeterministicCompletion | None, str]:
    """A compound question (neuroroute.parts) whose EVERY part a local source answers, validated part by part
    exactly as a single-part completion is ("Convert 100 F to C and 0 C to F"). One part without a local answer
    sends the whole question to the model (neuroroute.coverage then checks the draft part by part)."""
    from neuroroute import coverage
    from neuroroute.tools.calculator import word_expression

    if any(s.kind in ("verify", "retrieval") for s in trace.plan.steps):
        return None, "the plan needs a source check or a document"
    if estimate is not None and (estimate.risk >= RISK_LIMIT or estimate.long_form):
        return None, "high-risk or long-form question"
    if trace.plan.answer_length == "detailed" or RE_EXPLAIN_REQUEST.search(trace.query):
        return None, "an explanation or detailed answer was asked for"
    parts = coverage.question_parts(trace.query)
    if len(parts) < 2:
        return None, "not a compound question"
    missing = [p.text for p in parts if p.source is None]
    if missing:
        return None, f"no local source answers part '{missing[0]}'"
    coverage.question_parts.cache_clear()              # determinism: every lookup runs again from scratch
    again = coverage.question_parts(trace.query)
    same = [(p.source, p.calc_output, p.evidence.model_dump() if p.evidence else None) for p in parts] ==            [(p.source, p.calc_output, p.evidence.model_dump() if p.evidence else None) for p in again]
    checks: list[tuple[bool, str]] = [(same, "re-running every part's lookup gave identical results"
                                             + ("" if same else " (it did NOT)"))]
    answers, evidence, urls = [], [], []
    for i, p in enumerate(parts, 1):
        if p.source == REF_TOOL:
            ev = p.evidence
            if not ev.complete or ev.assumptions:
                return None, f"part {i}'s reference answer rests on an assumption"
            checks.extend(_validate_reference(ev))
            answers.append(f"{i}. {ev.answer}.")
            evidence.append(f"part {i}: {ev.record_id}: {ev.answer}")
            urls += [u for u in ev.source_urls if u not in urls]
        elif p.source == CALC_TOOL:
            kind = _calc_kind(p.calc_output)
            if kind is None:
                return None, f"part {i}'s calculator result is not a form that can be completed without a model"
            if (kind == "arithmetic" and word_expression(p.text) is None and word_expression(f"What is {p.text}?") is None
                    and not RE_ARITH_PART.match(p.text)):
                return None, f"part {i}'s expression is inside a longer request, which the model answers"
            checks.append({"arithmetic": _validate_arithmetic, "range count": _validate_count,
                           "money": _validate_money}[kind](p.calc_output))
            text = format_calculator(p.calc_output, kind)
            answers.append(f"{i}. {text}" + ("" if text.endswith(".") else "."))
            evidence.append(f"part {i}: calculator: {p.calc_output}")
        else:   # coverage.DERIVED: settled by an earlier part's validated local answer (and a validated conversion)
            checks.append(coverage.recheck(p))   # a second, independent computation of the comparison's answer
            if p.evidence is not None:
                checks.extend(_validate_reference(p.evidence))
                urls += [u for u in p.evidence.source_urls if u not in urls]
            answers.append(f"{i}. {p.calc_output}")
            evidence.append(f"part {i}: comparison: {p.calc_output}"
                            + (f" ({p.evidence.record_id}: {p.evidence.answer})" if p.evidence is not None else ""))
    bad = [c for ok, c in checks if not ok]
    if bad:
        return None, f"validation did not pass: {bad[0]}"
    refs = [p.evidence for p in parts if p.source == REF_TOOL]
    source = "trusted_reference" if refs else "calculator"
    tail = f" Source: {refs[0].source_name} (retrieved {refs[0].retrieved})." if refs else ""
    return DeterministicCompletion(source=source, detail=f"compound ({len(parts)} parts)",
                                   answer=" ".join(answers) + tail, evidence="; ".join(evidence),
                                   validation=[c for _, c in checks], source_urls=urls), ""


# "What is 734 * 19": the part is the expression itself (optionally after "what is" / "calculate").
RE_ARITH_PART = re.compile(r"^(?:what(?:'s| is)|calculate|compute|find)?\s*[\d.,\s+\-*/×÷^()x]+$", re.I)
