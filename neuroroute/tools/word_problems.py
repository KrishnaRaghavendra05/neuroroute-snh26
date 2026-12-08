"""Deterministic money word problems whose every quantity is stated in the question itself.

    word_problem(query) -> ToolResult | None

None: not a money word problem (no "$" amount, or no question about a total, a price or change).
Otherwise exactly one of:
  ok        every number in the question was used by a recognised construct, and the result
            reads "total = $X (derivation)" / "sale price = $X (...)" / "change = $X (...)"
  error     error_kind "ambiguous": the question is well formed but leaves something essential open
            (a bundle size that does not divide the quantity, a discount with no clear target, a
            recurring charge with no number of periods, an item with no price); detail names it
  error     error_kind "unsupported_calculation": well-formed language the solver does not handle
            (taxes, tips, interest, splitting, unit conversions, a number it could not place).
            Never a partial result: one unexplained number means no result at all.

Recognised constructs (case-insensitive; Decimal arithmetic; no eval):
  one-time fee          "a $30 sign-up fee", "a registration fee of $15", "$12 delivery charge"
  recurring rate        "$18 per month" / "$18 a week" / "$300 yearly" + a count "for (the first) 7 months"
  unit price            "pens cost $3 each", "folders are $5 apiece", "$2 per muffin", "4 pens at $3 each"
  bundle price          "candles at 4 for $10", "4 candles for $10" (not after a purchase verb)
  base price            "a laptop priced at $1,200", "a $1,200 laptop", "a coat that costs $80"
  purchases             "buys 8 candles and a $9 vase", "orders two pizzas", "4 pens at $3 each"
  fixed discount        "$4 off", "a $4-off voucher", "a $4 discount", "a discount of $4" [on the total/<item>]
  percentage discount   "15% off", "a 20% discount", "a discount of 10%" [on the total/<item>]
  payment and change    "pays with a $50 bill" + "how much change"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from neuroroute.schemas import ToolResult

_AMT = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
MONEY = rf"\$\s?(?P<amt>{_AMT})(?!\d|[.,]\d)"  # never a prefix of a longer amount
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1, "a single": 1}
_QTY = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
_UNIT = r"month|week|year|day|semester|term|night|quarter"
_ADVERB = {"monthly": "month", "weekly": "week", "yearly": "year", "annually": "year", "daily": "day",
           "nightly": "night", "quarterly": "quarter"}
_FEE = (r"joining|sign-?up|set-?up|registration|enrol?ment|activation|installation|initiation|application|"
        r"one-time|admission|entry|delivery|shipping|service|booking|processing|cleaning|membership|startup")
_BUY = r"buys|bought|buy|orders|ordered|order|purchases|purchased|purchase|gets|got|picks up|picked up|adds|takes"
# Language this solver does not compute; any occurrence means "unsupported", never a partial answer.
_UNSUPPORTED = re.compile(
    r"\b(?:tax(?:es)?|tips?|gratuity|interest|compound(?:ed|ing)?|split|share[sd]?|per person|each person|"
    r"half|twice|double|triple|thrice|refund(?:ed|s)?|returns?|returned|free|except|unless|average|"
    r"exchange rate|convert|commission|wage|salary|hourly|per hour|budget|left over|leftover|remaining|"
    r"profit|loss|deposit|instead|every other|percent of|% of|times as)\b", re.I)
_ASK_CHANGE = re.compile(r"\bhow much change\b|\bwhat (?:is|was|will be) (?:the|her|his|their) change\b", re.I)
_ASK_TOTAL = re.compile(
    r"\bhow much (?:does|do|did|will|would|should|must)\b[^?.]*?\b(?:pay|spend|cost|owe|be charged|charge)\b"
    r"|\bhow much (?:is|was|will be|would be) (?:the |her |his |their )?(?:total|bill|cost|order)\b"
    r"|\bwhat (?:is|was|will be|would be) (?:the |her |his |their )?(?:total |final |sale |new |discounted |"
    r"overall |combined )?(?:cost|price|amount|bill|total)\b"
    r"|\b(?:the )?total cost\b|\bin total\b|\baltogether\b", re.I)
_ASK_OTHER = re.compile(r"\bhow many\b|\bhow long\b|\bwhich\b|\bwho\b|\bwhen\b|\bsav(?:e|es|ed|ing|ings)\b", re.I)
_NUMERIC = re.compile(rf"\$\s?(?:{_AMT})|(?:{_AMT})\s?(?:%|percent\b)|(?<![\w.]){_AMT}(?![\w])", re.I)
_SENT_END = re.compile(r"[.;?!](?:\s|$)|,\s*then\b|\s+then\b|\s+and\s+(?:then\s+)?(?:pays|uses|applies|hands|gives)\b", re.I)


def _dec(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


def _qty(text: str) -> int:
    t = text.lower().strip()
    return int(t) if t.isdigit() else _NUM_WORDS[t]


def _singular(word: str) -> str:
    w = word.lower().strip("-")
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(?:s|x|z|ch|sh)es$", w):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _money(d: Decimal) -> str:
    d = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if d != d.to_integral_value() else d
    return f"${d:,.2f}" if d != d.to_integral_value() else f"${int(d):,}"


@dataclass
class _Parse:
    query: str
    used: list[tuple[int, int]] = field(default_factory=list)       # spans of consumed numeric tokens
    fees: list[tuple[str, Decimal]] = field(default_factory=list)
    rates: list[tuple[str, Decimal]] = field(default_factory=list)  # (unit, amount per unit)
    counts: list[tuple[str, int]] = field(default_factory=list)     # (unit, n)
    unit_price: dict[str, Decimal] = field(default_factory=dict)
    bundle: dict[str, tuple[int, Decimal]] = field(default_factory=dict)
    base: list[tuple[str, Decimal]] = field(default_factory=list)
    purchases: list[dict] = field(default_factory=list)
    discounts: list[dict] = field(default_factory=list)            # {kind, value, target, pos}
    payment: Decimal | None = None
    priced_used: set[str] = field(default_factory=set)

    def take(self, m: re.Match, group: str = "amt") -> None:
        self.used.append(m.span(group))

    def free(self, m: re.Match, group: str = "amt") -> bool:
        s, e = m.span(group)
        return not any(a < e and s < b for a, b in self.used)


class _Unclear(Exception):
    """kind "ambiguous": detail says what is open; question is what to ask the user."""

    def __init__(self, kind: str, detail: str, question: str = ""):
        super().__init__(detail)
        self.kind, self.detail, self.question = kind, detail, question


def _parse(q: str) -> _Parse:
    p = _Parse(q)
    # recurring rates (before fees: "$30 monthly membership fee" is recurring)
    for m in re.finditer(rf"{MONEY}\s*(?:(?:per|a|an|each|every|/)\s*(?P<unit>{_UNIT})\b|(?P<adv>{'|'.join(_ADVERB)})\b)", q, re.I):
        if p.free(m):
            p.take(m)
            p.rates.append(((m.group("unit") or _ADVERB[m.group("adv").lower()]).lower(), _dec(m.group("amt"))))
    for m in re.finditer(rf"(?P<adv>{'|'.join(_ADVERB)})\s+(?:\w+\s+)?(?:fee|charge|rate|payment|subscription|rent)\s+of\s+{MONEY}", q, re.I):
        if p.free(m):
            p.take(m)
            p.rates.append((_ADVERB[m.group("adv").lower()], _dec(m.group("amt"))))
    for m in re.finditer(rf"\b(?:for|over|during|after)?\s*(?:the\s+)?(?:first|next|last)?\s*(?P<n>{_QTY})\s+(?P<unit>{_UNIT})s?\b", q, re.I):
        if m.group("n").isdigit() and not p.free(m, "n"):
            continue
        if m.group("n").isdigit():
            p.take(m, "n")
        p.counts.append((m.group("unit").lower(), _qty(m.group("n"))))
    # one-time fees
    for rx in (rf"{MONEY}\s+(?:(?:one-time|non-refundable|initial|flat)\s+)?(?:{_FEE})\s+(?:fee|charge)\b",
               rf"\b(?:a|an|the)\s+(?:one-time\s+)?(?:{_FEE})\s+(?:fee|charge)\s+of\s+{MONEY}"):
        for m in re.finditer(rx, q, re.I):
            if p.free(m):
                p.take(m)
                p.fees.append((m.group(0).strip(), _dec(m.group("amt"))))
    # bundle prices: "<items> at 3 for $4.50" / "3 <items> for $4.50" (not right after a purchase verb)
    for m in re.finditer(rf"\b(?P<item>[a-z]+)\s+(?:(?:sell|sells|are sold|are|go|come)\s+)?(?:at|for)\s+"
                         rf"(?P<n>{_QTY})\s+for\s+{MONEY}", q, re.I):
        if p.free(m) and (not m.group("n").isdigit() or p.free(m, "n")):
            p.take(m)
            if m.group("n").isdigit():
                p.take(m, "n")
            p.bundle[_singular(m.group("item"))] = (_qty(m.group("n")), _dec(m.group("amt")))
    for m in re.finditer(rf"(?<!\w)(?P<n>{_QTY})\s+(?P<item>[a-z]+)\s+(?:for|at)\s+{MONEY}(?!\s*(?:each|apiece))", q, re.I):
        before = q[:m.start()].rstrip().lower()
        if re.search(rf"(?:{_BUY})$", before) or not p.free(m):
            continue
        p.take(m)
        if m.group("n").isdigit():
            p.take(m, "n")
        p.bundle[_singular(m.group("item"))] = (_qty(m.group("n")), _dec(m.group("amt")))
    # unit prices
    unit_rx = (
        rf"\b(?P<item>[a-z]+)\s+(?:cost|costs|are|is|sell for|sells for|sold for|are priced at|is priced at|"
        rf"go for|goes for)\s+{MONEY}\s*(?:each|apiece|a piece|per (?:item|piece|unit|one)\b|(?:per|a|an)\s+(?P<item2>[a-z]+))",
        rf"{MONEY}\s+(?:per|for each|for every|each for|a|an)\s+(?P<item>[a-z]+)",
    )
    for rx in unit_rx:
        for m in re.finditer(rx, q, re.I):
            item = _singular(m.group("item"))
            if not p.free(m) or re.fullmatch(_UNIT, item):
                continue
            if "item2" in m.groupdict() and m.group("item2") and _singular(m.group("item2")) != item \
                    and not re.fullmatch(r"item|piece|unit|one", m.group("item2"), re.I):
                continue
            p.take(m)
            p.unit_price[item] = _dec(m.group("amt"))
    # purchases (a list after a purchase verb)
    for v in re.finditer(rf"\b(?:{_BUY})\s+", q, re.I):
        end_m = _SENT_END.search(q, v.end())
        seg_end = end_m.start() if end_m else len(q)
        segment = q[v.end():seg_end]
        offset = v.end()
        for part in re.finditer(r"[^,]+?(?=,\s*(?:and\s+)?|\s+and\s+|\s+plus\s+|$)", segment):
            text = part.group(0)
            base = offset + part.start()
            m = re.match(rf"\s*(?:and\s+|plus\s+)?(?P<q>{_QTY}|a single|a|an)\s+(?:{MONEY}\s+)?"
                         rf"(?P<item>[a-z][a-z-]*(?:\s+of\s+[a-z][a-z-]*|\s+[a-z][a-z-]*)?)"
                         rf"(?:\s+(?:at|for)\s+\$\s?(?P<amt2>{_AMT})\s*(?P<each>each|apiece)?)?\s*$", text, re.I)
            if not m:
                continue
            words = m.group("item").split()
            head = _singular(words[0] if "of" in words[1:2] else words[-1])  # "bag of chips" -> bag
            if head in ("coupon", "discount", "voucher", "bill", "note") or re.fullmatch(_UNIT, head):
                continue
            entry = {"qty": _qty(m.group("q")), "item": " ".join(words), "head": head, "price": None, "total": None}
            if m.group("q").isdigit():
                p.used.append((base + m.start("q"), base + m.end("q")))
            if m.group("amt"):
                p.used.append((base + m.start("amt"), base + m.end("amt")))
                entry["price"] = _dec(m.group("amt"))
            if m.group("amt2"):
                p.used.append((base + m.start("amt2"), base + m.end("amt2")))
                if m.group("each"):
                    entry["price"] = _dec(m.group("amt2"))
                else:
                    entry["total"] = _dec(m.group("amt2"))
            p.purchases.append(entry)
    # "a coffee costs $4" is a unit price when coffees are bought; otherwise it is a base price (below)
    bought = {e["head"] for e in p.purchases}
    for m in re.finditer(rf"\b(?:a|an|one)\s+(?P<item>[a-z]+)\s+(?:costs|is|sells for|goes for|is priced at)\s+"
                         rf"{MONEY}(?!\s*(?:-\s*off|off|discount))", q, re.I):
        item = _singular(m.group("item"))
        if p.free(m) and item in bought and item not in p.unit_price:
            p.take(m)
            p.unit_price[item] = _dec(m.group("amt"))
    # base price of a single thing
    for m in re.finditer(rf"\b(?:priced at|costs?|marked at|listed at|retails? for|sells? for|price of|is)\s+{MONEY}(?!\s*(?:each|apiece|per|a |an |off|-off|discount))", q, re.I):
        if p.free(m):
            p.take(m)
            p.base.append((m.group(0), _dec(m.group("amt"))))
    for m in re.finditer(rf"\b(?:a|an|the)\s+{MONEY}\s+(?P<item>[a-z]+)\b(?!\s+(?:fee|charge|off|discount|coupon|bill|note|voucher))", q, re.I):
        if p.free(m) and not p.purchases:
            p.take(m)
            p.base.append((m.group("item"), _dec(m.group("amt"))))
    # discounts
    target_rx = r"(?:\s+(?:coupon|voucher|discount))?(?:\s+(?:on|off)\s+(?:the\s+|her\s+|his\s+|their\s+)?(?P<target>[a-z]+))?"
    for m in re.finditer(rf"{MONEY}(?:\s*-\s*|\s+)off\b{target_rx}", q, re.I):
        if p.free(m):
            p.take(m)
            p.discounts.append({"kind": "fixed", "value": _dec(m.group("amt")), "target": m.group("target"), "pos": m.start()})
    for rx in (rf"{MONEY}\s+(?:discount|coupon|voucher|rebate){target_rx}", rf"\bdiscount of {MONEY}{target_rx}"):
        for m in re.finditer(rx, q, re.I):
            if p.free(m):
                p.take(m)
                p.discounts.append({"kind": "fixed", "value": _dec(m.group("amt")), "target": m.group("target"),
                                    "pos": m.start()})
    pct_rx = (rf"(?P<amt>{_AMT})\s?(?:%|percent\b)(?:\s*-\s*|\s+)(?:off|discount)\b{target_rx}",
              rf"\b(?:discount(?:ed)? (?:of|by)|reduced by|marked down by) (?P<amt>{_AMT})\s?(?:%|percent\b){target_rx}")
    for m in (m for rx in pct_rx for m in re.finditer(rx, q, re.I)):
        g = "amt"
        span = m.span(g)
        if any(a < span[1] and span[0] < b for a, b in p.used):
            continue
        p.used.append((span[0], m.end(g) + (1 if q[m.end(g):m.end(g) + 1] == "%" else 0)))
        p.discounts.append({"kind": "percent", "value": _dec(m.group(g)), "target": m.group("target"), "pos": m.start()})
    # payment
    pay_rx = (rf"\b(?:pays?|paid|paying)\s+(?:with|using)\s+(?:a\s+|an\s+)?{MONEY}",
              rf"\b(?:gives|hands|hand|give)\s+(?:the\s+\w+\s+)?{MONEY}")
    for m in (m for rx in pay_rx for m in re.finditer(rx, q, re.I)):
        if p.free(m):
            p.take(m)
            p.payment = _dec(m.group("amt"))
    return p


def _uncovered(p: _Parse) -> list[str]:
    out = []
    for m in _NUMERIC.finditer(p.query):
        s, e = m.span()
        core = re.search(r"\d", m.group(0))
        cs = s + core.start()
        if not any(a <= cs < b for a, b in p.used):
            out.append(m.group(0).strip())
    return out


def _price_of(p: _Parse, entry: dict) -> tuple[Decimal, str]:
    qty, head = entry["qty"], entry["head"]
    if entry["total"] is not None:
        return entry["total"], f"{qty} {entry['item']} for {_money(entry['total'])}"
    if entry["price"] is not None:
        return entry["price"] * qty, f"{qty} × {_money(entry['price'])} {entry['item']} = {_money(entry['price'] * qty)}"
    if head in p.unit_price:
        p.priced_used.add(head)
        u = p.unit_price[head]
        return u * qty, f"{qty} {entry['item']} × {_money(u)} = {_money(u * qty)}"
    if head in p.bundle:
        p.priced_used.add(head)
        n, amt = p.bundle[head]
        if qty % n:
            raise _Unclear("ambiguous", f"{entry['item']} are priced {n} for {_money(amt)}, but {qty} are bought "
                                    f"(not a multiple of {n}); the price of a single one is not stated",
                       f"{entry['item'].capitalize()} are priced {n} for {_money(amt)}, but {qty} are bought. "
                       f"What does a single {head} cost?")
        sets = qty // n
        return amt * sets, f"{qty} {entry['item']} at {n} for {_money(amt)} = {sets} × {_money(amt)} = {_money(amt * sets)}"
    raise _Unclear("ambiguous", f"no price is given for the {entry['item']}", f"What does one {head} cost?")


def word_problem(query: str) -> ToolResult | None:
    if "$" not in query:
        return None
    asks_change = bool(_ASK_CHANGE.search(query))
    asks_total = bool(_ASK_TOTAL.search(query))
    if not (asks_change or asks_total):
        return None
    if _ASK_OTHER.search(query) and not asks_change and not re.search(r"\bhow much\b", query, re.I):
        return None
    try:
        return _solve(query, asks_change)
    except _Unclear as u:
        return ToolResult(status="error", error_kind=u.kind, detail=f"{u.kind.replace('_', ' ')}: {u.detail}",
                          clarification=u.question)


def _unsupported(why: str) -> ToolResult:
    return ToolResult(status="error", error_kind="unsupported_calculation",
                      detail=f"unsupported calculation: {why}; the calculator did not compute a result")


def _solve(query: str, asks_change: bool) -> ToolResult:
    if m := _UNSUPPORTED.search(query):
        return _unsupported(f"the question involves '{m.group(0)}', which the calculator does not compute")
    p = _parse(query)
    left = _uncovered(p)
    if left:
        return _unsupported(f"could not account for {', '.join(repr(x) for x in left)} in the question "
                            f"(no number is ever dropped or guessed)")
    steps: list[str] = []
    total = Decimal(0)
    items: dict[str, Decimal] = {}
    for name, amt in p.fees:
        total += amt
        steps.append(f"{name} {_money(amt)}" if not name.startswith("$") else f"one-time {name}")
    if p.rates:
        units = {u for u, _ in p.rates}
        if len(units) > 1:
            raise _Unclear("ambiguous", f"charges are given per {' and per '.join(sorted(units))}; "
                                        f"the conversion between them is not stated",
                           f"Charges are given per {' and per '.join(sorted(units))}. How many of each period "
                           f"should the total cover?")
        unit = units.pop()
        counts = [n for u, n in p.counts if u == unit]
        others = [f"{n} {u}s" for u, n in p.counts if u != unit]
        if others:
            raise _Unclear("ambiguous", f"the charge is per {unit} but the period is given as {', '.join(others)}",
                           f"The charge is per {unit}, but the period is given as {', '.join(others)}. "
                           f"How many {unit}s should be charged?")
        if len(set(counts)) != 1:
            raise _Unclear("ambiguous", f"the charge is per {unit}, but the number of {unit}s is "
                                        f"{'not stated' if not counts else 'stated more than once'}",
                           f"For how many {unit}s should the per-{unit} charge be counted?" if not counts else
                           f"The number of {unit}s is stated more than once "
                           f"({', '.join(str(c) for c in sorted(set(counts)))}). Which one should be used?")
        n = counts[0]
        rate = sum((a for _, a in p.rates), Decimal(0))
        total += rate * n
        steps.append(f"{_money(rate)} per {unit} × {n} {unit}{'s' if n != 1 else ''} = {_money(rate * n)}")
    elif p.counts and (p.fees or p.unit_price or p.purchases):
        raise _Unclear("ambiguous", "a number of periods is given but no per-period charge",
                       "A time period is given, but no charge per period. What is the charge per period?")
    for e in p.purchases:
        amount, how = _price_of(p, e)
        items[e["head"]] = items.get(e["head"], Decimal(0)) + amount
        total += amount
        steps.append(how)
    unused = [k for k in list(p.unit_price) + list(p.bundle) if k not in p.priced_used]
    for k in unused:
        if re.search(rf"\b(?:some|several|a few|a couple of|a number of|many|a bunch of|more)\s+{re.escape(k)}", query, re.I):
            raise _Unclear("ambiguous", f"the number of {k}s bought is not stated", f"How many {k}s were bought?")
    if unused:
        return _unsupported(f"a price is given for {', '.join(unused)} but no quantity bought")
    if p.base:
        if p.purchases or p.fees or p.rates or len(p.base) > 1:
            return _unsupported("a stand-alone price appears alongside other charges; their relation is not clear")
        name, amt = p.base[0]
        total += amt
        items["__base__"] = amt
        steps.append(f"price {_money(amt)}")
    if not steps:
        return _unsupported("no price, fee, rate or purchase was recognised")
    for d in sorted(p.discounts, key=lambda d: d["pos"]):
        target = (d["target"] or "").lower()
        if target in ("total", "order", "bill", "purchase", "everything", "price", "sale"):
            target = ""
        if target and _singular(target) not in items:
            raise _Unclear("ambiguous", f"the discount applies to '{d['target']}', which is not among the items bought",
                           f"The discount is on '{d['target']}', which is not among the items bought. "
                           f"What should the discount apply to?")
        if d["kind"] == "percent":
            if d["value"] > 100:
                raise _Unclear("ambiguous", f"a {d['value']}% discount is more than the whole price",
                               f"A {d['value']}% discount is more than the whole price. What is the correct discount?")
            if not target and len(items) + len(p.fees) + len(p.rates) > 1:
                # No stated target: the whole purchase, unless the discount's own sentence names exactly one of
                # several items ("Shirts are $20 each and 10% off; hats are $15."), which is left open.
                sent = re.split(r"(?<=[.!?;])\s+", query[:d["pos"]])[-1] + query[d["pos"]:].split(".")[0]
                named = [h for h in items if h != "__base__" and re.search(rf"\b{re.escape(h)}", sent, re.I)]
                if len(named) == 1:
                    raise _Unclear("ambiguous", f"it is not stated whether the {d['value']}% discount applies to the "
                                                f"{named[0]}s only or to the whole purchase",
                                   f"Does the {d['value']}% discount apply only to the {named[0]}s, or to the whole "
                                   f"purchase?")
            base = items[_singular(target)] if target else total
            cut = (base * d["value"] / 100)
            total -= cut
            if target:
                items[_singular(target)] -= cut
            steps.append(f"− {d['value']}% of {_money(base)} = − {_money(cut)}")
        else:
            if target:
                items[_singular(target)] -= d["value"]
            total -= d["value"]
            steps.append(f"− {_money(d['value'])} off")
    if total < 0:
        raise _Unclear("ambiguous", f"the discounts exceed the price ({_money(total)})",
                       "The discounts add up to more than the price. Which amounts are correct?")
    label = "total"
    if asks_change:
        if p.payment is None:
            raise _Unclear("ambiguous", "change is asked for, but the amount paid is not stated",
                           "How much money was handed over? The change cannot be worked out without it.")
        if p.payment < total:
            raise _Unclear("ambiguous", f"the amount paid ({_money(p.payment)}) is less than the total ({_money(total)})",
                           f"The amount paid ({_money(p.payment)}) is less than the total ({_money(total)}). "
                           f"How much was actually paid?")
        steps.append(f"total {_money(total)}; paid {_money(p.payment)}")
        total, label = p.payment - total, "change"
    elif p.payment is not None:
        return _unsupported("an amount paid is stated, but the question does not ask for change")
    elif p.discounts and re.search(r"\b(?:sale|discounted|final|new) price\b", query, re.I):
        label = "sale price"
    exact = total == total.quantize(Decimal("0.01"))
    return ToolResult(status="ok", output=f"{label} {'=' if exact else '≈'} {_money(total)} ({'; '.join(steps)})")
