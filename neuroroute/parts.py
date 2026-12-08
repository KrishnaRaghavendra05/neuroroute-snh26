"""Requested parts of a question (deterministic, local; no model).

A question has more than one part when a second REQUEST is joined to the first. The rule is grammatical, not a
phrase list: a join ("and", "also", "plus", "then", "as well as", ";", or a new sentence) counts only when what
follows it starts a new request. That means one of:
  * a wh-word ("... and who discovered it?");
  * a request verb ("... and compare it with 12 pounds", "..., and explain why");
  * an auxiliary question about something already named ("... and is it more than 10000?");
  * an elliptical request in a request sentence ("What is the symbol for gold and the symbol for silver?");
  * a second complete conversion or calculation when the first part is one ("100 F to C and 0 C to F",
    "125 times 8 and 3 times 4").

So "the difference between Fe and Cu", "Pride and Prejudice" and "divisible by 4 or 6" stay one part. Statement
sentences inside a question ("It is copper.", a word problem's setup) are context, not requested parts.
"""
from __future__ import annotations

import re

WH = r"(?:what|who|whom|whose|which|when|where|why|how)"
REQUEST_VERBS = (r"(?:explain|describe|compare|contrast|convert|list|name|give|tell|show|calculate|compute|find|"
                 r"define|state|identify|summari[sz]e|estimate|translate|spell|outline)")
AUX_QUESTION = (r"(?:is|are|was|were|does|do|did|can|could|will|would|should|has|have)\s+"
                r"(?:it|they|he|she|this|that|there|these|those|its|the|either|both)\b")
RE_NEW_REQUEST = re.compile(rf"(?:(?:in|on|at|from|by|for|with|to|of|into|during|since|until)\s+(?={WH}\b))?"
                            rf"(?:{WH}|{REQUEST_VERBS}|{AUX_QUESTION})\b", re.I)   # "... and in which museum is it?"
RE_JOIN = re.compile(r"\s*;\s*|,?\s+(?:and\s+also|and\s+then|as\s+well\s+as|and|also|plus|then)\s+", re.I)
RE_CONVERSION = re.compile(r"-?\d[\d.,]*\s*(?:deg(?:rees?)?\s+)?°?\s*[A-Za-z]+\.?\s+(?:to|into|in)\s+[A-Za-z°]",
                           re.I)
# A second calculation after a join ("What is 125 times 8 and 3 times 4?") when the first part holds one.
RE_ARITH = re.compile(r"-?\d[\d,.]*\s*(?:[-+*/×÷^x]|times|multiplied by|divided by|minus|to the power of)\s*-?\d",
                      re.I)
# An elliptical second request: "What is the symbol for gold and the symbol for silver?" (a noun phrase that
# names what is asked: determiner, up to three words, then of/for/in).
RE_NP_REQUEST = re.compile(r"(?:the|its|their|his|her)\s+(?:[A-Za-z-]+\s+){1,3}?(?:of|for|in)\s+\S", re.I)
RE_ELLIPSIS = re.compile(r"(?:in|for|of|to|with|into)\s+-?\d", re.I)   # "..., and in 3 pounds": the same request again
RE_DIGIT = re.compile(r"\d")
RE_LEADING_JOIN = re.compile(r"^(?:and\s+also|and\s+then|and|also|plus|then)\s+", re.I)
RE_SENTENCE = re.compile(r"(?<=[.?!])\s+(?=\S)")


# An elliptical follow-up that names another attribute of something already asked about: "..., and its melting
# point?" (a possessive and a short noun phrase, nothing else).
RE_POSSESSIVE_NP = re.compile(r"(?:its|their|his|her)\s+[a-z][a-z-]*(?:\s+[a-z][a-z-]*){0,3}\s*[?.!]?\s*$", re.I)
# Distribution over a coordinated list inside one request (grammatical, no phrase list). An ATTRIBUTE is one to
# three lower-case words that are not themselves joins, prepositions or determiners.
_A = r"(?!(?:and|or|of|for|the|its|between|from|to|in)\b)[a-z][a-z-]*(?:\s+(?!(?:and|or|of|for|between|from|to|in)\b)[a-z][a-z-]*){0,2}"
_LEAD = (r"(?P<pre>(?:what|which)\s+(?:is|are|was|were)\s+|(?:give|name|list|state|tell)\s+(?:me\s+)?|"
         r"i\s+(?:want|need)\s+(?:to\s+know\s+)?)")
_ATTR_LIST = rf"(?P<attrs>{_A}(?:\s*,\s*(?:the\s+|its\s+)?{_A})*\s*,?\s+and\s+(?:the\s+|its\s+)?{_A})"
# "What are the symbol, atomic number and melting point of iron?" -> one part per attribute, same entity.
RE_SHARED_ENTITY = re.compile(rf"^{_LEAD}(?:the\s+)?{_ATTR_LIST}\s+(?P<prep>of|for)\s+(?P<ent>\S.*?)\s*[?.!]?$", re.I)
# "What is gold's symbol and melting point?" -> one part per attribute.
RE_POSSESSIVE_LIST = re.compile(rf"^{_LEAD}(?P<ent>[A-Za-z][\w-]*(?:\s+[A-Z][\w-]*)*)'s\s+{_ATTR_LIST}\s*[?.!]?$", re.I)
# "What are the symbols for gold and silver?" -> one part per entity, same attribute.
_E = r"[A-Za-z][\w-]*(?:\s+[A-Z][\w-]*)*"
RE_SHARED_ATTR = re.compile(rf"^{_LEAD}(?:the\s+)?(?P<attr>{_A})\s+(?P<prep>of|for)\s+"
                            rf"(?P<ents>{_E}(?:\s*,\s*{_E})*\s*,?\s+and\s+{_E})\s*[?.!]?$", re.I)
RE_LIST_SPLIT = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.I)
RE_DET = re.compile(r"^(?:the|its)\s+", re.I)


def _singular(phrase: str) -> str:
    head, _, last = phrase.rpartition(" ")
    if last.lower().endswith("ies") and len(last) > 4:
        last = last[:-3] + "y"
    elif last.lower().endswith("s") and not last.lower().endswith(("ss", "us", "is")):
        last = last[:-1]
    return f"{head} {last}".strip()


def _is_plural(phrase: str) -> bool:
    return _singular(phrase) != phrase


def _registry_entity(name: str) -> bool:
    """An entity the trusted element registry names (so "gold and silver" are two entities, while "Trinidad and
    Tobago" or "Pride and Prejudice" are one name)."""
    from neuroroute.tools import facts
    idx = facts.elements()
    return name.lower() in idx.by_name or name in idx.by_symbol


def _distribute(s: str) -> list[str] | None:
    """A coordinated list inside one request, spelled out as one request per item; None when nothing to do."""
    text = s.strip()
    pre_is = lambda pre: re.sub(r"\b(?:are|were)\b", lambda m: "is" if m.group(0).lower() == "are" else "was",  # noqa
                                pre, flags=re.I)
    if m := RE_SHARED_ENTITY.match(text):
        attrs = [RE_DET.sub("", a) for a in RE_LIST_SPLIT.split(m.group("attrs")) if a.strip()]
        if len(attrs) > 1:   # each attribute keeps its own number: "the symbol of iron", "the pros of solar power"
            pre = m.group("pre")
            return [f"{pre if _is_plural(a) else pre_is(pre)}the {a} {m.group('prep')} {m.group('ent')}" for a in attrs]
    if m := RE_POSSESSIVE_LIST.match(text):
        attrs = [RE_DET.sub("", a) for a in RE_LIST_SPLIT.split(m.group("attrs")) if a.strip()]
        if len(attrs) > 1:
            return [f"{pre_is(m.group('pre'))}{m.group('ent')}'s {a}" for a in attrs]
    if m := RE_SHARED_ATTR.match(text):
        ents = [e for e in RE_LIST_SPLIT.split(m.group("ents")) if e.strip()]
        attr = m.group("attr")
        # several entities only when the attribute is plural ("the capitals of ...") or the registry names each
        if len(ents) > 1 and (_is_plural(attr) or all(_registry_entity(e) for e in ents)):
            return [f"{pre_is(m.group('pre'))}the {_singular(attr)} {m.group('prep')} {e}" for e in ents]
    return None


def _is_request_sentence(s: str) -> bool:
    return s.rstrip().endswith("?") or bool(RE_NEW_REQUEST.match(s.strip()))


def _split_sentence(s: str) -> list[str]:
    out, last = [], 0
    for m in RE_JOIN.finditer(s):
        left, right = s[last:m.start()], s[m.end():]
        if (RE_NEW_REQUEST.match(right) or (RE_CONVERSION.match(right) and RE_CONVERSION.search(left))
                or (RE_ELLIPSIS.match(right) and RE_DIGIT.search(left))
                or (RE_ARITH.match(right) and RE_ARITH.search(left))
                or ((RE_NP_REQUEST.match(right) or RE_POSSESSIVE_NP.match(right))
                    and RE_NEW_REQUEST.match(s.strip()))):
            out.append(left)
            last = m.end()
    out.append(s[last:])
    return out


def analyse(query: str) -> tuple[list[str], str]:
    """(requested parts in order, context). Context is the question's statement sentences (a word problem's
    setup), which a tool needs to answer each part."""
    text = re.sub(r"\s+", " ", query).strip()
    if not text:
        return [], ""
    sentences = RE_SENTENCE.split(text)
    asked = [s for s in sentences if _is_request_sentence(s)] or [text]
    context = " ".join(s for s in sentences if s not in asked)
    parts = []
    for s in asked:
        for p in _split_sentence(s):
            p = RE_LEADING_JOIN.sub("", p.strip(" ,;.?!"))
            parts += _distribute(p) or [p]
    return ([p for p in parts if p] or [text.strip(" ?.!")]), context


def split_parts(query: str) -> list[str]:
    """The requested parts, in order (at least one: the whole question when nothing is joined)."""
    return analyse(query)[0]
