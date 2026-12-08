"""Answer scope: how much answer a question asks for (deterministic, local; no model).

    from neuroroute.answer_scope import classify
    scope = classify("Who all were involved in WW2?", level="easy", long_form=None)
    scope.scope, scope.cap      # ("enumeration", 1024)

Two short questions can need very different answers: "What year did WW2 end?" wants one number, "Who all were
involved in WW2?" wants a list. Difficulty (steps, comparisons, constraints) does not see that difference, so
the estimator records this separate axis. It is read ONLY by the experimental token policy
NR_TOKEN_POLICY=answer_scope (neuroroute.router), which sizes every Auto answer call to the scope's cap; every
other policy ignores it. It never changes difficulty, tier, tools, risk or the call limit.

    scope                 when (cues are whole-word phrases on the question text)          cap
    simple_fact           none of the cues below                                           256
    short_explanation     asks why / how something works / to explain or describe;          512
                          "the difference between X and Y"
    enumeration           asks for a list or a set: "who all", "list", "name the",          1,024
                          "which countries", "what are the main causes", "involved in"
    overview              asks for a history, overview, summary or timeline                1,024
    multi_part            two or more separate requests (neuroroute.parts), each simple    256 per part, 512-1,024
    comparison            asks to compare or contrast, "differences" (plural),             1,536
                          "similarities", "pros and cons", "X vs Y"
    detailed_explanation  asks for detail: "in detail", "in depth", "thoroughly",           2,048
                          "comprehensive", "everything about"
    complex_reasoning     a hard route (the estimator's own difficulty level)              2,048

When several cues match, the largest cap wins and every cue is recorded. An explicit request for brevity ("in one
sentence", "briefly", "in a few words", "just the year") lowers the cap one step: a large scope to BRIEF_REQUEST_CAP
(512), a short explanation to the simple-fact cap (256). It never raises a cap. The caps are STARTING LIMITS TO
BENCHMARK, not measured optima. complex_reasoning is held at 2,048 (the Detailed cap) rather than 4,096 until a
benchmark justifies more. simple_fact starts at 256, not 128: live runs on 2026-12-07 found reasoning models
spending a 128-token cap before writing any visible answer.
"""
from __future__ import annotations

import re

from neuroroute import parts
from neuroroute.schemas import AnswerScope, AnswerScopeKind, Level

CAPS: dict[AnswerScopeKind, int] = {
    "simple_fact": 256,
    "short_explanation": 512,
    "enumeration": 1024,
    "overview": 1024,
    "multi_part": 1024,          # upper bound; the cap is PER_PART_CAP per requested part, at least 512
    "comparison": 1536,
    "detailed_explanation": 2048,
    "complex_reasoning": 2048,
}
PER_PART_CAP = 256
BRIEF_REQUEST_CAP = 512
RE_BRIEF = re.compile(
    r"\b(?:in (?:one|a single|1|two|2) (?:sentence|line|word|phrase)s?|in (?:a )?(?:few|couple of) words|"
    r"one[- ](?:line|word|sentence)|briefly|brief(?:ly)? answer|short answer|be brief|keep it (?:short|brief)|"
    r"just (?:the|a) (?:year|date|name|number|answer|word))\b", re.I)
MULTI_PART_MIN = 512

_PLURAL_SETS = (r"countries|nations|states|people|persons|leaders|players|members|teams|companies|cities|"
                r"languages|planets|elements|events|wars|battles|types|kinds|ways|steps|factors|causes|reasons|"
                r"examples|effects|benefits|risks|features|components|parts|stages|phases|symptoms|uses|"
                r"applications|methods|sources|participants|allies|presidents|kings|queens|rulers|empires|"
                r"books|films|movies|songs|albums|works|inventions|discoveries|achievements|consequences")

CUES: tuple[tuple[AnswerScopeKind, re.Pattern[str]], ...] = (
    ("detailed_explanation", re.compile(
        r"\b(?:in (?:great |full |more )?detail|detailed|in[- ]depth|thorough(?:ly)?|comprehensive(?:ly)?|"
        r"everything (?:about|on)|all (?:about|the details)|at length|fully explain|explain fully|"
        r"full explanation|essay)\b", re.I)),
    ("comparison", re.compile(
        r"\b(?:compare[sd]?|comparing|comparison|contrast(?:s|ed|ing)?|differences|similarities|"
        r"pros and cons|advantages and disadvantages|strengths and weaknesses|versus|vs\.?)(?=\W|$)", re.I)),
    ("overview", re.compile(
        # nouns only with "of"/"on" ("summary judgment", "the overview effect", "a timeline for renewal" are not asks)
        r"\b(?:history of|(?:an |a brief |a short |a general |a quick )?overview (?:of|on)|give (?:me )?an overview|"
        r"summar(?:ise|ize)|(?:a |brief |short )?summary of|timeline of|background (?:of|on|to)|evolution of|"
        r"origins? of|rise and fall|what happened (?:in|during|at|to)|tell me about|story of)\b", re.I)),
    ("enumeration", re.compile(
        # "list" and "name" as request verbs only: "the list price", "name the capital of Peru" are single facts
        rf"(?:^|[.?!;:,]\s*|\b(?:please|you|briefly|and|also|then)\s+)(?:list|enumerate)\b|"
        rf"\b(?:give (?:me )?a list of|(?:who|what|which|where) all|"
        rf"name (?:all|some|every|a few|\d+|two|three|four|five|six|seven|eight|nine|ten)\b|"
        rf"name the (?:\d+|two|three|four|five|six|seven|eight|nine|ten|{_PLURAL_SETS})\b|all (?:the )?(?:{_PLURAL_SETS})|"
        rf"(?:which|what) (?:{_PLURAL_SETS})|"
        rf"what (?:are|were) (?:the |some )?(?:main |key |major |different |common |most important |primary )?"
        rf"(?:{_PLURAL_SETS})|"
        rf"(?:who|which \w+) (?:was|were|is|are) (?:all )?(?:involved|the participants|the members|part of)|"
        rf"involved in|took part in|participated in|members of|participants in)\b", re.I)),
    ("short_explanation", re.compile(
        r"\b(?:why|explain(?:s|ed|ing)?|explanation|describe|description|elaborate|"
        r"how (?:does|do|did|was|were|is|are|can|could|would|should)|what causes|what caused|"
        r"(?:what is|what's) the difference between)\b", re.I)),
)


def classify(query: str, *, level: Level | None, long_form: str | None = None) -> AnswerScope:
    """The answer scope of one question (see the module table). `level` is the estimator's difficulty level;
    `long_form` is its explanation cue (estimator.RE_LONG_FORM), which counts as a short explanation."""
    found: list[tuple[AnswerScopeKind, int, str]] = []
    for kind, rx in CUES:
        m = rx.search(query)
        if m:
            found.append((kind, CAPS[kind], m.group(0).strip()))
    if long_form and not any(k == "short_explanation" for k, _, _ in found):
        found.append(("short_explanation", CAPS["short_explanation"], long_form))
    n_parts = len(parts.split_parts(query))
    if n_parts >= 2:
        cap = min(CAPS["multi_part"], max(MULTI_PART_MIN, PER_PART_CAP * n_parts))
        found.append(("multi_part", cap, f"{n_parts} separate requests"))
    if level == "hard":
        found.append(("complex_reasoning", CAPS["complex_reasoning"], "hard route"))
    if not found:
        return AnswerScope(scope="simple_fact", cap=CAPS["simple_fact"], cues=[],
                           explanation=f"simple fact: no list, overview, comparison or explanation cue "
                                       f"({CAPS['simple_fact']} tokens)")
    kind, cap, _ = max(found, key=lambda f: f[1])  # max() keeps the first of equal caps (table order)
    cues = [f"{k.replace('_', ' ')}: {c}" for k, _, c in found]
    brief = RE_BRIEF.search(query)
    lowered = CAPS["simple_fact"] if cap <= BRIEF_REQUEST_CAP else BRIEF_REQUEST_CAP
    if brief and lowered < cap:
        cap = lowered
        cues.append(f"brevity requested: {brief.group(0).strip()} (cap lowered to {cap})")
    return AnswerScope(scope=kind, cap=cap, cues=cues,
                       explanation=f"{kind.replace('_', ' ')} ({'; '.join(cues)}): {cap:,} tokens")
