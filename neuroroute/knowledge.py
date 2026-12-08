"""Knowledge-dependency assessment (deterministic, local, no model call).

    from neuroroute.knowledge import assess
    k = assess(query, est)        # est: the estimator's partial result (signals, tools, retrieval, ...)
    k.kind                        # e.g. "scientific_technical"
    k.evidence_route              # e.g. "trusted_reference"

Kept separate from the estimator's other axes:
  reasoning difficulty  estimate.level / difficulty   how much work the answer takes
  knowledge dependency  estimate.knowledge.kind       what the answer depends on knowing
  uncertainty           estimate.knowledge.uncertainty  how unsettled the answer may be before any draft
  safety risk           estimate.risk                 how much harm a wrong answer could do
"Which element has the symbol Fe?" is easy (level easy), factual (scientific_technical), low uncertainty, and
low risk: under the reliable profile it still needs evidence (a trusted reference here).

Every rule is a general linguistic or structural pattern; no question text is listed. The first rule that
applies sets the primary kind, in this order:
  1. clarification already needed (pronoun with no referent, missing attachment)  -> ambiguous_factual
  2. an attachment or a cited local document                                      -> supplied_context
  3. a question a trusted local collection answers (elements, unit conversions)   -> scientific_technical / computable
  4. a calculation (calculator tool, range count, explicit expression)            -> computable
  5. live or private data (weather, a stock price, a URL, "my account")           -> external_evidence
  6. a self-contained puzzle or a code snippet to evaluate                        -> supplied_context
  7. time-sensitive wording ("current", "latest", "who is the president of")       -> time_sensitive
  8. explanations, opinions, advice, creative work                                -> open_ended
  9. a factual request with an unqualified role ("Who is the president?")          -> ambiguous_factual
 10. factual recall: historical / named_entity / scientific_technical / stable_fact
 11. anything else                                                                -> open_ended
"""
from __future__ import annotations

import re

from neuroroute import reliability
from neuroroute.schemas import (EvidenceRoute, KnowledgeAssessment, KnowledgeKind, KnowledgePart, QuerySignals,
                                Uncertainty)

RE_EXTERNAL = re.compile(
    r"https?://|www\.|\b(?:weather|forecast|temperature (?:outside|today|tomorrow)|stock price|share price|"
    r"exchange rate|traffic|flight status|score of (?:last night|today|yesterday)|(?:last night|yesterday)'?s? "
    r"(?:game|match|score)|news today|today'?s news|look (?:it )?up online|search the web|google it|"
    r"my (?:account|order|inbox|email|calendar|bank|balance|package|delivery|bill)|in my (?:files|drive|inbox))\b",
    re.I)
RE_OPEN = re.compile(
    r"^\s*(?:please\s+)?(?:write|compose|draft|create|generate|make up|invent|imagine|brainstorm|suggest|recommend|"
    r"give me (?:some )?(?:ideas|tips|advice|suggestions)|tell me (?:a|an) (?:story|joke|poem)|summari[sz]e|"
    r"rewrite|rephrase|translate|describe|explain|discuss|compare|help me)\b"
    r"|\b(?:what do you think|in your opinion|do you think|should i|would you|how (?:do|can|should) i|how to|"
    r"best way to|pros and cons|is it (?:worth|better)|which is better)\b"
    r"|^\s*(?:why\b|how (?!many|much|tall|high|long|far|old|deep|big|large|heavy|fast|often)\w+)",
    re.I)
RE_FACT_Q = re.compile(
    r"^\s*(?:(?:and|so|ok(?:ay)?|hey|hi),?\s+)?(?:who|whom|whose|what|which|when|where|in (?:what|which)|"
    r"how (?:many|much|tall|high|long|far|old|deep|big|large|heavy|fast|often)|name (?:the|a)|list (?:the)?|"
    r"is|are|was|were|did|does|do)\b",
    re.I)
RE_HISTORY = re.compile(
    r"\b(?:in (?:what|which) year|what year|when did|when was|what century|which century|in \d{3,4}|\d{3,4} (?:bc|ad|bce|ce)|"
    r"war|battle|empire|dynasty|treaty|revolution|independence|ancient|medieval|colonial|reign(?:ed)?|"
    r"assassinat\w*|sank|sunk|fell|founded|signed|invaded|abolished|crowned|first (?:person|man|woman) to)\b",
    re.I)
RE_ENTITY = re.compile(
    r"\bwho (?:wrote|painted|composed|invented|discovered|founded|directed|sang|created|designed|built|"
    r"developed|played|starred|won|is|was|were|are)\b|\b(?:author|director|founder|inventor|composer|painter|"
    r"singer|ceo|creator) of\b|\bwhere (?:is|was|are) [A-Z]",
    re.I)
RE_SCIENCE = re.compile(
    r"\b(?:element|atom\w*|molecul\w*|chemical|compound|formula|gas|acid|protons?|electrons?|neutrons?|isotope|"
    r"planet|star|galaxy|orbit|moon|sun|gravity|physics|chemistry|biology|cell|dna|rna|gene|protein|enzyme|organ|"
    r"bone|blood|photosynthesis|species|mammal|reptile|speed of (?:light|sound)|boiling point|melting point|"
    r"freezing point|wavelength|frequency|scatter\w*|light|energy|voltage|theorem|prime number|algorithm|programming|python|java"
    r"(?:script)?|sql|html|http|cpu|protocol|operating system|compiler|byte|bit)\b",
    re.I)
RE_CODE = re.compile(r"\b[a-z_][a-z0-9_.]*\([^()]*\)|`[^`]+`|\[[^\]]*,[^\]]*\]")
RE_UNQUALIFIED_ROLE = re.compile(
    r"^\s*(?:who|what) (?:is|was|are) (?:the )?(?:current |present )?(?P<role>president|prime minister|king|queen|"
    r"capital|population|currency|ceo|leader|mayor|governor|chancellor|champion|winner|national anthem|"
    r"official language)\s*\??\s*$",
    re.I)
# Signal recorded when the whole question is one spoken arithmetic expression the calculator reads
# (tools.calculator.word_expression); deterministic completion plans a calculator step for it.
SPOKEN_EXPRESSION = "the whole question is one spoken arithmetic expression"
# Spoken arithmetic the model would otherwise "recall" ("2 to the power of 10", "18% of 250"): computable.
RE_SPOKEN_ARITH = re.compile(r"\b\d[\d,.]*\s*(?:%\s*of|percent of|times|multiplied by|divided by|plus|minus|"
                             r"to the (?:power|\d+(?:st|nd|rd|th) power)(?: of)?|squared|cubed|raised to)\b", re.I)
RE_CODE_ASK = re.compile(r"\b(?:function|method|returns?|output|print(?:s|ed)?|evaluates? to|code|snippet|"
                         r"expression|variable)\b", re.I)
RE_RELATIONAL = re.compile(r"\b(?:before|after|older|younger|taller|shorter|left of|right of|next to|behind|"
                           r"ahead of|faster|slower|heavier|lighter)\b", re.I)


def _route(kind: KnowledgeKind, domain: str | None) -> tuple[bool, EvidenceRoute, Uncertainty]:
    """(evidence required under the reliable profile, how it would be obtained, prior uncertainty)."""
    if kind == "computable":
        return True, ("trusted_reference" if domain else "tool"), "low"
    if kind == "supplied_context":
        return False, "supplied_context", "low"
    if kind in ("stable_fact", "scientific_technical", "historical", "named_entity"):
        unc: Uncertainty = "moderate" if kind == "named_entity" else "low"
        return True, ("trusted_reference" if domain else "cross_check"), unc
    if kind == "time_sensitive":
        return True, "unavailable", "high"
    if kind == "external_evidence":
        return True, "unavailable", "high"
    if kind == "ambiguous_factual":
        return True, "clarification", "high"
    return False, "none", "moderate"


def assess(query: str, *, signals: QuerySignals | None = None, needs_tools: list[str] | None = None,
           needs_retrieval: bool = False, has_attachment: bool = False, biography_subject: str | None = None,
           clarification: bool = False, explain: bool = False) -> KnowledgeAssessment:
    from neuroroute.tools import facts  # local import: the collections load lazily, once

    q = " ".join(query.split())
    tools = needs_tools or []
    s = signals or QuerySignals()
    hits: list[str] = []
    secondary: list[KnowledgeKind] = []
    clarify_q: str | None = None
    domain = facts.recognise(q)
    factual = bool(RE_FACT_Q.search(q))
    is_open = bool(RE_OPEN.search(q)) or explain

    def factual_kind() -> KnowledgeKind:
        if biography_subject or RE_ENTITY.search(q):
            hits.append("names a specific person, work or organisation")
            return "named_entity"
        if RE_HISTORY.search(q):
            hits.append(f"historical wording ('{RE_HISTORY.search(q).group(0)}')")
            return "historical"
        if RE_SCIENCE.search(q):
            hits.append(f"scientific or technical term ('{RE_SCIENCE.search(q).group(0)}')")
            return "scientific_technical"
        hits.append("factual question with no tool, document or context to answer it")
        return "stable_fact"

    if clarification:
        kind: KnowledgeKind = "ambiguous_factual"
        hits.append("the request cannot be answered as written (clarification already needed)")
    elif has_attachment or needs_retrieval or any(t in tools for t in ("vision_red_blue", "audio_half_levels")):
        kind = "supplied_context"
        hits.append("answer comes from an attachment or a cited local document")
    elif domain == "elements":
        kind = "scientific_technical"
        hits.append("chemical-element lookup covered by the trusted element collection")
    elif domain == "units":
        kind = "computable"
        hits.append("unit conversion covered by the trusted unit collection")
    elif ("calculator" in tools or s.range_count or s.arithmetic_expression or s.bare_arithmetic
          or RE_SPOKEN_ARITH.search(q)):
        kind = "computable"
        hits.append("calculation the calculator handles" if "calculator" in tools else "explicit arithmetic")
        from neuroroute.tools.calculator import word_expression
        if word_expression(q) is not None:
            hits.append(SPOKEN_EXPRESSION)
    elif (m := RE_EXTERNAL.search(q)):
        kind = "external_evidence"
        hits.append(f"needs live or private data ('{m.group(0)}')")
    elif RE_CODE.search(q) and (RE_SCIENCE.search(q) or RE_CODE_ASK.search(q)):
        kind = "supplied_context"
        hits.append("evaluates a code snippet given in the question")
    elif (s.comparisons + s.constraints + s.dependent_steps >= 2 or len(RE_RELATIONAL.findall(q)) >= 2) \
            and q.count(".") + q.count(",") >= 1 and not RE_HISTORY.search(q):
        kind = "supplied_context"
        hits.append("self-contained puzzle: the facts needed are stated in the question")
    elif (m := RE_UNQUALIFIED_ROLE.search(q)):
        kind = "ambiguous_factual"
        role = m.group("role").lower()
        hits.append(f"asks for '{role}' without saying of what")
        clarify_q = (f"Which country, organisation or place do you mean by 'the {role}'?" if role not in
                     ("capital", "population", "currency", "national anthem", "official language")
                     else f"The {role} of which country or place?")
    elif (hit := reliability.time_sensitive(q)):
        kind = "time_sensitive"
        hits.append(f"time-sensitive wording ('{hit}')")
    elif is_open and not (factual and not RE_OPEN.search(q) and not explain):
        kind = "open_ended"
        hits.append("asks for an explanation, opinion, advice or creative text")
        if factual or re.search(r"\bname the\b|\bwhich\b|\bwhat (?:type|kind)\b", q, re.I):
            secondary.append(factual_kind())
            hits.append("also names a factual target; an ordinary explanation adds no extra check")
    elif factual:
        kind = factual_kind()
    else:
        kind = "open_ended"
        hits.append("no factual target recognised")
    if kind != "time_sensitive" and (hit := reliability.time_sensitive(q)) and "time_sensitive" not in secondary:
        secondary.append("time_sensitive")
    if biography_subject and len(biography_subject.split()) == 1 and kind == "named_entity":
        secondary.append("ambiguous_factual")
        hits.append(f"single-word name ('{biography_subject}') may match several people")

    required, route, uncertainty = _route(kind, domain)
    biography = bool(biography_subject) and kind == "named_entity"
    if biography:
        route = "trusted_reference"  # the people reference collection and its source-backed check
        hits.append("biography: looked up in the local people reference collection")
    if kind == "ambiguous_factual" and "time_sensitive" not in secondary and reliability.time_sensitive(q):
        secondary.append("time_sensitive")
    if "ambiguous_factual" in secondary and uncertainty == "low":
        uncertainty = "moderate"
    reason = {
        "computable": "computed deterministically" + (" from a trusted unit table" if domain else " by the calculator"),
        "supplied_context": "answered from material supplied with the request",
        "trusted_reference": "",
    }.get(kind, "")
    if biography:
        reason = ("biography: checked against the local people reference when it lists the person; otherwise "
                  "the model's own knowledge")
    if not reason:
        reason = {"trusted_reference": "factual: a trusted local reference can settle it",
                  "cross_check": "factual recall with no local source: an independent answer from another model "
                                 "is the only check available (agreement is not proof)",
                  "unavailable": "needs current or external information the system cannot verify",
                  "clarification": "factual request that does not say which entity is meant: ask first",
                  "none": "no factual claim needs evidence beyond the answer itself"}.get(route, "")
    kparts = None
    from neuroroute.coverage import question_parts
    if len(qparts := question_parts(q)) > 1:  # a compound question: each requested part and its local answer
        kparts = [KnowledgePart(text=p.text, evidence=p.source, needs_evidence=p.needs_evidence,
                                clarification=p.clarify or None) for p in qparts]
        hits.append(f"{len(kparts)} requested parts; each needs its own answer and evidence")
    return KnowledgeAssessment(kind=kind, secondary=list(dict.fromkeys(secondary)), evidence_required=required,
                               evidence_route=route, reference_domain=domain, uncertainty=uncertainty,
                               signals=hits, reason=reason, clarification_question=clarify_q, parts=kparts)
