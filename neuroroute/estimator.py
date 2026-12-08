"""Day 2: complexity estimator.

    from neuroroute.estimator import estimate
    est = estimate("What is 18 × 7?")   # -> schemas.Estimate

Rule-based, deterministic, offline. Reads only the query text available at
request time. Describes the work the input appears to need; the Day 3 router
picks models/tools, Day 4 confidence judges the answer.

Three independent axes (see README decision table):
  level / difficulty  reasoning load: dependent steps, comparisons, constraints
  capabilities        needs_retrieval (names a local document),
                      needs_tools ["calculator"] (arithmetic over quantities),
                      ["vision_red_blue"] (red vs blue coverage of an attached
                      image; estimate(query, has_image=True)),
                      ["audio_half_levels"] (which half of an attached recording
                      is louder; estimate(query, has_audio=True))
  risk                high-stakes domain -> router may add verification

Capabilities and risk never raise difficulty, so "easy + retrieval" and
"easy + calculator" are different paths at equal reasoning cost.

Estimate.signals carries the typed measurements behind these axes (quantity count, explicit
or bare arithmetic, range count, dependent steps, comparisons, constraints, computed-amount
cue, question and word counts) so routing policies never parse the reason strings.
"""
from __future__ import annotations

import re

from neuroroute import answer_scope, clarify, knowledge
from neuroroute.schemas import Estimate, Level, QuerySignals

# ---- thresholds: all tuning lives here ---------------------------------------
MEDIUM_MIN_WORK = 2        # 0-1 work = easy, 2-3 = medium
HARD_MIN_WORK = 4          # 4+ work = hard
MAX_PER_SIGNAL = 3         # cap per signal so one repeated word can't dominate
MANY_QUANTITIES = 3        # this many real quantities = combining quantities
LONG_QUERY_WORDS = 60      # length only adds work if other work was already found
BASE_DIFFICULTY = 0.15     # difficulty = BASE + STEP * work, clamped to 1.0
DIFFICULTY_STEP = 0.15
HIGH_RISK = 0.8

# ---- capability triggers -----------------------------------------------------
# Local documents: a determiner + doc noun ("the campus handbook", "our docs").
_DOC_NOUNS = (
    r"handbook|manual|docs|documentation|syllabus|faq|wiki|knowledge base|"
    r"runbook|corpus|fee schedule|catalog(?:ue)?|guidebook|rulebook"
)
# Generic nouns ("policy") count only when clearly owned/internal.
_OWNED_NOUNS = r"policy|policies|guidelines|records|files|notes"
RE_LOCAL_DOC = re.compile(
    rf"\b(?:the|our|my|this|your)\s+(?:[\w'-]+\s+){{0,2}}?(?:{_DOC_NOUNS})\b"
    rf"|\b(?:our|my|company|internal|campus)\s+(?:[\w'-]+\s+){{0,2}}?(?:{_OWNED_NOUNS})\b",
    re.I,
)

# Dates, clock times and "24/7" look like arithmetic but are not. They are
# blanked out before any arithmetic or quantity matching.
RE_DATE_TIME = re.compile(
    r"\b\d{1,2}([/.-])\d{1,2}\1\d{2,4}\b"                  # 04/05/2024, 11-03-25
    r"|\b\d{4}([/.-])\d{1,2}\2\d{1,2}\b"                   # 2025-03-14
    r"|\b(?:on|by|before|after|until|till|due|since|from)\s+\d{1,2}/\d{1,2}\b"  # by 12/05
    r"|\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*[ap]\.?m\b\.?"        # 7:45, 10am
    r"|\b24\s*/\s*(?:7|365)\b",                            # 24/7
    re.I,
)
_NUM = r"\d+(?:[.,]\d+)*"
# Arithmetic expressions, each with an `expr` group for the reason text.
ARITH_PATTERNS = [
    # 18 × 7, 144/12, 3 x 4, 2^8 (compact or spaced)
    re.compile(rf"(?P<expr>{_NUM}\s*(?:[+*/×÷^]|\bx\b)\s*\(?{_NUM})", re.I),
    # 17 - 8 (spaced minus is always subtraction)
    re.compile(rf"(?P<expr>{_NUM}\s+-\s+\(?{_NUM})"),
    # 17-8: a compact hyphen is subtraction only after a math cue or before "="
    # (otherwise it is a range like "open 9-5" or "pages 10-20")
    re.compile(
        rf"\b(?:what is|what's|whats|calculate|compute|evaluate|solve|work out|"
        rf"simplify)\s+\(?(?P<expr>{_NUM}-{_NUM})(?![\w-])",
        re.I,
    ),
    re.compile(rf"(?P<expr>{_NUM}\s*-\s*{_NUM})\s*="),
    # 6 times 7 ("times" alone is a schedule word)
    re.compile(rf"(?P<expr>{_NUM}\s+times\s+{_NUM})", re.I),
    # 15% of 80, 25% off
    re.compile(r"(?P<expr>\d+(?:\.\d+)?\s*%\s*(?:of|off))\b", re.I),
]
# An explicit math request ("what is 24 / 7", "calculate 24/7") is checked on
# the unmasked text, so it beats the "24/7" opening-hours reading. The trailing
# lookahead keeps full dates ("what is 04/05/2024") out.
RE_CUED_ARITH = re.compile(
    rf"\b(?:what is|what's|whats|calculate|compute|evaluate|solve|work out|"
    rf"simplify)\s+\(?(?P<expr>{_NUM}\s*(?:[-+*/×÷^]|\bx\b)\s*\(?{_NUM})(?![/.-]?\d)",
    re.I,
)
# Words asking for a computed amount; fire only next to a real quantity.
RE_CALC_WORD = re.compile(
    r"\b(?:total|sum|average|mean|percent(?:age)?|multiply|multiplied|divided?|"
    r"ratio|remains?|remaining|left over|how much|how many|combined|altogether|"
    r"difference|costs?|price[ds]?|pay|spend|discount(?:ed)?|budget|afford|save)\b",
    re.I,
)
# Numbers that are labels, not quantities: years, room/page/bus numbers.
RE_NOT_QUANTITY = re.compile(
    r"(?:\b(?:room|page|floor|chapter|section|bus|route|gate|platform|version|no\.?)"
    r"\s*#?|#)\s*\d+\w*"
    r"|(?<![$\d.,])\b(?:1[5-9]|20)\d{2}\b(?!\s*%|[.,]\d)",
    re.I,
)
RE_QUANTITY = re.compile(
    r"\d+(?:[.,]\d+)*|\b(?:two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|twice|double|triple|half|dozen)\b",
    re.I,
)
# Counting integers in a numeric range by divisibility or by a digit ("How many integers from
# 1 to 60 inclusive are divisible by 4 or 6?"). All three parts must be present; the calculator
# then parses the whole request (tools.calculator.range_count) or reports why it cannot.
RE_RANGE_COUNT_ASK = re.compile(
    r"\b(?:how many|count(?:\s+(?:the|all))?|(?:the\s+)?number of)\s+"
    r"(?:(?P<qualifier>positive|non-?negative|whole)\s+)?(?:integers|whole numbers|numbers)\b", re.I)
RE_RANGE_COUNT_TERM = re.compile(r"\b(?:divisible|multiples?|digit)\b", re.I)
# "from 1 ...", "between 1 ...", or the bare "1 through 12"
RE_RANGE_COUNT_START = re.compile(r"\b(?:from|between)\s+[-+$]?\d|(?<![\w.,$-])\d[\d,]*\s+through\s+\d", re.I)


# A request that is ONLY an arithmetic expression, optionally after a math cue ("What is 9999 * 12?",
# "Compute (45 - 3 * 7) / 4 + 8 * 2.", "What is 15% of 80?"): the calculator result answers it whole.
RE_BARE_ARITHMETIC = re.compile(
    r"^\s*(?:(?:what is|what's|whats|calculate|compute|evaluate|work out|simplify)\b[\s:]*)?"
    r"(?=[^a-z]*\d)(?:[\d\s.,+\-*/×÷^()%=$]|\b(?:x|of|times|plus|minus|divided by|multiplied by)\b)+"
    r"[?.!]?\s*$",
    re.I,
)


def is_range_count(q: str) -> bool:
    """A request to count integers in a range by divisibility or a digit (supported or not)."""
    return bool(RE_RANGE_COUNT_ASK.search(q) and RE_RANGE_COUNT_TERM.search(q) and RE_RANGE_COUNT_START.search(q))

# ---- reasoning-load triggers -------------------------------------------------
RE_STEP = re.compile(
    r"\b(?:then|after (?:the|applying|that|you)|afterwards|finally|in turn|"
    r"which means|step by step|(?:based on|using|use) (?:that|this|the result|the answer))\b",
    re.I,
)
RE_COMPARE = re.compile(
    r"\b(?:compare[ds]?|comparison|versus|vs\.?|more than|less than|"
    r"(?!other\b|rather\b)\w+er than|cheaper|costlier|better|worse|faster|slower|"
    r"bigger|smaller|larger|longer|shorter|older|younger|higher|lower|"
    r"cheapest|fastest|largest|smallest|highest|lowest|oldest|youngest|"
    r"shortest|longest|closest|the (?:most|least|best|worst)|rank(?:ed|ing)?)\b",
    re.I,
)
RE_CONSTRAINT = re.compile(
    r"\b(?:must|only if|even if|unless|except|at least|at most|no more than|"
    r"no less than|exactly|within|but not|neither|nor|as long as|provided that|"
    r"assuming|given that|(?:under|below|over|above|up to)\s+\$?\d+(?:[.,]\d+)*)",
    re.I,
)
# ---- answer-length cue (never changes difficulty, tier or tools) ---------------
# Clearly asks for an explanation, a story or a walkthrough, so a one-line answer
# would not do. "how many/much/long/old/far" are lookups, so "how" only counts when
# it opens a process or cause question ("how does it work", "how did it happen").
RE_LONG_FORM = re.compile(
    r"\b(?:why|explain(?:s|ed|ing)?|explanation|describe|description|elaborate|in detail|"
    r"story|stories|tale|legend|myth|narrate|what happened|tell me (?:about|the story)|"
    r"walk (?:me|us) through|walk-?through|step[- ]by[- ]step|"
    r"how (?:does|do|did|was|were|is|are|can|could|would|should)\b)",
    re.I,
)
RE_EXPLAIN = re.compile(
    r"\b(?:explain|why|justify|prove|derive|analy[sz]e|evaluate|"
    r"trade-?offs?|pros and cons)\b",
    re.I,
)

# ---- risk triggers (independent of difficulty) -------------------------------
RE_RISK = re.compile(
    r"\b(?:dose|dosage|overdose|\d+\s*mg|medication|prescri\w*|side effects|"
    r"symptoms?|diagnos\w*|pregnan\w*|is it safe|lawsuit|legal|"
    r"illegal|liabilit\w*|taxes|invest\w*|mortgage|suicid\w*|self-harm)\b",
    re.I,
)
# "interact" is high-stakes only with a drug in the same request
# ("interaction design" and "interact with the forum" are not).
RE_INTERACT = re.compile(r"\binteract\w*", re.I)
RE_DRUG = re.compile(
    r"\b(?:drugs?|medications?|medicines?|meds|pills?|capsules?|supplements?|"
    r"prescriptions?|antibiotics?|alcohol|aspirin|paracetamol|acetaminophen|"
    # common generic-drug name stems (USAN): ibuprofen, warfarin, metoprolol, ...
    r"tylenol|advil|motrin|aleve|codeine|morphine|tramadol|insulin|melatonin|lithium|xanax|valium|viagra|"
    r"sertraline|opioids?|painkillers?|antidepressants?|antihistamines?|benzodiazepines?|blood thinners?|"
    r"birth control|sleeping pills?|st\.? john'?s wort|"
    r"\w+(?:profen|proxen|farin|olol|pril|sartan|statin|prazole|azole|cillin|"
    r"mycin|cycline|oxetine|formin|gliptin|dronate|azepam|zolam|triptan|codone))\b",
    re.I,
)
# Medication questions that are high-stakes without the words "safe", "dose" or "interact" (M5):
#   two different drugs (or a drug and alcohol) in one request with a combination or use cue
#   ("Can I take ibuprofen together with warfarin?", "Is Advil okay with my blood thinner?");
#   one drug with a personal-use question ("Can I give my son melatonin?", "Should I stop taking metformin?").
# A drug merely named ("Who discovered penicillin?", "What is ibuprofen made of?") stays low risk.
RE_DRUG_COMBINE = re.compile(
    r"\b(?:take|takes|taking|took|use|using|mix|mixes|mixing|mixed|combine|combines|combining|combined|give|"
    r"giving|drink|drinking|have|having|ok(?:ay)?|fine|alright|together|with|plus|alongside|while on|on top of)\b",
    re.I,
)
RE_PERSONAL_USE = re.compile(
    r"\b(?:can|should|may|could|must) (?:i|we|you|my \w+|he|she|they|a child|a baby|kids|children) "
    r"(?:still |safely )?(?:take|give|have|use|mix|drink|double|stop|skip|crush|split)\b"
    r"|\bhow (?:much|many)\b[^?.]{0,40}\b(?:can|should|may) (?:i|we|you|my \w+|he|she|they) (?:take|give|have)\b"
    r"|\bis it (?:ok(?:ay)?|fine|alright|bad|dangerous) to (?:take|give|mix|drink|stop|double|skip|combine)\b"
    r"|\b(?:stop|stopping|quit|quitting) (?:taking )?(?:my )?\w+\b",
    re.I,
)
# Household chemicals that are dangerous to combine ("Can I mix bleach and ammonia?").
RE_CHEMICAL = re.compile(r"\b(?:bleach|ammonia|vinegar|chlorine|drain cleaner|hydrogen peroxide|rubbing alcohol|"
                         r"muriatic acid|lye)\b", re.I)
RE_MIX = re.compile(r"\b(?:mix|mixes|mixing|mixed|combine|combines|combining|together|with)\b", re.I)


def medication_risk(q: str) -> str | None:
    """Why a medication or hazardous-mixture request is high-stakes, or None (M5; general patterns)."""
    drugs = list(dict.fromkeys(d.lower() for d in RE_DRUG.findall(q)))
    if len(drugs) >= 2 and RE_DRUG_COMBINE.search(q):
        return f"medication combination: {_list(drugs)}"
    if drugs and RE_PERSONAL_USE.search(q):
        return f"personal medication use: {_list(drugs)}"
    chems = list(dict.fromkeys(c.lower() for c in RE_CHEMICAL.findall(q)))
    if len(chems) >= 2 and RE_MIX.search(q):
        return f"hazardous chemical mixture: {_list(chems)}"
    return None


# ---- vision trigger ------------------------------------------------------------
# The one supported image question: which of red or blue covers more. Both
# colours must be named, with a coverage cue. It routes to the vision tool when
# an image is attached, or when the question explicitly refers to an image
# (then the missing attachment is reported instead of answering from text).
VISION_TOOL = "vision_red_blue"
RE_RED, RE_BLUE = re.compile(r"\bred\b", re.I), re.compile(r"\bblue\b", re.I)
# Wording that ties the colours to image coverage, area or pixel quantity. A bare
# "more" is not enough ("Is red wine more expensive than blue cheese?").
RE_COVERAGE = re.compile(
    r"\b(?:cover(?:s|ed|ing|age)?|area|pixels?)\b"
    r"|\b(?:share|portion|proportion|fraction|percentage|majority)\s+of\s+(?:the|this|my|that)\s+(?:image|picture|photo)\b"
    r"|\bdominat\w*\s+(?:the|this|my|that)\s+(?:image|picture|photo)\b",
    re.I,
)
RE_IMAGE_REF = re.compile(r"\b(?:image|picture|photo|png|attachment|attached)\b", re.I)


# ---- audio trigger -------------------------------------------------------------
# The one supported audio question: which half (first or second) of a recording
# is louder. It needs a loudness cue plus either "which half" ("Which half of
# this recording is louder?") or halves naming both "first" and "second". It
# routes to the audio tool when audio is attached, or when the question
# explicitly refers to a recording (then the missing attachment is reported).
# Without a loudness cue ("Which half of the recording features the interview?")
# it stays a text question even with audio attached.
AUDIO_TOOL = "audio_half_levels"
RE_HALVES = re.compile(r"\b(?:half|halves)\b", re.I)
RE_FIRST_SECOND = re.compile(r"\bfirst\b.*\bsecond\b|\bsecond\b.*\bfirst\b", re.I)
RE_WHICH_HALF = re.compile(r"\bwhich\s+(?:of\s+the\s+(?:two\s+)?halves|half)\b", re.I)
RE_LOUDNESS = re.compile(r"\b(?:louder|loudest|quieter|quietest|softer|loudness|volume|rms|amplitude|"
                         r"(?:sound|audio|signal) levels?)\b", re.I)
RE_AUDIO_REF = re.compile(r"\b(?:recording|audio|clip|sound|wav|track)\b", re.I)


# ---- biography lookup ------------------------------------------------------------
# A short question that asks who a named person is, or a basic biographical fact about
# them. The pattern must start the question, so a long puzzle that ends "Who is first?"
# is not a lookup. Only the subject is extracted here; whether a reference exists is
# decided at execution (a lookup with no match just records that, at no model cost).
_SUBJ = r"(?P<s>[^?!.,;:]+?)"
_END = r"\s*[?.!]*$"
_NOW = r"(?:\s+(?:now|currently|today|these days))?"
_FACT = r"(?:nationality|citizenship|job|profession|occupation|background|hometown|biography|career)"
BIOGRAPHY_PATTERNS = tuple(re.compile(p, re.I) for p in (
    rf"^who (?:is|was) {_SUBJ}{_END}",
    rf"^tell me about {_SUBJ}{_END}",
    rf"^where (?:does|did) {_SUBJ} (?:live|reside|work|come from|grow up){_NOW}{_END}",
    rf"^where (?:is|was) {_SUBJ} (?:from|born|based|living){_NOW}{_END}",
    rf"^when (?:is|was) {_SUBJ} born{_END}",
    rf"^what (?:nationality|job|profession|occupation) (?:is|was|does|did|has|had) {_SUBJ}(?: have| hold| do)?{_END}",
    rf"^what (?:does|did) {_SUBJ} do(?: for a living)?{_END}",
    rf"^what (?:is|was) {_SUBJ}['’]s {_FACT}{_END}",
))
# "Tell me about X" and "What does X do?" fit any topic ("photosynthesis", "warfarin"), so for these two the
# subject must be written like a name: at least one word starting with a capital letter. The other patterns
# (who is, where does ... live, when was ... born) already imply a person and accept any case.
NAME_REQUIRED = frozenset({BIOGRAPHY_PATTERNS[1], BIOGRAPHY_PATTERNS[6]})
# Subjects that are not a named person: pronouns, determiners and puzzle wording.
_NOT_A_NAME = frozenset("""the a an this that these those it he she they him her them you i we me us
    my your our their his its first last next responsible there here going right wrong best better
    older younger taller shorter faster slower""".split())
MAX_BIOGRAPHY_WORDS = 15  # whole question
MAX_SUBJECT_WORDS = 6


def biography_subject(q: str) -> str | None:
    """The person a short biography lookup asks about, as written; None otherwise."""
    if len(q.split()) > MAX_BIOGRAPHY_WORDS:
        return None
    for rx in BIOGRAPHY_PATTERNS:
        m = rx.match(q.strip())
        if not m:
            continue
        s = m.group("s").strip()
        words = s.split()
        if (not words or len(words) > MAX_SUBJECT_WORDS or words[0].lower() in _NOT_A_NAME
                or re.search(r"\d", s)):
            return None
        if rx in NAME_REQUIRED and not any(w[:1].isupper() for w in words):
            return None
        return s
    return None


def _hits(rx: re.Pattern[str], text: str) -> list[str]:
    return [m.group(0).strip() for m in rx.finditer(text)][:MAX_PER_SIGNAL]


def _list(hits: list[str], *, counted: bool = False) -> str:
    """Display list for a reason. A repeated word is shown once ("cost, How much", not "cost, cost, How
    much"), or with its count when counted=True ("then ×2") so the list agrees with a stated total.
    Repeated numbers stay, since each is a separate quantity. Display only: counts that drive routing
    are taken from the hits themselves, never from this string."""
    order, n = [], {}
    for h in hits:
        key = h.lower() if re.search(r"[a-z]", h.lower()) else f"{h}#{len(order)}"
        if key not in n:
            order.append((key, h))
        n[key] = n.get(key, 0) + 1
    return ", ".join(f"{h} ×{n[k]}" if counted and n[k] > 1 else h for k, h in order)


def _level(work: int) -> Level:
    if work >= HARD_MIN_WORK:
        return "hard"
    if work >= MEDIUM_MIN_WORK:
        return "medium"
    return "easy"


def estimate(query: str, *, has_image: bool = False, has_audio: bool = False) -> Estimate:
    """Estimate the work a query needs. Raises ValueError on blank input.
    has_image / has_audio: whether the request carries a validated image or
    audio attachment (only the flags are seen here, never the data)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    q = " ".join(query.split())
    numeric = RE_DATE_TIME.sub(" ", q)           # dates/times are not arithmetic
    quantities = RE_QUANTITY.findall(RE_NOT_QUANTITY.sub(" ", numeric))
    reasons: list[str] = []

    # -- capabilities --
    doc = RE_LOCAL_DOC.search(q)
    if doc:
        reasons.append(f"retrieval: cites a local document ({doc.group(0)})")

    tools: list[str] = []
    arith = RE_CUED_ARITH.search(q) or next(
        (m for rx in ARITH_PATTERNS if (m := rx.search(numeric))), None
    )
    calc_words = _hits(RE_CALC_WORD, q)
    if arith:
        tools.append("calculator")
        reasons.append(f"calculator: contains the expression {arith.group('expr')}")
    elif is_range_count(q):
        tools.append("calculator")
        reasons.append("calculator: asks to count integers in a numeric range")
    elif calc_words and quantities:
        tools.append("calculator")
        reasons.append(
            f"calculator: asks for a computed amount ({_list(calc_words)}) "
            f"from quantities ({_list(quantities[:3])})"
        )
    red_blue = RE_RED.search(q) and RE_BLUE.search(q) and RE_COVERAGE.search(q)
    if red_blue and has_image:
        tools.append(VISION_TOOL)
        reasons.append("vision: asks whether red or blue covers more of the attached image")
    elif red_blue and RE_IMAGE_REF.search(q):
        tools.append(VISION_TOOL)
        reasons.append("vision: asks whether red or blue covers more of an image, but no image is attached")
    halves = (RE_HALVES.search(q) and RE_LOUDNESS.search(q)
              and (RE_WHICH_HALF.search(q) or RE_FIRST_SECOND.search(q)))
    if halves and has_audio:
        tools.append(AUDIO_TOOL)
        reasons.append("audio: asks whether the first or second half of the attached recording is louder")
    elif halves and RE_AUDIO_REF.search(q):
        tools.append(AUDIO_TOOL)
        reasons.append("audio: asks which half of a recording is louder, but no audio is attached")

    # -- reasoning load --
    work = 0
    counts: dict[str, int] = {}
    for rx, label in (
        (RE_STEP, "dependent step"),
        (RE_COMPARE, "comparison"),
        (RE_CONSTRAINT, "constraint"),
    ):
        hits = _hits(rx, q)
        counts[label] = len(hits)
        if hits:
            work += len(hits)
            reasons.append(f"difficulty: {len(hits)} {label}(s): {_list(hits, counted=True)}")
    explain = _hits(RE_EXPLAIN, q)
    if explain:
        work += 1
        reasons.append(f"difficulty: asks for reasoning ({explain[0]})")
    n_questions = q.count("?")
    if n_questions > 1:
        work += min(n_questions - 1, MAX_PER_SIGNAL)
        reasons.append(f"difficulty: {n_questions} separate questions")
    if len(quantities) >= MANY_QUANTITIES:
        work += 1
        reasons.append(f"difficulty: combines {len(quantities)} quantities")
    n_words = len(q.split())
    if work and n_words > LONG_QUERY_WORDS:
        work += 1
        reasons.append(f"difficulty: long multi-part request ({n_words} words)")
    if not work:
        reasons.append("difficulty: direct question, no steps, comparisons or constraints")

    # -- risk --
    risk_hits = _hits(RE_RISK, q)
    drugs = _hits(RE_DRUG, q)
    if drugs and RE_INTERACT.search(q):
        risk_hits = (risk_hits + [f"drug interaction: {_list(drugs)}"])[:MAX_PER_SIGNAL]
    elif (med := medication_risk(q)) is not None:
        risk_hits = (risk_hits + [med])[:MAX_PER_SIGNAL]
    if risk_hits:
        reasons.append(f"risk: high-stakes terms ({_list(risk_hits)}), verify the answer")

    # -- biography lookup (a reference check, not extra difficulty) --
    person = None if doc or tools else biography_subject(q)
    if person:
        reasons.append(f"biography: asks about a person ({person}); look up a reference and verify the answer "
                       "against it")

    long_form = RE_LONG_FORM.search(q)
    signals = QuerySignals(
        quantities=len(quantities),
        arithmetic_expression=arith.group("expr") if arith else None,
        bare_arithmetic=bool(arith and RE_BARE_ARITHMETIC.match(q)),
        range_count=is_range_count(q),
        dependent_steps=counts["dependent step"],
        comparisons=counts["comparison"],
        constraints=counts["constraint"],
        computed_amount_cue=bool(calc_words),
        questions=n_questions,
        words=n_words,
    )
    # Deterministic clarification (no model call): a pronoun with nothing to refer to, or an attachment
    # that is mentioned but missing. Recorded with its reason; the executor asks instead of answering.
    clarification = clarify.detect(q, has_image=has_image, has_audio=has_audio)
    if clarification is not None:
        reasons.append(f"clarification: {clarification.reason}")
    # Knowledge dependency: its own typed axis (neuroroute.knowledge). It is recorded on every estimate but
    # never changes difficulty, risk, tools or the reasons above; only the reliable profile acts on it.
    knowledge_dep = knowledge.assess(q, signals=signals, needs_tools=tools, needs_retrieval=doc is not None,
                                     has_attachment=has_image or has_audio, biography_subject=person,
                                     clarification=clarification is not None, explain=bool(explain))
    # Answer scope: its own typed axis (neuroroute.answer_scope). Recorded on every estimate; only the experimental
    # token policy "answer_scope" reads it, to size Auto answer calls. Never changes difficulty, tier or tools.
    level = _level(work)
    scope = answer_scope.classify(q, level=level, long_form=long_form.group(0) if long_form else None)
    return Estimate(
        answer_scope=scope,
        signals=signals,
        biography_subject=person,
        long_form=long_form.group(0) if long_form else None,
        difficulty=round(min(1.0, BASE_DIFFICULTY + DIFFICULTY_STEP * work), 2),
        risk=HIGH_RISK if risk_hits else 0.0,
        needs_retrieval=doc is not None,
        needs_tools=tools,
        level=level,
        reasons=reasons,
        rationale="; ".join(reasons),
        clarification=clarification,
        knowledge=knowledge_dep,
    )
