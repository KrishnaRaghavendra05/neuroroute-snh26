"""Deterministic clarification: questions that cannot be answered as written.

    from neuroroute.clarify import detect
    detect("How long is it?")            -> Clarification(question="Which thing do you mean? ...", ...)
    detect("How long is the Nile?")      -> None

Live Ask sends one message with no earlier conversation, so a pronoun such as "it", "these" or "that one"
has nothing to refer to unless the message itself names something. Two cases are recognised, both without
any model call:

  unresolved_reference  the message is made only of a referring word ("it", "this", "these", "one"...),
                        function words and a small vocabulary of generic predicates ("how long", "cost",
                        "convert", "compare", "better", "book"...). Any other word (a noun, a name, a number)
                        means the message names something, and it is answered as usual. This is deliberately
                        conservative: a complete standalone question is never held back, and an
                        underspecified one that mentions any concrete word is left to the normal route.
  missing_attachment    the message refers to "this image" / "the attached recording" but nothing is attached.

The clarification question is built from the predicate the user used ("How long" -> length or duration,
"cost" -> what to price, "convert" -> the value and unit), so it asks for exactly what is missing.
"""
from __future__ import annotations

import re

from neuroroute.schemas import Clarification

# Words that point at something the message would have to name.
REFERRING = {"it", "its", "this", "that", "these", "those", "they", "them", "their", "theirs", "he", "him",
             "his", "she", "her", "hers", "one", "ones", "same", "former", "latter"}

PERSONAL = {"he", "him", "his", "she", "her", "hers"}

# Function words: never name anything.
FUNCTION = set("""
a an the is are was were be been being am do does did done can could will would should shall may might must
have has had having i me my mine myself we us our ours you your yours please pls to of for in on at with by
from about into onto than then and or nor but so if how what which who whom whose when where why there here
now just really actually very quite more most much many some any all both either neither each every again
also too tell give show let know think get got go make still ok okay hey hi hello thanks thank up out over
not no yes right exactly
""".split())

# Generic predicates, grouped by what the clarification has to ask for. A message made only of these,
# function words and a referring word names nothing.
PREDICATES: dict[str, set[str]] = {
    "measure": set("long length tall height high big large small size wide width deep depth far distance "
                   "heavy weight old age fast speed hot cold temperature short longer shorter taller higher "
                   "bigger larger smaller wider deeper farther further heavier older faster hotter colder".split()),
    "cost": set("cost costs costing price priced prices worth expensive cheap pay paying charge charged value "
                "spend fee fees cheaper pricier costlier".split()),
    "convert": set("convert converted conversion metric imperial units unit".split()),
    "translate": set("translate translated translation".split()),
    "compare": set("compare compared comparison difference differences differ different versus vs similar "
                   "alike".split()),
    "choose": set("better best worse worst good bad recommend recommended prefer preferable choose pick "
                  "".split()),
    "action": set("book booking reserve schedule cancel send buy order fix install delete "
                  "rent".split()),
    "explain": set("explain mean means meaning describe summarize summarise define definition true false "
                   "correct wrong safe work works happen happened".split()),
}
TIME_WORDS = set("tomorrow today tonight yesterday later soon next week weekend morning evening".split())
_ALL_PREDICATES = set().union(*PREDICATES.values())

_MEASURE_NOUN = {"long": "length or duration", "length": "length", "short": "length or duration",
                 "tall": "height", "height": "height", "high": "height", "big": "size", "large": "size",
                 "small": "size", "size": "size", "wide": "width", "width": "width", "deep": "depth",
                 "depth": "depth", "far": "distance", "distance": "distance", "heavy": "weight",
                 "weight": "weight", "old": "age", "age": "age", "fast": "speed", "speed": "speed",
                 "hot": "temperature", "cold": "temperature", "temperature": "temperature",
                 "longer": "length or duration", "shorter": "length or duration", "taller": "height",
                 "higher": "height", "bigger": "size", "larger": "size", "smaller": "size", "wider": "width",
                 "deeper": "depth", "farther": "distance", "further": "distance", "heavier": "weight",
                 "older": "age", "faster": "speed", "hotter": "temperature", "colder": "temperature"}

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d", re.I)

RE_IMAGE_MENTION = re.compile(r"\b(?:this|the|my|that|attached)\s+(?:image|picture|photo|png|screenshot)\b"
                              r"|\b(?:image|picture|photo)\s+(?:attached|above|below)\b|\battached\s+(?:image|file)\b",
                              re.I)
RE_AUDIO_MENTION = re.compile(r"\b(?:this|the|my|that|attached)\s+(?:recording|audio|clip|wav|sound file|track)\b"
                              r"|\b(?:recording|audio|clip)\s+(?:attached|above|below)\b", re.I)


def _category(words: list[str]) -> tuple[str, str | None]:
    """The first predicate group present (in the order of PREDICATES) and the word that triggered it."""
    for cat, vocab in PREDICATES.items():
        hit = next((w for w in words if w in vocab), None)
        if hit:
            return cat, hit
    return "generic", None


def _question(cat: str, hit: str | None, referent: str | None) -> str:
    ref = f"'{referent}'" if referent else "the question"
    if cat == "measure":
        return (f"Which thing do you mean? Please name it (for example a film, a river or a journey) so its "
                f"{_MEASURE_NOUN.get(hit or '', 'size')} can be given.")
    if cat == "cost":
        return "What would you like the cost of? Please name the item or service, and the quantity or plan if it matters."
    if cat == "convert":
        return "What should be converted? Please give the value with its unit, for example '5 miles' or '70°F'."
    if cat == "translate":
        return "What text should be translated, and into which language?"
    if cat == "compare":
        return "Which things would you like compared? Please name them, and say what matters most (for example price, speed or quality)."
    if cat == "choose":
        return "Which options are you choosing between, and better for what purpose?"
    if cat == "action":
        return (f"What do you want to {hit}? Please name it. Note that Live Ask answers questions; it cannot "
                f"{hit} anything for you.")
    if referent in PERSONAL:
        return f"Who does {ref} refer to? Live Ask sees only this message, so please name the person you mean."
    if cat == "explain":
        return f"What does {ref} refer to? Please name the thing you mean."
    return f"What does {ref} refer to? Live Ask sees only this message, so please name the thing you mean."


def detect(query: str, *, has_image: bool = False, has_audio: bool = False) -> Clarification | None:
    """A Clarification if the message cannot be answered as written, else None. Pure and deterministic."""
    q = " ".join(query.split())
    if not has_image and (m := RE_IMAGE_MENTION.search(q)):
        return Clarification(code="missing_attachment",
                             question="Please attach the image you mean; no image was included with this question.",
                             reason=f"the question refers to '{m.group(0)}', but no image was attached")
    if not has_audio and (m := RE_AUDIO_MENTION.search(q)):
        return Clarification(code="missing_attachment",
                             question="Please attach the recording you mean; no audio was included with this question.",
                             reason=f"the question refers to '{m.group(0)}', but no audio was attached")
    words = [w.lower() for w in _WORD.findall(q)]
    if not words or any(w.isdigit() for w in words):
        return None  # a number is concrete content
    content = [w for w in words if w not in FUNCTION and w not in REFERRING and w not in _ALL_PREDICATES
               and w not in TIME_WORDS]
    if content:
        return None  # the message names something: answer it as usual
    referents = [w for w in words if w in REFERRING]
    predicates = [w for w in words if w in _ALL_PREDICATES]
    if not referents and not predicates:
        return None  # e.g. "How are you?": nothing is missing, it is just conversational
    if not referents and len(words) > 3:
        return None  # a longer message with no referring word is answered as usual
    cat, hit = _category(words)
    referent = referents[0] if referents else None
    shown = f"'{referent}'" if referent else "the question"
    reason = (f"{shown} has nothing to refer to: the message names no item, place, person or quantity, and Live Ask "
              f"has no earlier conversation to take it from")
    if cat != "generic":
        reason += f" (asked about: {hit})"
    return Clarification(code="unresolved_reference", question=_question(cat, hit, referent), reason=reason)
