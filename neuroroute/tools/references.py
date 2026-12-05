"""Local reference collection for biography lookups (data/references/people.json).

    from neuroroute.tools.references import ReferenceIndex
    match = ReferenceIndex().lookup("Ali Hazelwood")   # -> SubjectMatch
    match.status       # matched | ambiguous | none
    match.passage      # Passage(source="people.json#ali-hazelwood", text=..., urls=[...]) when matched

Separate from the campus-handbook corpus (data/corpus, lexical ranking) and from the
evaluation set (data/eval). Each subject has an id, a name, optional aliases, the
authoritative pages its facts come from, and short paraphrased facts.

Matching is by name, never by topic, so another person's passage is never attached:
  matched    exactly one subject's full name or alias appears in the asked-about subject
  ambiguous  several subjects' names appear, or the subject is only part of a name
             (e.g. a surname alone); candidates are listed, no passage is attached
  none       no subject's name appears
Comparison ignores case, accents, punctuation and a possessive "'s".
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from neuroroute.config import DATA_DIR
from neuroroute.schemas import Passage

DEFAULT_REFERENCES = DATA_DIR / "references" / "people.json"
COLLECTION = "people"  # PlanStep.args["collection"] for a reference lookup step

MatchStatus = Literal["matched", "ambiguous", "none"]


class ReferenceDataError(ValueError):
    """The reference file is missing or malformed."""


@dataclass(frozen=True)
class Subject:
    id: str
    name: str
    aliases: tuple[str, ...]
    sources: tuple[str, ...]
    facts: tuple[str, ...]


@dataclass(frozen=True)
class SubjectMatch:
    status: MatchStatus
    asked: str                        # the subject as the question names it
    detail: str                       # human-readable outcome, recorded on the trace step
    subject_id: str | None = None
    passage: Passage | None = None
    candidates: tuple[str, ...] = field(default_factory=tuple)


def _tokens(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"['â€™]s\b", "", text)
    return tuple(re.findall(r"[a-z0-9]+", text))


def _contains(seq: tuple[str, ...], sub: tuple[str, ...]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def passage_for(s: Subject, file_name: str) -> Passage:
    lines = [f"Reference: {s.name} (subject id {s.id})",
             "Facts (paraphrased from the sources below; anything not listed is not settled by this reference):"]
    lines += [f"- {f}" for f in s.facts]
    lines.append("Sources: " + "; ".join(s.sources))
    return Passage(source=f"{file_name}#{s.id}", text="\n".join(lines), urls=list(s.sources))


class ReferenceIndex:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_REFERENCES
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.subjects = tuple(
                Subject(id=d["id"], name=d["name"], aliases=tuple(d.get("aliases", ())),
                        sources=tuple(d["sources"]), facts=tuple(d["facts"]))
                for d in data["subjects"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ReferenceDataError(f"reference collection unusable ({self.path.name}): {e}") from None
        for s in self.subjects:
            if not (s.id and s.name and s.sources and s.facts):
                raise ReferenceDataError(f"reference subject {s.id or '?'} needs an id, a name, sources and facts")

    def lookup(self, asked: str) -> SubjectMatch:
        q = _tokens(asked)
        full = [s for s in self.subjects if any(_contains(q, _tokens(n)) for n in (s.name, *s.aliases))]
        if len(full) == 1:
            s = full[0]
            return SubjectMatch("matched", asked, f"matched '{asked}' to {s.name} ({s.id})",
                                subject_id=s.id, passage=passage_for(s, self.path.name))
        if len(full) > 1:
            names = tuple(s.name for s in full)
            return SubjectMatch("ambiguous", asked, f"ambiguous: '{asked}' names several people in the reference "
                                f"collection ({', '.join(names)}); no reference attached", candidates=names)
        partial = tuple(s.name for s in self.subjects
                        if q and any(set(q) <= set(_tokens(n)) for n in (s.name, *s.aliases)))
        if partial:
            return SubjectMatch("ambiguous", asked, f"ambiguous: '{asked}' is only part of a name in the reference "
                                f"collection (candidates: {', '.join(partial)}); give the full name. "
                                "No reference attached", candidates=partial)
        return SubjectMatch("none", asked, f"no reference in the {COLLECTION} collection matches '{asked}'")


@lru_cache(maxsize=1)
def default_index() -> ReferenceIndex:
    return ReferenceIndex()


def lookup(asked: str) -> SubjectMatch:
    """Default lookup used by POST /ask (the collection is loaded once, read-only)."""
    return default_index().lookup(asked)
