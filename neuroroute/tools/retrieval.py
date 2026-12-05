"""Offline lexical retrieval over local Markdown sections.

    from neuroroute.tools.retrieval import LocalRetriever
    retriever = LocalRetriever()                 # loads data/corpus once
    passage = retriever.retrieve(query)          # -> Passage(source, text)
    trace = execute(gw, query, plan, retriever=retriever.retrieve)

Each "##" (or deeper) heading starts a section; the "# Title" line and its
intro are file metadata, not passages. Source id = "<file>#<heading-slug>".

Ranking (small enough to explain in a pitch):
  1. Lowercase, split into words, drop stopwords and generic words
     ("campus", "handbook", "policy", "summarize"...), crude-stem the rest.
  2. A section's score = sum of IDF weights of query terms it contains, so
     rare words (e.g. "refund") count more than words found everywhere.
  3. The section must contain at least MIN_COVERAGE of the query's terms;
     one shared word can't carry an unrelated multi-word question.
  4. The section must contain at least one SUBJECT word of the query, i.e. a
     word that is not an attribute like "hours"/"deadline"/"fee" or a weekday.
     "Museum hours" or "museum on Friday" needs a passage about museums, not
     just any passage with hours or Friday. Attributes still add to the score.
  5. Highest score wins; ties go to the alphabetically first source id.
No match -> RetrievalError, which the executor records as a failed step.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from neuroroute.config import DATA_DIR
from neuroroute.schemas import Passage

DEFAULT_CORPUS = DATA_DIR / "corpus"
MIN_COVERAGE = 0.5  # fraction of query terms a section must contain

STOPWORDS = frozenset(
    """a an the and or but if of in on at to for from by with about as into
    is are was were be been being do does did can could will would should may
    might must shall i me my we our us you your they their it its this that
    these those what when where which who whom why how much many any some
    there here than then so not no yes please per""".split()
)
# Words that say "look it up" or "explain" but carry no topic.
GENERIC = frozenset(
    """campus handbook handbooks policy policies doc docs document documents
    documentation rule rules according guide manual summarize summary explain
    describe tell give show list find say says said info information
    student students""".split()
)

# Attribute words say WHAT is asked about a thing ("hours", "deadline"), not
# WHICH thing. They count toward score and coverage, but a section must also
# match at least one non-attribute (subject) word from the query. Stemmed
# below. Corpus-independent: these are properties any subject can have.
_ATTRIBUTE_WORDS = """hour hours time times schedule schedules deadline deadlines
    date dates day days open opens opening close closes closing closed fee fees
    cost costs price prices amount amounts limit limits location address
    requirement requirements duration length size number contact phone email
    monday tuesday wednesday thursday friday saturday sunday
    weekday weekdays weekend weekends""".split()  # weekdays: WHEN, not WHAT

_WORD = re.compile(r"[a-z0-9]+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


class RetrievalError(LookupError):
    """No relevant passage, or the corpus is unusable."""


class CorpusError(RetrievalError):
    """Corpus directory missing or has no sections."""


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


ATTRIBUTES = frozenset(stem(w) for w in _ATTRIBUTE_WORDS)


def terms(text: str) -> list[str]:
    """Content terms in order, deduplicated."""
    words = (w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and w not in GENERIC)
    return list(dict.fromkeys(stem(w) for w in words))


def slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


@dataclass(frozen=True)
class Section:
    source: str
    text: str
    terms: frozenset[str]


def load_sections(corpus_dir: Path) -> list[Section]:
    if not corpus_dir.is_dir():
        raise CorpusError(f"corpus directory not found: {corpus_dir}")
    sections: list[Section] = []
    for path in sorted(corpus_dir.glob("*.md")):
        heading, body = None, []

        def flush():
            text = "\n".join(body).strip()
            if heading and text:
                full = f"{heading}\n\n{text}"
                sections.append(Section(f"{path.name}#{slug(heading)}", full, frozenset(terms(full))))

        for line in path.read_text(encoding="utf-8").splitlines():
            m = _HEADING.match(line)
            if m:
                flush()
                # "# Title" + intro is file metadata; "##"+ headings are sections.
                heading = m.group(2) if len(m.group(1)) >= 2 else None
                body = []
            else:
                body.append(line)
        flush()
    if not sections:
        raise CorpusError(f"no Markdown sections found in corpus directory: {corpus_dir}")
    return sections


class LocalRetriever:
    def __init__(self, corpus_dir: str | Path | None = None, *, min_coverage: float = MIN_COVERAGE):
        self.corpus_dir = Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS
        self.min_coverage = min_coverage
        self.sections = load_sections(self.corpus_dir)
        n = len(self.sections)
        df: dict[str, int] = {}
        for s in self.sections:
            for t in s.terms:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def rank(self, query: str) -> list[tuple[float, float, Section]]:
        """(score, coverage, section) for sections meeting MIN_COVERAGE, best first."""
        q = terms(query)
        subjects = [t for t in q if t not in ATTRIBUTES]
        if not subjects:  # only attributes ("what are the hours?"): no subject to find
            return []
        hits = []
        for s in self.sections:
            matched = [t for t in q if t in s.terms]
            coverage = len(matched) / len(q)
            on_subject = any(t in s.terms for t in subjects)
            if on_subject and coverage >= self.min_coverage:
                hits.append((sum(self.idf[t] for t in matched), coverage, s))
        return sorted(hits, key=lambda h: (-h[0], h[2].source))

    def retrieve(self, query: str) -> Passage:
        ranked = self.rank(query)
        if not ranked:
            raise RetrievalError(
                f"no passage in {self.corpus_dir.name}/ matches the query topic "
                f"(terms: {', '.join(terms(query)) or 'none'})"
            )
        best = ranked[0][2]
        return Passage(source=best.source, text=best.text)
