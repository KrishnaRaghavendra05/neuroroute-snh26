"""Offline retrieval tests: the corpus on disk decides the result."""
import json

import pytest

from neuroroute.config import DATA_DIR, Settings
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import route
from neuroroute.schemas import Passage
from neuroroute.tools.retrieval import CorpusError, LocalRetriever, RetrievalError

REFUND_SEED = next(
    json.loads(line)["question"]
    for line in (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    if json.loads(line)["id"] == "m2"
)
PARKING = "According to the campus handbook, what is the parking permit renewal deadline?"


@pytest.fixture(scope="module")
def retriever():
    return LocalRetriever()


def corpus_text(name):
    return (DATA_DIR / "corpus" / name).read_text(encoding="utf-8")


# ---- real corpus ----------------------------------------------------------------

def test_refund_seed_returns_refund_section_with_conditions(retriever):
    p = retriever.retrieve(REFUND_SEED)
    assert isinstance(p, Passage) and p.source == "refunds.md#refund-policy"
    for fact in ("14th calendar day", "100%", "50%", "day 30", "10 business days", "$75"):
        assert fact in p.text
    assert p.text.split("\n\n", 1)[1] in corpus_text("refunds.md")  # original text from disk


@pytest.mark.parametrize(
    "query, source, fact",
    [
        ("If I withdraw from my classes, how much tuition do I get refunded?", "refunds.md#refund-policy", "50%"),
        ("What is the dorm fee each semester?", "housing.md#dorm-fees", "$1,450"),
        ("When does the library close on Friday?", "library.md#library-hours", "6 pm"),
    ],
)
def test_questions_reach_their_sections(retriever, query, source, fact):
    p = retriever.retrieve(query)
    assert p.source == source and fact in p.text


@pytest.mark.parametrize(
    "query",
    [
        PARKING,                                   # shares "deadline" with refunds.md
        "What does the campus handbook policy say?",  # generic words only
        "Who won the 2018 World Cup?",
    ],
)
def test_unrelated_query_raises_clear_error(retriever, query):
    with pytest.raises(RetrievalError, match="no passage"):
        retriever.retrieve(query)


# ---- subject + attribute: the attribute alone is not evidence ----------------------

@pytest.mark.parametrize(
    "query",
    [
        "According to the campus handbook, what is the parking deadline?",  # deadline in refunds
        "According to the campus handbook, what are the museum hours?",     # hours in 2 sections
        "What are the museum opening hours?",                               # 2 attributes + subject
        "What is the gym fee?",                                             # fee in 2 sections
        "What are the hours?",                                              # attributes only
    ],
)
def test_attribute_without_subject_evidence_is_no_match(retriever, query):
    with pytest.raises(RetrievalError):
        retriever.retrieve(query)


@pytest.mark.parametrize(
    "query, source",
    [
        ("According to the campus handbook, what are the library hours?", "library.md#library-hours"),
        ("What is the dorm fee?", "housing.md#dorm-fees"),
        ("What is the enrollment fee?", "refunds.md#refund-policy"),
        ("When are quiet hours?", "housing.md#quiet-hours"),
    ],
)
def test_subject_plus_attribute_still_found(retriever, query, source):
    assert retriever.retrieve(query).source == source


def test_adding_a_section_makes_the_same_question_answerable(tmp_path):
    q = "According to the campus handbook, what are the museum hours?"
    write(tmp_path, "housing.md", corpus_text("housing.md"))
    write(tmp_path, "library.md", corpus_text("library.md"))
    with pytest.raises(RetrievalError):
        LocalRetriever(tmp_path).retrieve(q)

    write(tmp_path, "museum.md", "# Museum\n\n## Museum Hours\n\nThe campus art museum is open 9 am to 4 pm, Tuesday through Saturday.\n")
    p = LocalRetriever(tmp_path).retrieve(q)
    assert p.source == "museum.md#museum-hours"
    assert "9 am to 4 pm" in p.text


# ---- weekdays qualify time, not subject ------------------------------------------

WEEKDAYS = ["Friday", "Saturday"]  # both appear in the real corpus (quiet hours, library hours)
MUSEUM_EVENTS = (
    "# Museum\n\n## Museum Events\n\n"
    "Every Friday the campus art museum runs a free sculpture tour at 3 pm. "
    "Every Saturday it hosts a printmaking workshop at 11 am.\n"
)
EVENT_BY_DAY = {"Friday": "sculpture tour at 3 pm", "Saturday": "printmaking workshop at 11 am"}


def museum_q(day):
    return f"According to the campus handbook, what does the museum do on {day}?"


@pytest.mark.parametrize("day", WEEKDAYS)
def test_weekday_alone_does_not_qualify(retriever, day):
    assert any(day.lower() in s.text.lower() for s in retriever.sections)  # weekday is shared
    trace, prov = run(museum_q(day), retriever)
    assert [(s.step.kind, s.status) for s in trace.steps] == [("retrieval", "failed"), ("model", "skipped")]
    assert trace.steps[0].source is None and prov.prompts == []


def test_supported_subject_with_weekday_still_found(retriever):
    q = "According to the campus handbook, when does the library close on Friday?"
    trace, prov = run(q, retriever)
    assert trace.status == "complete" and trace.steps[0].source == "library.md#library-hours"
    assert "6 pm" in trace.steps[0].output and "6 pm" in prov.prompts[0]


@pytest.mark.parametrize("day", WEEKDAYS)
def test_adding_museum_events_answers_weekday_question(tmp_path, day):
    for name in ("refunds.md", "housing.md", "library.md"):
        write(tmp_path, name, corpus_text(name))
    with pytest.raises(RetrievalError):
        LocalRetriever(tmp_path).retrieve(museum_q(day))

    write(tmp_path, "museum.md", MUSEUM_EVENTS)
    trace, prov = run(museum_q(day), LocalRetriever(tmp_path))
    assert trace.status == "complete" and trace.steps[0].source == "museum.md#museum-events"
    (prompt,) = prov.prompts
    assert EVENT_BY_DAY[day] in prompt and "museum.md#museum-events" in prompt


def test_weekday_still_helps_rank_within_subject(tmp_path):
    write(tmp_path, "museum.md",
          "## Museum Collection\n\nThe museum holds 4,000 prints.\n\n"
          "## Museum Tours\n\nOn Friday the museum offers guided tours.\n")
    assert LocalRetriever(tmp_path).retrieve(museum_q("Friday")).source == "museum.md#museum-tours"


def test_repeated_queries_stable(retriever):
    first = retriever.retrieve(REFUND_SEED)
    assert all(retriever.retrieve(REFUND_SEED) == first for _ in range(3))


def test_default_corpus_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert LocalRetriever().retrieve(REFUND_SEED).source == "refunds.md#refund-policy"


# ---- temporary corpora: changing the file changes the answer -----------------------

def write(dir_, name, text):
    (dir_ / name).write_text(text, encoding="utf-8")


def test_changed_corpus_changes_returned_text(tmp_path):
    original = corpus_text("refunds.md")
    assert "14th calendar day" in original
    write(tmp_path, "refunds.md", original.replace("14th calendar day", "21st calendar day"))
    p = LocalRetriever(tmp_path).retrieve(REFUND_SEED)
    assert p.source == "refunds.md#refund-policy"
    assert "21st calendar day" in p.text and "14th calendar day" not in p.text


def test_ties_break_by_source_id(tmp_path):
    body = "Bicycle storage is in the north lot.\n"
    write(tmp_path, "b.md", "## Bicycle Storage\n\n" + body)
    write(tmp_path, "a.md", "## Bicycle Storage\n\n" + body)
    r = LocalRetriever(tmp_path)
    scores = [h[0] for h in r.rank("Where is bicycle storage?")]
    assert len(scores) == 2 and scores[0] == scores[1]
    assert r.retrieve("Where is bicycle storage?").source == "a.md#bicycle-storage"


def test_title_and_intro_are_not_passages(tmp_path):
    write(tmp_path, "x.md", "# Bicycles\n\nIntro about bicycles.\n\n## Bicycle Storage\n\nNorth lot.\n")
    assert [s.source for s in LocalRetriever(tmp_path).sections] == ["x.md#bicycle-storage"]


def test_missing_corpus_names_directory(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(CorpusError, match="not found") as info:
        LocalRetriever(missing)
    assert str(missing) in str(info.value)


@pytest.mark.parametrize("files", [{}, {"notes.txt": "## Not markdown\n\nx"}, {"empty.md": "# Title only\n"}])
def test_empty_corpus_names_directory(tmp_path, files):
    for name, text in files.items():
        write(tmp_path, name, text)
    with pytest.raises(CorpusError, match="no Markdown sections") as info:
        LocalRetriever(tmp_path)
    assert str(tmp_path) in str(info.value)


# ---- integration: estimate -> route -> LocalRetriever -> execute -> Gateway ---------

class RecordingProvider:
    def __init__(self):
        self.prompts = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.prompts.append(messages[-1].content)
        return ProviderReply("fixture summary", 200, 50)


def run(query, retriever):
    prov = RecordingProvider()
    gw = Gateway(prov, Settings(groq_api_key="test"))
    return execute(gw, query, route(estimate(query)), retriever=retriever.retrieve), prov


def test_refund_seed_end_to_end_passage_reaches_model(retriever):
    trace, prov = run(REFUND_SEED, retriever)
    assert [(s.step.kind, s.status) for s in trace.steps] == [("retrieval", "ok"), ("model", "ok")]
    assert trace.status == "complete"
    passage = retriever.retrieve(REFUND_SEED)
    (prompt,) = prov.prompts
    assert REFUND_SEED in prompt
    assert "refunds.md#refund-policy" in prompt
    assert passage.text in prompt
    assert trace.steps[0].source == passage.source and trace.steps[0].output == passage.text


def test_unsupported_handbook_question_fails_retrieval_no_model_call(retriever):
    trace, prov = run(PARKING, retriever)
    assert [(s.step.kind, s.status) for s in trace.steps] == [("retrieval", "failed"), ("model", "skipped")]
    assert "RetrievalError" in trace.steps[0].error
    assert trace.status == "failed" and trace.answer == ""
    assert prov.prompts == []
