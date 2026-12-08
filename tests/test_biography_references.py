"""Source-backed verification for biography lookups, through POST /ask.

Every model reply and verifier verdict here is SCRIPTED FIXTURE data: these tests show
that routing, evidence passing and the release rules work, not how accurate a live
verifier is. What is real: the estimator, router, the reference collection
(data/references/people.json) and its subject matching, the budget ledger, the
executor and the confidence check. No request leaves the process."""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute import confidence
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import REFERENCE_INSTRUCTION
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.router import BUDGETS, route
from neuroroute.tools.references import DEFAULT_REFERENCES, ReferenceIndex

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
HAZELWOOD_URLS = ["https://alihazelwood.com/", "https://www.penguinrandomhouse.com/authors/2245496/ali-hazelwood/"]
ISHIGURO_URLS = ["https://www.nobelprize.org/prizes/literature/2017/ishiguro/biographical/",
                 "https://www.nobelprize.org/prizes/literature/2017/ishiguro/facts/",
                 "https://www.nobelprize.org/prizes/literature/2017/bio-bibliography/"]


def verdict(v, reason="scripted fixture verdict"):
    return json.dumps({"verdict": v, "reason": reason})


class Scripted:
    """FIXTURE provider: replies in order; records model, cap and both messages of every call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append({"model": model, "max_tokens": max_tokens,
                           "system": messages[0].content, "prompt": messages[-1].content})
        if not self.replies:
            raise AssertionError(f"unexpected extra call to {model}")
        return ProviderReply(self.replies.pop(0), 150, 30, finish_reason="stop")


@pytest.fixture
def ask():
    client = TestClient(app)

    def _ask(query, *replies, **extra):
        prov = Scripted(*replies)
        app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(Gateway(prov, S))
        r = client.post("/ask", json={"query": query, **extra})
        assert r.status_code == 200
        return r.json(), prov

    yield _ask
    app.dependency_overrides.clear()


def lookup_step(t):
    return next(s for s in t["steps"] if s["step"]["kind"] == "retrieval")


def verify_step(t):
    return next(s for s in t["steps"] if s["step"]["kind"] == "verify")


def assert_reference_in_both_prompts(prov, subject_id, urls, *, absent=()):
    draft, check = prov.calls
    for call in (draft, check):
        assert f"people.json#{subject_id}" in call["prompt"]
        assert all(u in call["prompt"] for u in urls)
        assert not any(f"people.json#{other}" in call["prompt"] for other in absent)  # never another person's passage
    assert REFERENCE_INSTRUCTION in draft["system"]
    assert check["system"] == confidence.REFERENCE_VERIFIER_SYSTEM
    assert draft["model"] != check["model"]  # a distinct verifier


# ---- 1. supported biography: retained ------------------------------------------------------

def test_supported_biography_is_released_as_source_verified(ask):
    draft = ("Ali Hazelwood is a romance novelist, originally from Italy, who moved to the US for a PhD in "
             "neuroscience; her books include The Love Hypothesis [people.json#ali-hazelwood].")
    t, prov = ask("Who is Ali Hazelwood?", draft, verdict("supported"))
    assert t["status"] == "complete" and t["answer"] == draft and t["stop_code"] == "accepted"
    assert [s["kind"] for s in t["plan"]["steps"]] == ["retrieval", "model", "verify"]
    assert t["plan"]["budget"] == BUDGETS["easy"].model_dump()  # same budget as any easy route
    ref = lookup_step(t)
    assert (ref["status"], ref["source"], ref["source_urls"]) == ("ok", "people.json#ali-hazelwood", HAZELWOOD_URLS)
    assert_reference_in_both_prompts(prov, "ali-hazelwood", HAZELWOOD_URLS, absent=("kazuo-ishiguro",))
    assert [(c["model"], c["max_tokens"]) for c in prov.calls] == [(SMALL, 128), (MEDIUM, 128)]
    assert t["budget"]["model_calls_used"] == 2 == t["budget"]["limits"]["max_model_calls"]
    a = t["assessment"]
    assert a["decision"] == "accept" and a["verifier_verdict"] == "supported" and a["verifier_model"] == MEDIUM
    assert a["score"] == 0.8 and a["threshold"] == 0.5  # +0.2 verdict, +0.1 citation; threshold unchanged
    assert any(r.startswith("source check: verifier qwen/qwen3.8-27b says supported against the reference "
                            "people.json#ali-hazelwood (https://alihazelwood.com/;") for r in a["reasons"])


def test_second_person_resolves_to_their_own_reference(ask):
    draft = "Kazuo Ishiguro is a novelist born in Nagasaki in 1954 who won the 2017 Nobel Prize in Literature."
    t, prov = ask("Who is Kazuo Ishiguro?", draft, verdict("supported"))
    assert t["status"] == "complete" and t["answer"] == draft
    ref = lookup_step(t)
    assert (ref["source"], ref["source_urls"]) == ("people.json#kazuo-ishiguro", ISHIGURO_URLS)
    assert_reference_in_both_prompts(prov, "kazuo-ishiguro", ISHIGURO_URLS, absent=("ali-hazelwood",))
    assert "Nagasaki" in prov.calls[1]["prompt"] and "Italy" not in prov.calls[1]["prompt"]


# ---- 2-4. unsupported, contradicted or unsettled: withheld --------------------------------

@pytest.mark.parametrize("query, draft, v, why", [
    # accurate except one added job the reference does not state
    ("Who is Ali Hazelwood?",
     "Ali Hazelwood is a romance novelist from Italy with a neuroscience PhD who also works as a software engineer.",
     "insufficient_evidence", "the reference does not mention software engineering"),
    # the screenshot's claim: explicit conflicts with origin and profession
    ("Who is Ali Hazelwood?", "Ali Hazelwood is a prominent Australian author and former software engineer.",
     "contradicted", "the reference says she is originally from Italy and trained in neuroscience"),
    # a residence question the reference cannot answer, answered anyway
    ("Where does Ali Hazelwood live now?", "Ali Hazelwood currently lives in Boston.",
     "insufficient_evidence", "the reference does not state where she currently lives"),
    # the second person, one added nationality claim
    ("Who is Kazuo Ishiguro?", "Kazuo Ishiguro is a Japanese-born novelist who holds Canadian citizenship.",
     "insufficient_evidence", "the reference does not state any citizenship"),
])
def test_rejected_source_check_withholds_and_records_why(ask, query, draft, v, why):
    t, prov = ask(query, draft, verdict(v, why))
    assert t["status"] == "failed" and t["stop_code"] == "answer_withheld"
    assert t["answer"] == "" and t["draft"] == draft
    assert len(prov.calls) == 2 and t["escalations"] == 0  # the two easy calls; never regenerated
    assert verify_step(t)["verdict"] == v
    a = t["assessment"]
    assert a["decision"] == "withhold" and a["verifier_verdict"] == v and a["threshold"] == 0.5
    assert why in t["stop_reason"] and f"says {v} against the reference" in t["stop_reason"]
    assert "withheld rather than regenerated" in t["stop_reason"]


def test_residence_question_answered_honestly_from_the_reference_is_released(ask):
    draft = "The reference does not say where Ali Hazelwood currently lives."
    t, prov = ask("Where does Ali Hazelwood live now?", draft,
                  verdict("supported", "the reference indeed does not state a current residence"))
    assert t["status"] == "complete" and t["answer"] == draft
    assert t["estimate"]["biography_subject"] == "Ali Hazelwood"
    assert_reference_in_both_prompts(prov, "ali-hazelwood", HAZELWOOD_URLS)


def test_verifier_failure_never_releases_the_draft(ask):
    t, prov = ask("Who is Ali Hazelwood?", "Ali Hazelwood is a romance novelist.", "I think it's fine.")
    assert t["status"] == "failed" and t["answer"] == "" and t["stop_code"] == "step_failed"
    assert "MalformedVerdict" in verify_step(t)["error"]


# ---- 5. no matching reference: visible, never described as source-verified -----------------

@pytest.mark.parametrize("query, detail", [
    ("Who is Taylor Placeholder?", "no reference in the people collection matches 'Taylor Placeholder'"),
    ("Who is Hazelwood?", "ambiguous: 'Hazelwood' is only part of a name in the reference collection "
                          "(candidates: Ali Hazelwood); give the full name. No reference attached"),
])
def test_missing_or_ambiguous_subject_is_visible_and_unverified(ask, query, detail):
    draft = "A fixture answer from the model's own knowledge."
    t, prov = ask(query, draft)
    assert t["status"] == "complete" and t["answer"] == draft  # same release rule as before this feature
    ref = lookup_step(t)
    assert (ref["status"], ref["output"], ref["source"], ref["source_urls"]) == ("not_applicable", detail, None, [])
    v = verify_step(t)
    assert v["status"] == "skipped" and v["model"] is None and "not source-verified" in v["error"]
    assert len(prov.calls) == 1 and "people.json#" not in prov.calls[0]["prompt"]  # no passage attached
    assert REFERENCE_INSTRUCTION not in prov.calls[0]["system"]
    a = t["assessment"]
    assert a["score"] == 0.5 and a["verifier_verdict"] is None and a["verifier_model"] is None
    assert a["reasons"] == [f"not source-verified: {detail}; this answer comes from the model's own knowledge "
                            "and was not checked against a source"]
    assert not any("source check" in r for r in a["reasons"])


# ---- controls ---------------------------------------------------------------------------

def test_calculator_control_is_unchanged(ask):
    t, prov = ask("What is 500 + 456?", "500 + 456 = 956.")
    assert [s["kind"] for s in t["plan"]["steps"]] == ["tool", "model"]
    assert t["estimate"]["biography_subject"] is None and t["status"] == "complete"
    assert t["assessment"]["score"] == 0.8 and len(prov.calls) == 1
    assert REFERENCE_INSTRUCTION not in prov.calls[0]["system"]


def test_handbook_question_keeps_its_corpus_retrieval(ask):
    t, prov = ask("According to the campus handbook, what is the total standard double-room dorm fee for three "
                  "semesters?", "The total is $4,350 [housing.md#dorm-fees].")
    assert t["plan"]["steps"][0] == {"kind": "retrieval", "tier": None, "tool": None, "args": {}}
    assert lookup_step(t)["source"] == "housing.md#dorm-fees" and t["status"] == "complete"


def test_detailed_biography_keeps_its_answer_length_budget(ask):
    t, prov = ask("Who is Kazuo Ishiguro?", "Kazuo Ishiguro is a novelist [people.json#kazuo-ishiguro].",
                  verdict("supported"), answer_length="detailed")
    assert t["plan"]["budget"]["max_tokens_per_call"] == 2048 and t["plan"]["budget"]["max_output_tokens"] == 4096
    assert [c["max_tokens"] for c in prov.calls] == [2048, 2048] and t["status"] == "complete"


def test_high_risk_route_is_unchanged():
    plan = route(estimate("Is it safe to take ibuprofen with warfarin?"))
    assert [(s.kind, s.args) for s in plan.steps] == [("model", {}), ("verify", {})]


def test_live_ask_steps_table_shows_the_reference_and_the_no_match_reason(ask):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_view

    t, _ = ask("Who is Ali Hazelwood?", "Ali Hazelwood is an Australian engineer.", verdict("contradicted", "x"))
    rows = live_view.step_rows(t)
    assert [r["step"] for r in rows] == ["Look up reference", "Model answer", "Verify against reference"]
    assert rows[0]["tier or tool"] == "people references"
    assert rows[0]["detail"] == "source people.json#ali-hazelwood (" + "; ".join(HAZELWOOD_URLS) + ")"
    assert rows[1]["detail"].startswith("rejected draft (not released)") and rows[2]["detail"] == "verdict contradicted"
    t, _ = ask("Who is Taylor Placeholder?", "A fixture answer.")
    rows = live_view.step_rows(t)
    assert rows[0]["status"] == "not_applicable" and "no reference" in rows[0]["detail"]
    assert rows[2]["status"] == "skipped" and "not source-verified" in rows[2]["detail"]


# ---- subject detection and matching (unit level) --------------------------------------------

@pytest.mark.parametrize("q, subject", [
    ("Who is Ali Hazelwood?", "Ali Hazelwood"),
    ("who was kazuo ishiguro", "kazuo ishiguro"),
    ("Where does Ali Hazelwood live now?", "Ali Hazelwood"),
    ("Where is Kazuo Ishiguro from?", "Kazuo Ishiguro"),
    ("When was Kazuo Ishiguro born?", "Kazuo Ishiguro"),
    ("What is Ali Hazelwood's nationality?", "Ali Hazelwood"),
    ("What does Ali Hazelwood do?", "Ali Hazelwood"),
    ("Tell me about Kazuo Ishiguro.", "Kazuo Ishiguro"),
    ("Who is first?", None),
    ("Who is the author of the handbook?", None),
    ("What is 500 + 456?", None),
    ("Who painted the Mona Lisa?", None),
    ("Five people stand in a queue: Fay, Gus, Hal, Ivy and Jo. Gus is behind Fay. Jo is last. Who is first?", None),
])
def test_biography_subject_detection(q, subject):
    e = estimate(q)
    assert e.biography_subject == subject
    if subject:  # a reference check, never extra difficulty, risk or tools
        assert (e.level, e.risk, e.needs_tools, e.needs_retrieval) == ("easy", 0.0, [], False)


# "Tell me about X" and "What does X do?" fit any topic, so they need a subject written like a name (M7: the
# before/after run found "What does warfarin do?" planned as a biography, which under NR_FACT_POLICY cost a
# cross-check call). The person-only patterns keep accepting lower case.
@pytest.mark.parametrize("q, subject", [
    ("Tell me about photosynthesis.", None),
    ("Tell me about black holes", None),
    ("What does warfarin do?", None),
    ("What does sudo do?", None),
    ("tell me about kazuo ishiguro", None),        # lower case: read as a topic (known trade-off)
    ("Tell me about Marie Curie", "Marie Curie"),
    ("What does Elon Musk do?", "Elon Musk"),
    ("What did Napoleon do?", "Napoleon"),
    ("who is ada lovelace?", "ada lovelace"),      # "who is" implies a person: any case
])
def test_topic_wording_needs_a_name_to_be_a_biography(q, subject):
    assert estimate(q).biography_subject == subject


def test_matching_never_attaches_another_persons_passage(tmp_path):
    data = json.loads(DEFAULT_REFERENCES.read_text(encoding="utf-8"))
    data["subjects"].append({"id": "ali-hazelwood-2", "name": "Ali Hazelwood", "aliases": [],
                             "sources": ["https://example.test/other"], "facts": ["A different fixture person."]})
    path = tmp_path / "people.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    idx = ReferenceIndex(path)
    m = idx.lookup("Ali Hazelwood")
    assert m.status == "ambiguous" and m.passage is None and len(m.candidates) == 2
    assert ReferenceIndex().lookup("Kazuo Ishiguro's career").subject_id == "kazuo-ishiguro"
    assert ReferenceIndex().lookup("ALI HAZELWOOD").subject_id == "ali-hazelwood"
    assert ReferenceIndex().lookup("Ali").status == "ambiguous"
    assert ReferenceIndex().lookup("Ali Smith").status == "none"


def test_reference_collection_is_separate_and_well_formed():
    idx = ReferenceIndex()
    assert {s.id for s in idx.subjects} >= {"ali-hazelwood", "kazuo-ishiguro"}
    assert DEFAULT_REFERENCES.parent.name == "references"
    assert all(u.startswith("https://") for s in idx.subjects for u in s.sources)
    assert all(len(f) <= 120 for s in idx.subjects for f in s.facts)  # short paraphrases, not excerpts
