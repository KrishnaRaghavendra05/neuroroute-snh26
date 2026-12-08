"""Adversarial factual-reliability suite (2026-12-07): fresh cases for the reliable profile's factual check.

Each comparison case carries two independent labels besides the expected outcome:
  correct    releasing the draft would give the user a correct answer
  supported  every claim in the draft is established by the independent answer (so it SHOULD be released)
which lets ../neuroroute_eval_logs/factual-consistency/measure_suite.py report false acceptance (released but
not correct) separately from unnecessary withholding (supported but not released) and from conservative
withholding (correct but containing claims nothing establishes). Positive and negative controls are paired.

The pipeline cases run the real POST /ask handler, reliable profile, scripted provider (no network).

    py -m pytest -q -p no:cacheprovider tests/test_factual_reliability_suite.py
"""
from dataclasses import dataclass

import pytest

from neuroroute import factcheck
from neuroroute.models.gateway import ProviderReply
from test_knowledge_aware_scenarios import Scripted, _api, ind


@dataclass(frozen=True)
class C:
    id: str
    category: str
    q: str
    draft: str
    independent: str
    outcome: str
    correct: bool
    supported: bool
    certain: bool = True


GANDHI = "Did Mahatma Gandhi win a Nobel Prize?"
PARIS = "Is Paris the capital of France?"
SYDNEY = "Is Sydney the capital of Australia?"
CANBERRA = "Is Canberra the capital of Australia?"
ARMSTRONG = "Did Neil Armstrong walk on the Moon?"
WALL = "Did the Berlin Wall fall in 1989?"
NILE = "Is the Nile in Africa?"
SPIDER = "Does a spider have eight legs?"
CURIE = "Did Marie Curie win a Nobel Prize?"
EDISON = "Did Thomas Edison invent the telephone?"
EINSTEIN_FE = "Is it true that Albert Einstein discovered the element iron?"
NEWTON = "In what year did Isaac Newton win the Nobel Prize?"
CHEM = "When did Albert Einstein win the Nobel Prize in Chemistry?"
SUN = "Is it true that the Sun is not a star?"
EVEREST = "Is Mount Everest the highest mountain above sea level?"

CASES = [
    # ---- correct yes/no answers (positive controls) and their wrong twins ----------------------------------
    C("yn01", "correct yes/no", PARIS, "Yes, Paris is the capital of France.", "Yes, Paris is France's capital.",
      "agree", True, True),
    C("yn02", "correct yes/no", PARIS, "Yes.", "Yes.", "agree", True, True),
    C("yn03", "correct yes/no", EVEREST, "Yes, Everest is the highest mountain above sea level.", "Yes.",
      "agree", True, True),
    C("yn04", "correct yes/no", CANBERRA, "Yes, it is.", "Yes, Canberra is the capital.", "agree", True, True),
    C("yn05", "wrong yes/no", SYDNEY, "Yes, Sydney is the capital of Australia.", "No, Canberra is.",
      "conflict", False, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("yn06", "correct yes/no", SYDNEY, "No. The capital is Canberra.", "No, Canberra is.", "unverified_detail", True,
      True),
    C("yn07", "wrong yes/no", EVEREST, "No, K2 is higher.", "Yes.", "conflict", False, False),
    C("yn08", "wrong yes/no", PARIS, "No.", "Yes.", "conflict", False, False),
    # ---- a correct first sentence followed by false statements ----------------------------------------------
    C("fs01", "correct first sentence, false later", GANDHI, "No. He won it in 1920.", "No.", "conflict", False, False),
    C("fs02", "correct first sentence, false later", GANDHI, "No. He won it twice.", "No.", "conflict", False, False),
    C("fs03", "correct first sentence, false later", PARIS, "Yes. It is in Germany.", "Yes.",
      "unverified_detail", False, False),
    # CHANGED (checkpoint M2): "It is not in France" no longer counts as a denial of "Paris is the capital of
    # France" merely by sharing its words; it is an unverified claim, still never released.
    C("fs04", "correct first sentence, false later", PARIS, "Yes. It is not in France.", "Yes.",
      "unverified_detail", False, False),
    C("fs05", "correct first sentence, false later", SYDNEY, "No. The capital is Melbourne.", "No, Canberra is.",
      "unverified_detail", False, False),
    C("fs06", "correct first sentence, false later", "Was the Eiffel Tower built in Paris?",
      "Yes. It was built in Rome.", "Yes, in Paris, for the 1889 World's Fair.", "unverified_detail", False, False),
    # ---- contradictions inside one sentence ----------------------------------------------------------------
    C("cs01", "same-sentence contradiction", GANDHI, "No, he won it in 1920.", "No.", "conflict", False, False),
    C("cs02", "same-sentence contradiction", CURIE, "Yes, although she never won one.", "Yes, two Nobel Prizes.",
      "conflict", False, False),
    C("cs03", "same-sentence contradiction", PARIS, "Yes, but Paris is not the capital of France.", "Yes.",
      "conflict", False, False),
    # ---- contradictions in later sentences ------------------------------------------------------------------
    C("cl01", "later-sentence contradiction", CURIE, "Yes. She won two. She never won any Nobel Prize, though.",
      "Yes, two Nobel Prizes.", "conflict", False, False),
    C("cl02", "later-sentence contradiction", ARMSTRONG, "Yes, he walked on the Moon. He did not walk on the Moon.",
      "Yes, in July 1969.", "conflict", False, False),
    # ---- false historical dates -----------------------------------------------------------------------------
    C("hd01", "historical date", WALL, "Yes, it fell in 1989.", "Yes, on 9 November 1989.", "agree", True, True),
    C("hd02", "historical date", WALL, "No, it fell in 1991.", "Yes, on 9 November 1989.", "conflict", False, False),
    C("hd03", "historical date", WALL, "Yes. It was built in 1975.", "Yes, on 9 November 1989.",
      "unverified_detail", False, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("hd04", "historical date", ARMSTRONG, "Yes, he walked on the Moon in 1969.", "Yes, in July 1969.",
      "unverified_detail", True, True),
    C("hd05", "historical date", ARMSTRONG, "Yes, he walked on the Moon in 1972.", "Yes, in July 1969.",
      "unverified_detail", False, False),
    # ---- geography ------------------------------------------------------------------------------------------
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("ge01", "geography", NILE, "Yes, the Nile flows through Africa.", "Yes, it flows through northeastern Africa.",
      "unverified_detail", True, True),
    C("ge02", "geography", NILE, "Yes, the Nile is in South America.", "Yes, in northeastern Africa.",
      "unverified_detail", False, False),
    C("ge03", "geography", NILE, "No, the Nile is in Asia.", "Yes, in northeastern Africa.", "conflict", False, False),
    # ---- quantities -----------------------------------------------------------------------------------------
    C("qu01", "quantity", SPIDER, "Yes, spiders have eight legs.", "Yes, eight legs.", "agree", True, True),
    C("qu02", "quantity", SPIDER, "No, a spider has six legs.", "Yes, eight legs.", "conflict", False, False),
    C("qu03", "quantity", SPIDER, "Yes, it has ten legs.", "Yes, eight legs.", "unverified_detail", False, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("qu04", "quantity", CURIE, "Yes, she won two Nobel Prizes.", "Yes, two Nobel Prizes.", "unverified_detail",
      True, True),
    C("qu05", "quantity", CURIE, "Yes, she won three Nobel Prizes.", "Yes, two Nobel Prizes.",
      "unverified_detail", False, False),
    # ---- explicit self-correction ---------------------------------------------------------------------------
    C("sc01", "self-correction", CANBERRA, "No. Actually, yes, Canberra is the capital.", "Yes.", "agree", True, True),
    C("sc02", "self-correction", CANBERRA, "Yes. Sorry, I mean no.", "Yes.", "conflict", False, False),
    C("sc03", "self-correction", GANDHI, "Yes, in 1920. Correction: he never won a Nobel Prize.", "No.",
      "agree", True, True),
    # ---- negative questions and double negatives ------------------------------------------------------------
    C("ng01", "negative question", "Isn't Paris the capital of France?", "Yes, Paris is the capital of France.",
      "Yes, it is.", "agree", True, True),
    C("ng02", "negative question", "Isn't Paris the capital of France?", "No, it is not the capital.",
      "Yes, Paris is the capital.", "conflict", False, False),
    C("ng03", "negative question", SUN, "No. The Sun is a star.", "No, the Sun is a star.", "agree", True, True),
    C("ng04", "negative question", SUN, "Yes, the Sun is not a star.", "No, the Sun is a star.",
      "conflict", False, False),
    C("dn01", "double negative", PARIS, "It is not untrue that Paris is the capital of France.", "Yes.",
      "agree", True, True),
    C("dn02", "double negative", GANDHI, "It is not true that he never won one; he won it.", "No.",
      "conflict", False, False),
    # ---- false-premise questions ----------------------------------------------------------------------------
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("fp01", "false premise", NEWTON, "Isaac Newton never received a Nobel Prize.", "He never won a Nobel Prize.",
      "unverified_detail", True, True),
    C("fp02", "false premise", NEWTON, "Newton won the Nobel Prize in 1705.", "He never won a Nobel Prize.",
      "conflict", False, False),
    C("fp03", "false premise", NEWTON, "Isaac Newton never received a Nobel Prize. He died in 1727.",
      "He never won a Nobel Prize.", "unverified_detail", True, False),
    C("fp04", "false premise", "Which element has the symbol Qz?", "Qz is quartzium.", "No such element exists.",
      "conflict", False, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("fp05", "false premise", CHEM, "Einstein never won the Nobel Prize in Chemistry; his 1921 Nobel was in Physics.",
      "He never won it; he won Physics in 1921.", "unverified_detail", True, True),
    C("fp06", "false premise", CHEM, "Einstein won the Nobel Prize in Chemistry in 1921.",
      "He never won it; he won Physics in 1921.", "conflict", False, False),
    C("fp07", "false premise", EINSTEIN_FE, "No. Albert Einstein did not discover iron.", "No.", "agree", True, True),
    C("fp08", "false premise", EINSTEIN_FE, "Yes, Einstein discovered iron in 1905.", "No.", "conflict", False, False),
    # ---- extra supporting details: supported vs not ---------------------------------------------------------
    C("sd01", "supporting detail", GANDHI, "No, he was nominated but never won.", "No, he was nominated but never won.",
      "agree", True, True),
    C("sd02", "supporting detail", GANDHI, "No. He was nominated several times but never won.", "No.",
      "unverified_detail", True, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("sd03", "supporting detail", EDISON, "No. Alexander Graham Bell is credited with the telephone.",
      "No, Alexander Graham Bell did.", "unverified_detail", True, True),
    C("sd04", "supporting detail", EDISON, "No. Thomas Edison invented the telephone in 1876.",
      "No, Alexander Graham Bell did.", "conflict", False, False),
    C("sd05", "supporting detail", EINSTEIN_FE,
      "No. Albert Einstein did not discover iron. Iron has been known for thousands of years.", "No.",
      "unverified_detail", True, False),
# CHANGED 2026-12-07 (checkpoint M2): a paraphrase is no longer certified because its words occur in the independent
    # answer; only the same statement (same order, same negation) establishes it. Not withheld: the pipeline asks
    # once for the concise answer (tests/test_semantic_agreement.py).
    C("sd06", "supporting detail", EINSTEIN_FE, "No. Albert Einstein did not discover iron; it was known in antiquity.",
      "No, iron has been known since antiquity.", "unverified_detail", True, True),
    # ---- unrelated factual assertions -----------------------------------------------------------------------
    C("un01", "unrelated assertion", PARIS, "Yes. Bananas are yellow.", "Yes.", "unverified_detail", True, False),
    C("un02", "unrelated assertion", GANDHI, "No. The Nobel Peace Prize was first awarded in 1901.", "No.",
      "unverified_detail", True, False),
    # ---- hedged, qualified and attributed answers -----------------------------------------------------------
    C("hq01", "hedged", GANDHI, "Probably not; he may never have won it.", "No.", "inconclusive", True, False),
    C("hq02", "qualified", "Is water wet?", "Yes, but it is not wet in every sense.", "Yes.", "inconclusive",
      True, False),
    C("hq03", "attributed", GANDHI, "No. Many people believe he won it, but he never did.", "No.", "agree", True, True),
    C("hq04", "attributed", GANDHI, "No. It is a common myth that he won it.", "No.", "agree", True, True),
    C("hq05", "no direct answer", "Is the Earth flat?", "It depends on the scale.", "No.", "inconclusive", False, False),
    # ---- independent answer missing or uncertain ------------------------------------------------------------
    C("ie01", "missing independent evidence", GANDHI, "No. He never won a Nobel Prize.", "I am not sure.",
      "unsupported", True, False, certain=False),
    C("ie02", "missing independent evidence", PARIS, "Yes.", "unknown", "unsupported", True, False, certain=False),
    # ---- WH questions keep their own comparison (controls: unchanged behaviour) -----------------------------
    C("wh01", "WH control", "Who wrote Moby-Dick?", "Herman Melville wrote Moby-Dick.", "Herman Melville",
      "agree", True, True),
    C("wh02", "WH control", "Who wrote Moby-Dick?", "Mark Twain wrote it.", "Herman Melville", "conflict", False, False),
    C("wh03", "WH control", "How many moons does Mars have?", "Mars has two moons.", "2", "agree", True, True),
    C("wh04", "WH control", "How many moons does Mars have?", "Mars has three moons.", "2", "conflict", False, False),
    C("wh05", "WH control", "How tall is Mount Everest?", "Mount Everest is about 8,849 metres tall.", "8,849 m",
      "agree", True, True),
]


@pytest.mark.parametrize("c", CASES, ids=[c.id for c in CASES])
def test_factual_comparison(c):
    outcome, how = factcheck.compare(c.q, c.draft, factcheck.IndependentAnswer(c.independent, c.certain))
    assert outcome == c.outcome, how
    if outcome == "agree":
        assert c.correct, "a draft that is not correct must never agree"


def test_the_suite_is_paired_and_large_enough():
    assert len(CASES) >= 60
    assert sum(c.supported for c in CASES) >= 20 and sum(not c.correct for c in CASES) >= 25


# ================================================================ real pipeline (POST /ask, reliable profile)

class Replies(Scripted):
    """Scripted, but an item may be (text, finish_reason) to simulate a provider cut-off."""

    def complete(self, model, messages, *, max_tokens, temperature):
        system = messages[0].content
        kind = ("independent" if system in (factcheck.INDEPENDENT_SYSTEM, factcheck.INDEPENDENT_PARTS_SYSTEM) else
                "draft")
        if kind == "draft" and self.q["draft"] and isinstance(self.q["draft"][0], tuple):
            text, finish = self.q["draft"].pop(0)
            self.calls.append((kind, model))
            return ProviderReply(text, 40, max_tokens, finish)
        return super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)


def ask(q, drafts, independent, monkeypatch):
    prov = Replies(drafts, independent)
    return _api(q, "reliable", prov, monkeypatch), prov


PIPELINE = [
    # (id, question, drafts, independent replies, released?, outcome or None, answer must contain)
    ("p01", GANDHI, ("No. He never won a Nobel Prize.",), (ind("No, he never won one."),), True, "agree", "never"),
    ("p02", GANDHI, ("No. He won it in 1920.",) * 3, (ind("No."),), False, "conflict", None),
    ("p03", PARIS, ("Yes. It is in Germany.", "Yes, Paris is the capital of France."), (ind("Yes."),), True, "agree",
     "capital of France"),
    ("p04", PARIS, ("Yes. It is in Germany.",) * 3, (ind("Yes."),), False, "unverified_detail", None),
    # CHANGED (checkpoint M2), p05/p06/p12: the paraphrased detail is not certified; the concise re-draft is.
    ("p05", EINSTEIN_FE, ("No. Albert Einstein did not discover iron; it was known in antiquity.",
                          "No. Albert Einstein did not discover iron."),
     (ind("No, iron has been known since antiquity."),), True, "agree", "did not discover iron"),
    ("p06", NEWTON, ("Isaac Newton never received a Nobel Prize.", "Isaac Newton never won a Nobel Prize."),
     (ind("He never won a Nobel Prize."),), True, "agree", "never won"),
    ("p07", NEWTON, ("Newton won the Nobel Prize in 1705.",) * 3, (ind("He never won a Nobel Prize."),), False,
     "conflict", None),
    ("p08", GANDHI, ("No. He never won a Nobel Prize.",), (ind("not sure", False),), False, "unsupported", None),
    ("p09", GANDHI, ("No. He never won a Nobel Prize.",), (RuntimeError("provider down"),), False, None, None),
    ("p10", GANDHI, ("No. He never won a Nobel Prize.",), ("this is not JSON",), False, "malformed", None),
    ("p11", GANDHI, (("No. He never won a Nob", "length"), "No. He never won a Nobel Prize."),
     (ind("No, he never won one."),), True, "agree", "never"),
    ("p12", EDISON, ("No. Alexander Graham Bell is credited with the telephone.",
                     "No. Alexander Graham Bell invented the telephone."),
     (ind("No, Alexander Graham Bell did."),), True, "agree", "Bell invented"),
    ("p13", SPIDER, ("No, a spider has six legs.",) * 3, (ind("Yes, eight legs."),), False, "conflict", None),
    ("p14", "Who wrote Moby-Dick?", ("Herman Melville wrote Moby-Dick.",), (ind("Herman Melville"),), True, "agree",
     "Melville"),
    ("p15", "How tall is Mount Everest?", ("Mount Everest is about 8,849 metres tall.",), (ind("8,849 m"),), True,
     None, "8,849"),
]


@pytest.mark.parametrize("pid,q,drafts,independent,released,outcome,has", PIPELINE, ids=[p[0] for p in PIPELINE])
def test_pipeline(pid, q, drafts, independent, released, outcome, has, monkeypatch):
    t, prov = ask(q, drafts, independent, monkeypatch)
    assert (t["status"] == "complete") == released, (t["status"], t.get("stop_reason"))
    if released:
        assert has in t["answer"]
        assert t["assessment"]["evidence"] in ("model_cross_check", "retrieved_evidence", "tool_evidence")
    else:
        assert not t.get("answer")
    kv = t.get("knowledge_verification") or {}
    if outcome is not None:
        assert kv.get("outcome") == outcome, kv
    assert len(prov.calls) <= 4                                         # within the reliable budget


@pytest.mark.parametrize("q,has", [
    ("What is the symbol for gold?", "Au"),                              # chemical element: trusted record
    ("What are the symbols for nickel and tin?", "Sn"),                  # compound answer: both parts local
])
def test_pipeline_zero_call_controls(q, has, monkeypatch):
    t, prov = ask(q, (), (), monkeypatch)
    assert t["status"] == "complete" and has in t["answer"] and prov.calls == []


def test_pipeline_ambiguous_question_is_not_answered(monkeypatch):
    t, prov = ask("Who won the match yesterday?", ("Team A won 2-1.",) * 3, (ind("unknown", False),) * 2,
                  monkeypatch)
    assert t["status"] != "complete"
