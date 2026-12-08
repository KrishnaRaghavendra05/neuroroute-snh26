"""Model/budget inspector and evidence/confidence inspector data (dashboard/pathway_graph.py), plus the renderer's
fixed wording. Offline: scenario traces come from the real pipeline with scripted FIXTURE replies."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import pathway_graph as pg  # noqa: E402
import scenarios  # noqa: E402

JS = (ROOT / "dashboard" / "assets" / "pathway" / "pathway.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def graphs():
    return {k: pg.build(scenarios.run(s), provenance="offline_fixture") for k, s in scenarios.SCENARIOS.items()}


def flags(g):
    return [f[0] for f in g["evidence"]["flags"]]


def facts(node):
    return dict(node["facts"])


def model_nodes(g):
    return [n for n in g["nodes"] if n["group"] == "model" and n["seq"]]


# ---- budget ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(scenarios.SCENARIOS))
def test_budget_totals_add_up(graphs, key):
    b = graphs[key]["budget"]
    assert b["calls_used"] <= b["calls_allowed"]
    assert len(b["per_call"]) == b["calls_used"]
    assert b["output_reported"] == sum(c["output"] or 0 for c in b["per_call"])
    assert b["output_reported"] <= b["output_allowed"]
    # reasoning is a subset of output: never larger, never added on top
    if b["reasoning"] is not None:
        assert b["reasoning"] <= b["output_reported"]
    for c in b["per_call"]:
        if c["cap"] and c["output"] is not None:
            assert c["utilization"] == pytest.approx(c["output"] / c["cap"])
        if c["reasoning"] is not None:
            assert c["visible"] == c["output"] - c["reasoning"]


def test_per_call_caps_show_the_retry_raising_the_cap(graphs):
    calls = graphs["retry"]["budget"]["per_call"]
    assert [(c["cap"], c["output"], c["truncated"]) for c in calls] == [(128, 128, True), (512, 188, False)]


def test_zero_call_route_has_an_empty_per_call_list(graphs):
    b = graphs["reference"]["budget"]
    assert b["calls_used"] == 0 and b["per_call"] == [] and b["output_reported"] == 0 and b["reasoning"] is None


def test_model_inspector_lists_every_required_fact(graphs):
    n = next(n for n in model_nodes(graphs["retry"]) if n["type"] == "retry_same_model")
    f = facts(n)
    for k in ("Model ID", "Tier", "Attempt", "Why this call", "Status", "Output-token limit (cap sent)", "Input tokens",
              "Output tokens", "Reasoning tokens (part of output)", "Cost (estimate)", "Latency", "Finish reason",
              "Confidence decision", "Why accepted"):
        assert k in f, k
    assert f["Role"] == "same-model retry (not an escalation)" and f["Output-token limit (cap sent)"] == "512"
    assert "heuristic score" in f["Confidence decision"]
    first = model_nodes(graphs["retry"])[0]
    assert "Why rejected" in facts(first) and facts(first)["Finish reason"].startswith("length")


def test_escalation_inspector_names_both_tiers(graphs):
    n = next(n for n in graphs["escalation"]["nodes"] if n["type"] == "escalation_stronger_model" and n["seq"])
    assert facts(n)["Role"].startswith("escalation ") and "→" in facts(n)["Role"]


def test_no_private_fields_reach_the_graph(graphs):
    blob = repr(graphs)
    for bad in ("api_key", "Authorization", "GROQ", "x-ratelimit", "reasoning_text", "system_prompt"):
        assert bad not in blob


# ---- evidence ----------------------------------------------------------------------------------------------

def test_compound_question_shows_per_part_coverage(graphs):
    ev = graphs["compound"]["evidence"]
    cov = ev["coverage"]
    assert cov["compound"] and cov["complete"]
    assert [(p["status"]) for p in cov["parts"]] == ["supported", "addressed"]
    assert "iron" in cov["parts"][0]["part"] and "Mona Lisa" in cov["parts"][1]["part"]
    assert "partial" in flags(graphs["compound"]) and ev["label"] == "partial_evidence"
    assert ev["independent"]["outcome"] == "agree"
    ref = next(s for s in ev["sources"] if s["type"] == "trusted_reference")
    assert ref["urls"] and all(u.startswith("https://") for u in ref["urls"])


def test_score_and_threshold_are_recorded_values(graphs):
    for key, g in graphs.items():
        ev = g["evidence"]
        if ev["score"] is not None:
            assert ev["threshold"] is not None and ev["decision"], key
    assert "Heuristic scores, not probabilities of correctness" in JS


@pytest.mark.parametrize("key,flag", [("retry", "truncation"), ("withhold", "contradiction"),
                                      ("clarification", "clarification"), ("compound", "partial")])
def test_signal_flags(graphs, key, flag):
    assert flag in flags(graphs[key])


def test_crosscheck_shows_the_independent_answer_beside_the_draft(graphs):
    ind = graphs["crosscheck"]["evidence"]["independent"]
    assert ind["outcome"] == "agree" and ind["answer"] and ind["model"] != pg.UNAVAILABLE
    assert "Agreement between two models is secondary evidence, not proof." in JS


def test_withheld_answer_keeps_the_disagreeing_check(graphs):
    ev = graphs["withhold"]["evidence"]
    assert ev["independent"]["outcome"] in ("disagree", "conflict") or "contradiction" in flags(graphs["withhold"])
    assert ev["rejected"] and graphs["withhold"]["terminal"]["type"] == "withheld_answer"


def test_clarification_and_deterministic_completion_are_shown(graphs):
    assert graphs["clarification"]["evidence"]["clarification"]["question"]
    comp = graphs["arithmetic"]["evidence"]["completion"]
    assert comp and comp["source"] and comp["validation"]


def test_handbook_passages_are_listed_as_sources(graphs):
    assert any(s["type"] == "handbook_retrieval" for s in graphs["handbook"]["evidence"]["sources"])


@pytest.mark.parametrize("key,typ", [("vision", "vision"), ("audio", "audio")])
def test_media_tools_are_sources(graphs, key, typ):
    assert any(s["type"] == typ for s in graphs[key]["evidence"]["sources"])


def test_budget_exhaustion_and_verification_failure_flags():
    t = scenarios.run(scenarios.SCENARIOS["crosscheck"])
    t = copy.deepcopy(t)
    for s in t["steps"]:
        if (s.get("step") or {}).get("kind") == "verify":
            s["status"] = "failed"
    t["stop_code"] = "budget_exhausted"
    f = [x[0] for x in pg.evidence(t)["flags"]]
    assert "verification_failure" in f and "budget_exhaustion" in f


def test_rejected_drafts_are_collapsed_by_default():
    # rejected drafts render inside <details> without the open attribute
    i = JS.index("REJECTED DRAFTS") if "REJECTED DRAFTS" in JS else JS.lower().index("rejected drafts")
    window = JS[i - 600:i + 1200]
    assert '"details"' in window and "open:" not in window and ".open =" not in window
