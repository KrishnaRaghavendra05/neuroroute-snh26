"""Offline "Explore a route": the original demo helper (dashboard/demo.py) and the scenario page.

All model replies are FIXTURE data (neuroroute.fixtures.OfflineFixtureProvider);
estimation, routing, retrieval, the calculator, confidence check and escalation
are the production code."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402  (the same module object the page imports)

from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402

EX = {e.key: e for e in demo.EXAMPLES}
PAGE = str(ROOT / "dashboard" / "pages" / "1_Explore_a_route.py")


# ---- helper ---------------------------------------------------------------------------------------

def test_simple_example_one_small_call():
    t = demo.run_demo(EX["simple"].question)
    assert [(s.step.kind, s.step.tier) for s in t.steps] == [("model", "small")]
    assert (t.status, t.stop_code, t.budget.model_calls_used, t.escalations) == ("complete", "accepted", 1, 0)
    assert t.answer == "Leonardo da Vinci painted the Mona Lisa."


def test_campus_example_cites_passage_and_uses_calculator():
    t = demo.run_demo(EX["campus"].question)
    kinds = [s.step.kind for s in t.steps]
    assert kinds == ["retrieval", "tool", "model"]
    assert t.steps[0].source == "housing.md#dorm-fees"
    assert t.steps[1].output.startswith("$1,450 × 3 = $4,350")
    assert (t.status, t.stop_code, t.budget.model_calls_used) == ("complete", "accepted", 1)
    assert "housing.md#dorm-fees" in t.answer and "$4,350" in t.answer
    assert any("cites the retrieved source" in r for r in t.assessment.reasons)


def test_escalation_example_rejects_then_releases():
    t = demo.run_demo(EX["escalation"].question)
    small, medium = (s for s in t.steps if s.step.kind == "model")
    assert (small.step.tier, small.output, small.assessment.decision) == ("small", "The answer is 110874.", "escalate")
    assert "arithmetic mismatch: draft concludes 110874 but the calculator gave 110873" in small.assessment.reasons[0]
    assert (medium.step.tier, medium.attempt, medium.assessment.decision) == ("medium", 1, "accept")
    assert medium.trigger.startswith("attempt 0 (small")
    assert (t.status, t.stop_code, t.answer, t.escalations) == ("complete", "accepted", "The answer is 110873.", 1)
    assert (t.budget.model_calls_used, t.budget.limits.max_model_calls) == (2, 2)


def test_demo_uses_production_tools_and_retriever_and_no_eval_keys():
    from neuroroute import api
    assert demo.TOOLS is api.TOOLS
    src = (ROOT / "dashboard" / "demo.py").read_text(encoding="utf-8")
    for forbidden in ("data/eval", "questions.jsonl", "score_eval", "validate_eval", "argparse", "pytest"):
        assert forbidden not in src
    assert "argparse" not in (ROOT / "dashboard" / "pages" / "1_Explore_a_route.py").read_text(encoding="utf-8")


def test_demo_imports_from_any_working_directory(tmp_path):
    """Streamlit only adds the page folder to sys.path. Launched from the parent
    folder, 'neuroroute' would otherwise resolve to the repo directory itself
    (found in the browser check). Reproduce that: run from the repo's parent with
    only the dashboard folder on the path and no PYTHONPATH."""
    import os
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import demo; "
            "print(demo.run_demo(demo.EXAMPLES[0].question).answer)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code, str(ROOT / "dashboard")], cwd=ROOT.parent,
                         capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "Leonardo da Vinci painted the Mona Lisa."


def test_canned_replies_are_off_by_default_so_the_benchmark_is_unchanged():
    from neuroroute.config import Settings
    p = OfflineFixtureProvider(Settings(groq_api_key="x"))
    assert p.canned == {}


# ---- page (AppTest): twelve offline scenarios on the pathway renderer -----------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
import scenarios  # noqa: E402  (the same module object the page imports)
from strip_helpers import components, html_text, metric_strip  # noqa: E402

KEYS = list(scenarios.SCENARIOS)


@pytest.fixture
def counted(monkeypatch):
    """Count scenario pipeline runs (FIXTURE) and fail on any network use."""
    import httpx
    import streamlit as st
    st.cache_data.clear()
    counts = {"runs": 0}
    real = scenarios.run

    def run(sc):
        counts["runs"] += 1
        return real(sc)
    monkeypatch.setattr(scenarios, "run", run)

    def no_network(*a, **k):
        raise AssertionError("the Explore page must not use the network")
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    for k in ("GROQ_API_KEY", "NEUROROUTE_API_URL"):
        monkeypatch.delenv(k, raising=False)
    return counts


def page():
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    return at


def pick(at, key):
    at.pills(key="scenario").set_value(key).run()
    assert not at.exception
    return at


def graph(at):
    return next(c["data"]["graph"] for c in components(at) if c["data"]["view"] == "pathway")


def test_page_opens_on_the_first_scenario_with_an_honest_label(counted):
    at = page()
    t = html_text(at)
    assert "Offline fixture replay" in t and "scripted fixture data" in t
    g = graph(at)
    assert g["provenance"] == "offline_fixture" and g["provenance_label"] == "Offline fixture replay"
    assert [c["data"]["view"] for c in components(at)] == ["pathway", "evidence"]
    assert metric_strip(at)["Model calls (used / allowed)"].startswith("1 /")
    assert counted["runs"] == 1


def test_scenario_picker_lists_all_twelve_in_order(counted):
    at = page()
    p = at.pills(key="scenario")
    assert list(p.options) == [f"{i + 1}. {scenarios.SCENARIOS[k].title}" for i, k in enumerate(KEYS)]
    assert len(KEYS) == 12


@pytest.mark.parametrize("key", KEYS)
def test_every_scenario_renders_its_expected_pathway(counted, key):
    at = pick(page(), key)
    g = graph(at)
    executed = [n["type"] for n in g["nodes"] if n["seq"]]
    want = list(scenarios.SCENARIOS[key].expect)
    it = iter(executed)
    assert all(any(x == w for x in it) for w in want), (key, executed)  # expected types appear, in order
    assert scenarios.SCENARIOS[key].question in html_text(at)


def test_results_are_cached_so_reruns_and_revisits_run_nothing(counted):
    at = pick(page(), "escalation")
    n = counted["runs"]
    at.run()
    pick(at, "direct")
    pick(at, "escalation")
    assert n == 2 and counted["runs"] == n  # "direct" ran on page open; every revisit is served from the cache


def test_switching_scenario_replaces_the_old_result(counted):
    at = pick(page(), "escalation")
    assert "110873" in html_text(at)
    at = pick(at, "clarification")
    assert "110873" not in html_text(at)
    assert graph(at)["terminal"]["type"] == "clarification"
    assert len(components(at)) == 2


def test_fixture_metrics_are_labelled_as_local_only(counted):
    at = page()
    from strip_helpers import metric_notes
    assert "local execution only" in metric_notes(at)["Total time"]
    assert metric_notes(at)["Estimated cost"] == "fixture data"


def test_scenarios_use_production_tools_and_no_eval_data():
    from neuroroute import api
    assert scenarios.TOOLS is api.TOOLS
    for f in ("scenarios.py", "pages/1_Explore_a_route.py", "pathway_graph.py", "pathway_view.py"):
        src = (ROOT / "dashboard" / f).read_text(encoding="utf-8")
        for forbidden in ("data/eval", "heldout", "questions.jsonl", "score_eval", "private_raw"):
            assert forbidden not in src, (f, forbidden)


def test_main_benchmark_page_still_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "Benchmark_runs.py"), default_timeout=30).run()
    assert not at.exception and "No saved benchmark runs" in at.warning[0].value
