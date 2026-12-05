"""Offline "Explore a route" demo: the helper and the Streamlit page.

All model replies are FIXTURE data (neuroroute.fixtures.OfflineFixtureProvider);
estimation, routing, retrieval, the calculator, confidence check and escalation
are the production code."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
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


# ---- page (AppTest) ------------------------------------------------------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture
def counted(monkeypatch):
    """Count demo runs and scripted provider calls (both FIXTURE)."""
    counts = {"runs": 0, "model_calls": 0}
    real_run, real_make = demo.run_demo, demo.make_provider

    def run(query):
        counts["runs"] += 1
        return real_run(query)

    def make():
        p = real_make()
        original = p.complete

        def complete(*a, **k):
            counts["model_calls"] += 1
            return original(*a, **k)
        p.complete = complete
        return p
    monkeypatch.setattr(demo, "run_demo", run)
    monkeypatch.setattr(demo, "make_provider", make)
    return counts


def page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


def run_example(at, key):
    at.selectbox(key="example").select(EX[key].label).run()
    at.button[0].click().run()
    assert not at.exception
    return at


def text(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(s.value for s in at.success)


def test_opening_and_selecting_make_no_calls(counted):
    at = page()
    assert not at.exception and "Offline fixture" in at.warning[0].value
    assert "Press **Run example**" in at.info[0].value
    for e in demo.EXAMPLES:
        at.selectbox(key="example").select(e.label).run()
    assert counted == {"runs": 0, "model_calls": 0}


def test_one_click_runs_once_and_reruns_do_not_repeat(counted):
    at = run_example(page(), "escalation")
    assert counted == {"runs": 1, "model_calls": 2}  # small draft + medium regeneration
    at.run()  # plain rerun (e.g. any widget interaction)
    at.selectbox(key="example").select(EX["escalation"].label).run()
    assert counted == {"runs": 1, "model_calls": 2}


def test_changing_selection_hides_the_old_result(counted):
    at = run_example(page(), "escalation")
    assert "The answer is 110873." in at.success[0].value
    at.selectbox(key="example").select(EX["simple"].label).run()
    assert not at.success and "Press **Run example**" in at.info[0].value  # never relabelled
    assert counted["runs"] == 1


def test_page_simple_example():
    at = run_example(page(), "simple")
    assert at.success[0].value == "**Released answer:** Leonardo da Vinci painted the Mona Lisa."
    assert ("Model calls (used / allowed)", "1 / 2") in [(m.label, m.value) for m in at.metric]


def test_page_campus_example_shows_citation_and_calculation():
    at = run_example(page(), "campus")
    table = at.table[0].value
    assert list(table["step"]) == ["Retrieve handbook passage", "Run tool", "Model answer"]
    assert table["detail"].iloc[0] == "source housing.md#dorm-fees"
    assert table["detail"].iloc[1].startswith("$1,450 × 3 = $4,350")
    assert table["detail"].iloc[2].startswith("released answer:") and "housing.md#dorm-fees" in table["detail"].iloc[2]
    t = text(at)
    assert "matches the calculator result 4350" in t and "cites the retrieved source housing.md#dorm-fees" in t


def test_page_escalation_shows_rejected_draft_reason_next_tier_and_release():
    at = run_example(page(), "escalation")
    table = at.table[0].value
    assert list(table["tier or tool"]) == ["calculator", "small", "medium"]
    assert list(table["detail"])[1:] == ["rejected draft: The answer is 110874.", "released answer: The answer is 110873."]
    t = text(at)
    assert "**rejected, escalate**" in t and "**accepted**" in t
    assert "arithmetic mismatch: draft concludes 110874 but the calculator gave 110873" in t
    assert "*Why this call happened:* attempt 0 (small" in t
    metrics = dict((m.label, m.value) for m in at.metric)
    assert metrics["Model calls (used / allowed)"] == "2 / 2" and metrics["Escalations"] == "1"
    assert metrics["Estimated cost (fixture)"].startswith("$")


def test_main_benchmark_page_still_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30).run()
    assert not at.exception and "No saved benchmark runs" in at.warning[0].value
