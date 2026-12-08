"""The redesigned dashboard: four destinations, verified home highlights, the Performance sections, the offline
guided demo and How It Works. All offline: no API key, backend or network (Playground's health probe is stubbed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "dashboard"
sys.path.insert(0, str(D))


def html(at) -> str:
    return " ".join(h.proto.body for h in at.get("html"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for k in ("GROQ_API_KEY", "NEUROROUTE_API_URL"):
        monkeypatch.delenv(k, raising=False)
    import live_client
    monkeypatch.setattr(live_client, "health", lambda url=None, timeout=1.5: False)


def run(page: str, **params) -> AppTest:
    at = AppTest.from_file(str(D / page), default_timeout=120)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_four_destinations_and_old_urls_highlight_their_new_home():
    import theme
    assert [p[0] for p in theme.PAGES] == ["Home", "Playground", "Performance", "How It Works"]
    for old, new in (("policy", "Performance"), ("reliability", "Performance"), ("runs", "Performance"),
                     ("live", "Playground"), ("explore", "Playground"), ("tour", "Home")):
        assert f'aria-current="page">{new}<' in theme.nav_html(old)


def test_home_shows_the_three_verified_highlights_and_the_ways_in():
    text = html(run("app.py"))
    for s in ("28<em>/</em>31", "37<em>%</em>", ">16<", "31-question Reliability study", "Performance?section=reliability",
              'href="Playground"', 'href="Performance"', 'href="Guided_demo"',
              "An AI that decides how much thinking your question needs."):
        assert s in text, s


def test_playground_live_mode_says_when_the_backend_is_down_and_demo_mode_needs_none():
    at = run("pages/Playground.py")
    assert "Backend not running" in html(at) and at.text_area
    at = run("pages/Playground.py", mode="demo")
    assert "no backend or API key" in html(at) and "Offline fixture replay" in html(at)


def test_performance_leads_with_adaptive_vs_fixed_and_keeps_the_studies_apart():
    text = html(run("pages/Performance.py"))
    for s in ("<b>15/18</b> correct vs 14/18", "<b>0</b> wrong answers released vs 2", "3.3% lower",
              "39.6% higher", "Benchmark_runs"):
        assert s in text, s
    assert "31 knowledge questions" not in text  # the 31-question study is its own section
    rel = html(run("pages/Performance.py", section="reliability"))
    assert "31 knowledge questions" in rel and "15/18" not in rel
    run("pages/Performance.py", section="policy")


def test_guided_demo_walks_five_offline_steps_and_back():
    at = run("pages/Guided_demo.py")
    titles = []
    for _ in range(4):
        titles.append(html(at))
        at.button(key="tour_next").click().run()
        assert not at.exception
    final = html(at)
    assert "step 5 of 5" in final and "Try it yourself" in final and "Answer withheld" in final
    assert "step 1 of 5" in titles[0] and "Simulated model replies" in titles[0]
    assert all("tour_next" != b.key for b in at.button)  # no Next on the last step
    at.button(key="tour_prev").click().run()
    assert "step 4 of 5" in html(at)


def test_how_it_works_explains_six_stages_and_runs_every_example():
    at = run("pages/How_it_works.py")
    assert html(at).count('class="nr-flow-s"') == 6
    assert [e.label for e in at.expander] == ["How a model is chosen", "Token budgets", "Confidence and verification",
                                              "Cost tracking", "When NeuroRoute stops"]
    for k in ("arithmetic", "handbook", "vision", "audio", "crosscheck", "escalation"):
        at.pills(key="how_example").set_value(k).run()
        assert not at.exception, k


@pytest.mark.parametrize("page", ["pages/1_Explore_a_route.py", "pages/2_Live_Ask.py", "pages/3_Policy_progression.py",
                                  "pages/4_Reliability_study.py", "pages/Benchmark_runs.py"])
def test_old_urls_still_open(page):
    run(page)


def test_playground_offline_demo_shows_three_primary_metrics_and_collapses_the_rest():
    sys.path.insert(0, str(ROOT / "tests"))
    from strip_helpers import detailed_metrics, primary_metrics
    at = run("pages/Playground.py", mode="demo")
    assert list(primary_metrics(at)) == ["Total time", "Model calls (used / allowed)", "Estimated cost"]
    assert len(detailed_metrics(at)) == 7
