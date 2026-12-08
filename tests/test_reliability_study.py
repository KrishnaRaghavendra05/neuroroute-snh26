"""Reliability study: integrity of the packaged v6 evidence, figures computed (not hardcoded) and reconciled with
the run's own metrics, the two studies kept apart, limitations shown, and the recorded traces opened read-only."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pathway_graph as pg  # noqa: E402
import v6_data  # noqa: E402
import v6_view  # noqa: E402

PKG = ROOT / "demo_data" / "benchmark_v6"
PAGE = str(ROOT / "dashboard" / "pages" / "4_Reliability_study.py")
PACKAGED = {"metrics.json", "tables/per_question.csv", "tables/paired_outcomes.csv", "tables/resources.csv",
            "traces/1_kp-e7.json", "traces/2_kp-u1.json", "traces/3_kp-c2.json", "traces/4_kp-f6.json",
            "traces/5_kp-f8.json"}


@pytest.fixture(scope="module")
def study():
    return v6_data.load()


# ---- the package ---------------------------------------------------------------------------------------------

def test_package_holds_exactly_the_minimum_public_files():
    files = {p.relative_to(PKG).as_posix() for p in PKG.rglob("*") if p.is_file()}
    assert files == PACKAGED | {"MANIFEST.json"}
    manifest = json.loads((PKG / "MANIFEST.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == PACKAGED
    for rel, meta in manifest["files"].items():
        assert hashlib.sha256((PKG / rel).read_bytes()).hexdigest() == meta["sha256"]
        assert meta["matches_evidence_manifest"] is True


def test_package_contains_no_private_material():
    bad = re.compile(r"[A-Za-z]:[\\/]|/Users/|/home/|onion|krishna|@gmail|gsk_|api[_-]?key|Bearer |private_raw|"
                     r"x-ratelimit|reasoning_text|\"reasoning\"\s*:\s*\"|review_key|sealed", re.I)
    for p in PKG.rglob("*"):
        if p.is_file():
            hit = bad.search(p.read_text(encoding="utf-8"))
            assert not hit, (p.name, hit.group(0))


@pytest.fixture
def copy_pkg(tmp_path):
    dst = tmp_path / "benchmark_v6"
    shutil.copytree(PKG, dst)
    return dst


def test_an_altered_file_is_refused(copy_pkg):
    p = copy_pkg / "tables" / "per_question.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("kp-e1,element reference,correct", "kp-e1,element reference,incorrect_release"),
                 encoding="utf-8")
    with pytest.raises(v6_data.V6Error, match="sha256"):
        v6_data.load(copy_pkg)


def test_a_missing_file_is_refused(copy_pkg):
    (copy_pkg / "tables" / "resources.csv").unlink()
    with pytest.raises(v6_data.V6Error, match="missing"):
        v6_data.load(copy_pkg)
    (copy_pkg / "MANIFEST.json").unlink()
    with pytest.raises(v6_data.V6Error):
        v6_data.traces(copy_pkg)


def test_figures_are_computed_from_the_table_and_mismatches_are_reported(copy_pkg):
    """Change one row (and re-sign it): the computed figure moves and the disagreement with metrics.json surfaces."""
    p = copy_pkg / "tables" / "per_question.csv"
    txt = p.read_text(encoding="utf-8")
    line = next(l for l in txt.splitlines() if l.startswith("kp-e1,"))
    cells = line.split(",")
    cells[7] = "1"  # reliable_calls 0 -> 1
    p.write_text(txt.replace(line, ",".join(cells)), encoding="utf-8")
    m = json.loads((copy_pkg / "MANIFEST.json").read_text(encoding="utf-8"))
    m["files"]["tables/per_question.csv"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (copy_pkg / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    s = v6_data.load(copy_pkg)
    assert s.arms["reliable"]["calls"] == 24 and s.arms["reliable"]["zero_call"] == 15
    assert any("model calls" in x for x in s.reconciles) and any("zero-call" in x for x in s.reconciles)


# ---- the figures ---------------------------------------------------------------------------------------------

def test_headline_figures(study):
    o, r = study.arms["optimized"], study.arms["reliable"]
    assert study.n == 31 and study.reconciles == []
    assert (r["correct_auto"]["n"], o["correct_auto"]["n"]) == (28, 26)
    assert (r["correct_reviewed"]["n"], o["correct_reviewed"]["n"]) == (29, 28)
    assert (r["factual_auto"]["n"], r["factual_auto"]["d"], o["factual_auto"]["n"]) == (23, 25, 24)
    assert (r["zero_call"], o["zero_call"], r["local_clarifications"]) == (16, 0, 4)
    assert (r["calls"], o["calls"]) == (23, 36)
    assert study.changes["output_tokens_pct"] == -37.0 and study.changes["cost_pct"] == -8.6
    assert (r["median_ms"], o["median_ms"]) == (12.0, 1313.8)
    assert (r["p95_ms"], o["p95_ms"]) == (3031.9, 2597.2)
    assert study.grader_misses == ["kp-f5"]


def test_p95_is_nearest_rank():
    assert v6_data.p95_nearest_rank(list(range(1, 21))) == 19
    assert v6_data.p95_nearest_rank([5.0]) == 5.0


def test_rendered_rows_carry_the_computed_values(study):
    h = v6_view.study2_rows(study)
    for v in ("28/31", "26/31", "29/31", "23/25", "24/25", "3,620", "2,279", "−37.0% for Reliable",
              "−8.6% for Reliable", "1,314 ms", "12 ms", "3,032 ms", "2,597 ms", "+16.7% for Reliable"):
        assert v in h, v
    # where Reliable is worse it is marked so, never as a gain
    assert re.search(r'nr-delta worse">−1 for Reliable', h) and re.search(r'nr-delta worse">\+16\.7% for Reliable', h)


def test_no_combined_denominators(study):
    h = v6_view.study2_rows(study) + v6_view.limitations(study, ["kp-f8"])
    assert not re.search(r"/\s*49\b|of 49\b|\b49 questions", h)


# ---- the page ------------------------------------------------------------------------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture
def offline(monkeypatch):
    import httpx
    import streamlit as st
    st.cache_data.clear()

    def no_network(*a, **k):
        raise AssertionError("the Reliability study page must not use the network")
    monkeypatch.setattr(httpx.Client, "send", no_network)
    for k in ("GROQ_API_KEY", "NEUROROUTE_API_URL"):
        monkeypatch.delenv(k, raising=False)


def page():
    at = AppTest.from_file(PAGE, default_timeout=90).run()
    assert not at.exception
    return at


def html(at):
    return " ".join(h.proto.body for h in at.get("html"))


def test_page_shows_two_separate_studies_and_the_limitations(offline):
    at = page()
    t = html(at)
    i1, i2 = t.index("Adaptive routing vs always-large"), t.index("Optimized vs Reliable profile")
    assert i1 < i2 and "18 development questions" in t[i1:i2] and "31 knowledge questions" in t[i2:]
    assert "Not statistically significant" in t and "McNemar" in t
    for needle in ("Small sample", "Not significant", "4 clarification questions were handled locally",
                   "median is shaped by deterministic completion", "p95 latency is higher for Reliable",
                   "One fewer correct factual answer", "kp-f8", "van Gogh", "U+202F",
                   "developer-assisted, not independent", "not the always-large baseline"):
        assert needle in t, needle
    assert "Recorded live execution" in t and "reconciled with the run" in t
    assert not at.warning and not at.error


def test_recorded_traces_open_in_the_pathway_view(offline):
    at = page()
    comps = [c for c in at.get("bidi_component")]
    assert [json.loads(c.proto.json)["view"] for c in comps] == ["pathway", "evidence"]
    g = json.loads(comps[0].proto.json)["graph"]
    assert g["provenance"] == "recorded_live" and g["compact"]
    at.pills(key="v6_trace").set_value("kp-f8").run()
    at.segmented_control(key="v6_arm").set_value("reliable").run()
    g = json.loads(at.get("bidi_component")[0].proto.json)["graph"]
    assert g["terminal"]["type"] == "withheld_answer"
    assert "Answer withheld" in html(at)
    at.segmented_control(key="v6_arm").set_value("optimized").run()
    g = json.loads(at.get("bidi_component")[0].proto.json)["graph"]
    assert g["terminal"]["type"] == "released_answer"
    assert not at.exception


@pytest.mark.parametrize("tid", ["kp-e7", "kp-u1", "kp-c2", "kp-f6", "kp-f8"])
def test_every_recorded_trace_builds_for_both_arms(tid):
    d = next(x for x in v6_data.traces() if x["id"] == tid)
    for arm in v6_data.ARMS:
        g = pg.build(pg.from_compact(d[arm], d["question"]), provenance="recorded_live")
        assert g["terminal"] and g["provenance_label"] == "Recorded live execution"
        assert all(n["seq"] is None for n in g["nodes"] if n["group"] == "model") == (d[arm]["calls"] == 0)


def test_unverifiable_evidence_shows_an_error_and_no_figures(offline, monkeypatch, tmp_path):
    monkeypatch.setattr(v6_data, "PACKAGE", tmp_path / "nothing")
    at = AppTest.from_file(PAGE, default_timeout=90).run()
    assert at.error and "could not be verified" in at.error[0].value
    assert "28/31" not in html(at) and not at.get("bidi_component")


def test_nav_lists_the_page_and_policy_progression_still_opens(offline):
    import theme  # the study lives under Performance; its old URL stays an alias that highlights Performance
    assert ("Performance", "Performance", "performance") in theme.PAGES
    assert theme.ALIASES["reliability"] == "performance" and 'aria-current="page">Performance' in theme.nav_html("reliability")
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "3_Policy_progression.py"), default_timeout=90).run()
    assert not at.exception
