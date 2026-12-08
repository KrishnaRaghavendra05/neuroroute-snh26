"""Read-only benchmark dashboard: run loading and what a judge sees.

Fixture runs are written to temporary directories with the real benchmark
writer and an offline scripted provider (FIXTURE data, development rows only)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import benchmark_data as bd  # noqa: E402

_spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
bm = importlib.util.module_from_spec(_spec)
sys.modules["benchmark"] = bm
_spec.loader.exec_module(bm)

S = Settings(groq_api_key="fixture")
IDS = ["dev-multiplication-1", "dev-multiplication-2", "dev-dorm-fees-2"]


class Scripted:
    """FIXTURE provider keyed by (tier model, question phrase); never reads keys."""

    def __init__(self):
        small, medium, large = (S.tiers[t].model for t in ("small", "medium", "large"))
        self.replies = {
            (small, "2359 * 47"): ["The answer is 110874."], (medium, "2359 * 47"): ["The answer is 110873."],
            (large, "2359 * 47"): ["The answer is 110873."],
            (small, "608 * 125"): ["The answer is 76000."], (large, "608 * 125"): ["The answer is 76001."],
            (small, "double-room"): ["The total is $4,350 [housing.md#dorm-fees]."],
            (large, "double-room"): ["The total is $4,350 [housing.md#dorm-fees]."],
        }

    def complete(self, model, messages, *, max_tokens, temperature):
        q = messages[-1].content.split("\n", 1)[0]
        key = next(k for k in self.replies if k[0] == model and k[1] in q)
        return ProviderReply(self.replies[key].pop(0), 100, 10)


@pytest.fixture
def run_dir(tmp_path):
    rows = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
    gws = {arm: Gateway(Scripted(), S) for arm in bm.ARMS}
    results = bm.run_benchmark([rows[i] for i in IDS], gws, retriever=bm.LocalRetriever().retrieve)
    return bm.write_run(results, bm.build_meta("offline", "dev", [rows[i] for i in IDS], gws), tmp_path)


def rewrite(run_dir, mutate):
    lines = [json.loads(l) for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = mutate(lines)
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n", encoding="utf-8")


# ---- loading ------------------------------------------------------------------------------------

def test_valid_run_loads_as_pairs(run_dir):
    summary, pairs = bd.load_run(run_dir)
    assert list(pairs) == IDS and summary["run_id"] == run_dir.name
    for row_id, pair in pairs.items():
        assert set(pair) == {"adaptive", "always_large"}
        assert all(rec["row_id"] == row_id and rec["run_id"] == run_dir.name for rec in pair.values())
    assert pairs["dev-multiplication-1"]["adaptive"]["tiers"] == ["small", "medium"]


def test_incorrect_released_answer_is_preserved(run_dir):
    _, pairs = bd.load_run(run_dir)
    b = pairs["dev-multiplication-2"]["always_large"]
    assert (b["status"], b["released"], b["answer"]) == ("complete", True, "The answer is 76001.")
    assert (b["score"]["status"], b["score"]["correct"]) == ("incorrect", False)


def test_list_runs_newest_first_and_empty(tmp_path, run_dir):
    assert bd.list_runs(tmp_path / "missing") == []
    older = tmp_path / "20000101T000000Z-offline-dev-aaaaaa"
    older.mkdir()
    (older / "summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "not-a-run").mkdir()
    assert bd.list_runs(tmp_path) == [run_dir, older]


@pytest.mark.parametrize("damage, message", [
    (lambda d: (d / "results.jsonl").unlink(), "missing results.jsonl"),
    (lambda d: (d / "summary.json").write_text("{not json", encoding="utf-8"), "summary.json is not valid JSON"),
    (lambda d: (d / "results.jsonl").write_text("[]\n", encoding="utf-8"), "line 1 must be a JSON object"),
], ids=["missing-file", "malformed-summary", "non-object-line"])
def test_damaged_run_gives_readable_error(run_dir, damage, message):
    damage(run_dir)
    with pytest.raises(bd.RunError, match=message):
        bd.load_run(run_dir)


def test_missing_partner_named(run_dir):
    rewrite(run_dir, lambda ls: [l for l in ls if not (l["row_id"] == "dev-dorm-fees-2" and l["arm"] == "always_large")])
    with pytest.raises(bd.RunError, match="dev-dorm-fees-2 has no always_large record"):
        bd.load_run(run_dir)


def test_duplicate_arm_rejected(run_dir):
    rewrite(run_dir, lambda ls: ls + [next(l for l in ls if l["arm"] == "adaptive")])
    with pytest.raises(bd.RunError, match="duplicate adaptive record for dev-multiplication-1"):
        bd.load_run(run_dir)


def test_record_from_another_run_rejected(run_dir):
    rewrite(run_dir, lambda ls: [{**ls[0], "run_id": "someone-else"}] + ls[1:])
    with pytest.raises(bd.RunError, match="belongs to run 'someone-else'"):
        bd.load_run(run_dir)


def test_question_text_only_when_dataset_matches(run_dir):
    summary, _ = bd.load_run(run_dir)
    assert "2359 * 47" in bd.question_texts(summary)["dev-multiplication-1"]
    assert bd.question_texts({**summary, "dataset_sha256": "0" * 64}) == {}


def test_cost_formatting_keeps_small_amounts():
    assert bd.fmt_cost(0.00008745) == "$0.00008745" and bd.fmt_cost(0) == "$0"
    assert bd.fmt_cost("unavailable") == "unavailable"


# ---- the Streamlit app (AppTest) ------------------------------------------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def app(runs_dir, monkeypatch):
    monkeypatch.setenv("NEUROROUTE_RUNS_DIR", str(runs_dir))
    return AppTest.from_file(str(ROOT / "dashboard" / "pages" / "Benchmark_runs.py"), default_timeout=30).run()


def test_app_shows_fixture_run_and_reconciles_totals(run_dir, monkeypatch):
    at = app(run_dir.parent, monkeypatch)
    assert not at.exception
    assert any("Offline fixture" in w.value for w in at.warning)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    lines = [json.loads(l) for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    shown = at.table[0].value
    for arm, label in (("adaptive", "Adaptive NeuroRoute"), ("always_large", "Always-large (matched tools)")):
        rs = [l for l in lines if l["arm"] == arm]
        n = len(IDS)
        assert shown.loc["Correct (of all questions)", label] == f"{sum(l['score']['correct'] for l in rs)} / {n}"
        assert shown.loc["Answered (of all questions)", label] == f"{summary['arms'][arm]['answered']} / {n}"
        assert shown.loc["Model calls", label] == str(sum(l["model_calls"] for l in rs))
        assert shown.loc["Escalations", label] == str(sum(l["escalations"] for l in rs))
        assert shown.loc["Estimated total cost (USD)", label] == bd.fmt_cost(summary["arms"][arm]["cost_usd"])
    assert shown.loc["Model calls", "Adaptive NeuroRoute"] == "4" and shown.loc["Model calls", "Always-large (matched tools)"] == "3"


def test_app_question_selector_shows_the_matching_pair(run_dir, monkeypatch):
    at = app(run_dir.parent, monkeypatch)
    assert at.selectbox(key="question").value == "dev-multiplication-1"
    assert [c.value for c in at.code] == ["The answer is 110873.", "The answer is 110873."]
    at.selectbox(key="question").select("dev-multiplication-2").run()
    assert [c.value for c in at.code] == ["The answer is 76000.", "The answer is 76001."]
    md = " ".join(m.value for m in at.markdown)
    assert "✅ Correct" in md and "❌ Incorrect" in md  # baseline released (Yes) but wrong
    assert md.count("**Released:** Yes") == 2


def test_app_withheld_answer_shows_no_answer_released(run_dir, monkeypatch):
    rewrite(run_dir, lambda ls: [{**l, "released": False, "answer": None, "status": "budget_exhausted",
                                  "score": {**l["score"], "status": "unanswered", "correct": False}}
                                 if l["arm"] == "adaptive" and l["row_id"] == "dev-multiplication-1" else l for l in ls])
    at = app(run_dir.parent, monkeypatch)
    assert [i.value for i in at.info] == ["No answer released"]
    assert [c.value for c in at.code] == ["The answer is 110873."]  # only the baseline released


SAMPLE_IDS = ["dev-multiplication-1", "dev-dorm-fees-2", "dev-refunds-5", "dev-capitals-1", "dev-library-hours-1"]


@pytest.fixture
def sample_run(tmp_path):
    """The documented five-question offline dev sample, written fresh (FIXTURE data)."""
    rows = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
    settings = Settings(groq_api_key="offline-fixture")
    gws = {arm: Gateway(bm.OfflineFixtureProvider(settings), settings) for arm in bm.ARMS}
    chosen = bm.select_rows(list(rows.values()), "dev", ids=SAMPLE_IDS)
    results = bm.run_benchmark(chosen, gws, retriever=bm.LocalRetriever().retrieve)
    return bm.write_run(results, bm.build_meta("offline", "dev", chosen, gws), tmp_path / "runs")


def chart_counts(at):
    import pyarrow as pa
    charts = at.get("vega_lite_chart")
    assert len(charts) == 1
    df = pa.ipc.open_stream(charts[0].proto.datasets[0].data.data).read_all().to_pandas()
    return dict(zip(df.iloc[:, 0], df["questions"]))


def edit_summary(run_dir, mutate):
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    mutate(s)
    (run_dir / "summary.json").write_text(json.dumps(s), encoding="utf-8")


def test_app_intact_sample_chart_shows_recorded_counts(sample_run, monkeypatch):
    at = app(sample_run.parent, monkeypatch)
    assert not at.exception and not at.error
    assert chart_counts(at) == {"Both right": 2, "Only adaptive": 0, "Only always-large": 0, "Both missed": 3}
    recorded = json.loads((sample_run / "summary.json").read_text(encoding="utf-8"))["paired"]
    assert list(chart_counts(at).values()) == [recorded[b] for b in bd.PAIRED]


@pytest.mark.parametrize("damage, message", [
    (lambda d: (d / "summary.json").unlink(), "is incomplete: missing summary.json"),
    (lambda d: (d / "results.jsonl").unlink(), "is incomplete: missing results.jsonl"),
    (lambda d: edit_summary(d, lambda s: s.pop("run_id")), "summary.json has a missing or blank run_id"),
    (lambda d: edit_summary(d, lambda s: s.update(run_id="  ")), "summary.json has a missing or blank run_id"),
    (lambda d: edit_summary(d, lambda s: s.pop("paired")), "no paired counts (field 'paired')"),
    (lambda d: edit_summary(d, lambda s: s["paired"].pop("neither")), "paired.neither is missing or not a count"),
    (lambda d: edit_summary(d, lambda s: s["paired"].update(adaptive_only=None)), "paired.adaptive_only is missing"),
], ids=["no-summary", "no-results", "no-run_id", "blank-run_id", "no-paired", "no-bucket", "null-bucket"])
def test_app_damaged_sample_shows_readable_error_and_no_chart(sample_run, monkeypatch, damage, message):
    damage(sample_run)
    at = app(sample_run.parent, monkeypatch)
    assert not at.exception  # no uncaught Streamlit exception
    assert len(at.error) == 1 and message in at.error[0].value and sample_run.name in at.error[0].value
    assert at.get("vega_lite_chart") == [] and not at.header  # nothing rendered for the broken run


def test_recorded_zero_counts_are_valid(sample_run):
    summary, _ = bd.load_run(sample_run)
    assert summary["paired"]["adaptive_only"] == 0 and summary["paired"]["baseline_only"] == 0


def test_run_with_only_results_is_still_listed(tmp_path):
    d = tmp_path / "20260101T000000Z-offline-dev-abcdef"
    d.mkdir()
    (d / "results.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "unrelated").mkdir()
    assert bd.list_runs(tmp_path) == [d]


def test_app_empty_runs_dir_shows_sample_command(tmp_path, monkeypatch):
    at = app(tmp_path, monkeypatch)
    assert not at.exception and "No saved benchmark runs" in at.warning[0].value
    assert at.code[0].value == bd.SAMPLE_COMMAND


def test_app_incomplete_run_shows_clear_error(run_dir, monkeypatch):
    rewrite(run_dir, lambda ls: [l for l in ls if not (l["row_id"] == "dev-dorm-fees-2" and l["arm"] == "adaptive")])
    at = app(run_dir.parent, monkeypatch)
    assert not at.exception
    assert "dev-dorm-fees-2 has no adaptive record" in at.error[0].value


def test_dashboard_never_imports_inference_code():
    for name in ("app.py", "run_browser.py", "benchmark_data.py"):
        src = (ROOT / "dashboard" / name).read_text(encoding="utf-8")
        imports = [l.strip() for l in src.splitlines() if l.strip().startswith(("import ", "from "))]
        assert not [l for l in imports if "neuroroute" in l or "benchmark " in l or "score_eval" in l], imports
        assert "Gateway(" not in src and "default_gateway" not in src
