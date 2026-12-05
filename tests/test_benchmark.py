"""Paired benchmark runner: hand-checkable offline fixture (development rows only).

The scripted provider answers by (model, question text) with literal fixture
replies; it never reads the dataset, keys, aliases or checks."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from neuroroute.config import Settings, TierSpec
from neuroroute.models.gateway import Gateway, ProviderReply

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
bm = importlib.util.module_from_spec(_spec)
sys.modules["benchmark"] = bm
_spec.loader.exec_module(bm)

# Simple prices (USD per 1M tokens) so costs are hand-checkable: one call = 110 tokens.
S = Settings(groq_api_key="fixture", tiers={"small": TierSpec("s-model", 1.0, 1.0),
                                             "medium": TierSpec("m-model", 2.0, 2.0),
                                             "large": TierSpec("l-model", 3.0, 3.0)})
ROWS = {r["id"]: r for r in bm.dataset.load_jsonl(bm.dataset.DATA)}
FIXTURE_IDS = ["dev-multiplication-2", "dev-multiplication-1", "dev-calendar-1", "dev-dorm-fees-2"]


class Scripted:
    """FIXTURE provider: replies keyed by (model id, a phrase of the question). Each call
    pops the next reply; an Exception reply is raised. 100 input / 10 output tokens."""

    REPLIES = {
        # 1. correct first adaptive draft
        ("s-model", "608 * 125"): ["The answer is 76000."],
        ("l-model", "608 * 125"): ["76000"],
        # 2. wrong small draft, corrected by medium after escalation
        ("s-model", "2359 * 47"): ["The answer is 110874."],
        ("m-model", "2359 * 47"): ["The answer is 110873."],
        ("l-model", "2359 * 47"): ["110873"],
        # 3. provider failure on the adaptive primary
        ("s-model", "February 2024"): [ConnectionError("fixture outage")],
        ("l-model", "February 2024"): ["29 days"],
        # 4. retrieval + calculator; adaptive stays wrong and is withheld by budget
        ("s-model", "double-room"): ["The total is $4,530 [housing.md#dorm-fees]."],
        ("m-model", "double-room"): ["The total is $4,530 [housing.md#dorm-fees]."],
        ("l-model", "double-room"): ["The total is $4,350 [housing.md#dorm-fees]."],
    }

    def __init__(self):
        self.replies = {k: list(v) for k, v in self.REPLIES.items()}
        self.calls = []  # (model, system, user prompt)

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, messages[0].content, messages[-1].content))
        q = messages[-1].content.split("\n", 1)[0]
        key = next(k for k in self.replies if k[0] == model and k[1] in q)
        r = self.replies[key].pop(0)
        if isinstance(r, Exception):
            raise r
        return ProviderReply(r, 100, 10)


def run(rows=FIXTURE_IDS):
    provs = {arm: Scripted() for arm in bm.ARMS}
    gws = {arm: Gateway(provs[arm], S) for arm in bm.ARMS}
    results = bm.run_benchmark([ROWS[i] for i in rows], gws, retriever=bm.LocalRetriever().retrieve)
    return results, provs


def by(results, arm, row_id):
    return next(r for r in results if r["arm"] == arm and r["row_id"] == row_id)


# ---- per-row outcomes ---------------------------------------------------------------------------

def test_hand_checkable_rows():
    results, provs = run()
    a = lambda i: by(results, "adaptive", i)  # noqa: E731
    b = lambda i: by(results, "always_large", i)  # noqa: E731
    # 1. correct in one call
    assert (a("dev-multiplication-2")["status"], a("dev-multiplication-2")["model_calls"]) == ("complete", 1)
    assert a("dev-multiplication-2")["score"]["correct"]
    # 2. corrected after escalation: both calls counted
    r = a("dev-multiplication-1")
    assert (r["status"], r["model_calls"], r["escalations"], r["tiers"]) == ("complete", 2, 1, ["small", "medium"])
    assert r["answer"] == "The answer is 110873." and r["score"]["correct"]
    # 3. provider failure: unanswered, kept
    r = a("dev-calendar-1")
    assert (r["status"], r["stop_code"], r["released"], r["model_calls"]) == ("failed", "step_failed", False, 1)
    assert r["score"]["status"] == "unanswered" and r["output_tokens_charged"] == 128  # reservation, not usage
    assert r["output_tokens"] == 0
    # 4. withheld after a blocked regeneration
    r = a("dev-dorm-fees-2")
    assert (r["status"], r["released"], r["model_calls"], r["escalations"]) == ("budget_exhausted", False, 2, 1)
    assert r["answer"] is None and r["score"]["status"] == "unanswered"
    # baseline: every row correct, exactly one large call each
    for i in FIXTURE_IDS:
        assert (b(i)["model_calls"], b(i)["tiers"], b(i)["models"]) == (1, ["large"], ["l-model"])
        assert b(i)["status"] == "complete" and b(i)["score"]["correct"]
    assert [c[0] for c in provs["always_large"].calls] == ["l-model"] * 4


def test_summary_metrics_match_hand_calculation():
    results, _ = run()
    s = bm.summarize(results)
    a, b = s["arms"]["adaptive"], s["arms"]["always_large"]
    # adaptive: rows 1-2 correct; 3 failed, 4 withheld stay in the denominator
    assert (a["questions"], a["correct"], a["answered"]) == (4, 2, 2)
    assert (a["accuracy"], a["coverage"], a["accuracy_when_answered"], a["ambiguous"]) == (0.5, 0.5, 1.0, 0)
    assert (a["model_calls"], a["escalations"]) == (1 + 2 + 1 + 2, 2)
    assert (a["input_tokens"], a["output_tokens"]) == (5 * 100, 5 * 10)        # the failed call reported none
    assert a["output_tokens_charged"] == 5 * 10 + 128                           # plus the failed call's reservation
    # The failed priced call reported no usage, so its cost is unknown: the total is
    # incomplete and the known-cost subtotal holds the 3 small + 2 medium successes.
    assert a["cost_usd"] is None
    assert a["priced_cost_usd"] == pytest.approx((3 * 110 * 1.0 + 2 * 110 * 2.0) / 1e6)
    assert (a["usage_unavailable_models"], a["unpriced_models"]) == (["s-model"], [])
    assert a["statuses"] == {"complete": 2, "failed": 1, "budget_exhausted": 1}
    # baseline: 4 single large calls, all correct
    assert (b["accuracy"], b["coverage"], b["accuracy_when_answered"]) == (1.0, 1.0, 1.0)
    assert (b["model_calls"], b["input_tokens"], b["output_tokens"], b["output_tokens_charged"]) == (4, 400, 40, 40)
    assert b["cost_usd"] == pytest.approx(4 * 110 * 3.0 / 1e6)
    assert s["paired"] == {"both_correct": 2, "adaptive_only": 0, "baseline_only": 2, "neither": 0}


def test_both_arms_receive_the_same_passage_and_tool_result():
    results, provs = run(["dev-dorm-fees-2"])
    adaptive_primary = next(c for c in provs["adaptive"].calls if c[0] == "s-model")
    baseline = provs["always_large"].calls[0]
    assert adaptive_primary[1:] == baseline[1:]  # identical system instructions and evidence prompt
    assert "[Source: housing.md#dorm-fees]" in baseline[2] and "$1,450 × 3 = $4,350" in baseline[2]


def test_only_the_question_reaches_inference():
    results, provs = run()
    for prov in provs.values():
        for _, _, prompt in prov.calls:
            assert "dev-" not in prompt and "difficulty" not in prompt and '"check"' not in prompt
    for i in FIXTURE_IDS:
        assert all(c[2].startswith(f"Question: {ROWS[i]['question']}") for c in provs["always_large"].calls
                   if ROWS[i]["question"] in c[2])


# ---- the baseline is a genuine single attempt ----------------------------------------------------

class Fixed:
    """FIXTURE provider: one fixed reply for every call; records calls."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append((model, messages[0].content, messages[-1].content, max_tokens))
        if isinstance(self.reply, Exception):
            raise self.reply
        return ProviderReply(self.reply, 100, 10)


@pytest.fixture
def no_checks(monkeypatch):
    """Any confidence, verification or escalation call fails the test."""
    from neuroroute import confidence, executor

    def forbidden(name):
        def boom(*a, **k):
            raise AssertionError(f"baseline called {name}")
        return boom
    for name in ("assess", "score", "choose_verifier", "verifier_messages", "parse_verdict"):
        monkeypatch.setattr(confidence, name, forbidden(f"confidence.{name}"))
    monkeypatch.setattr(executor, "escalation_tier", forbidden("executor.escalation_tier"))


@pytest.mark.parametrize("question", ["What is 608 * 125?", ROWS["dev-dorm-fees-2"]["question"]],
                         ids=["arithmetic", "retrieval"])
def test_baseline_single_attempt_releases_wrong_answer_without_checks(no_checks, question):
    prov = Fixed("The answer is 42.")
    out = bm.run_arm("always_large", Gateway(prov, S), question, retriever=bm.LocalRetriever().retrieve,
                     tools=bm.TOOLS)
    assert [c[0] for c in prov.calls] == ["l-model"] and prov.calls[0][3] == 512  # one large call, 512 cap
    assert (out.status, out.stop_code, out.released, out.answer) == ("complete", "released_unchecked", True,
                                                                     "The answer is 42.")
    assert out.stop_reason is None  # agrees with "complete": no rejection carried over
    assert (out.model_calls, out.escalations, out.tiers) == (1, 0, ["large"])


@pytest.mark.parametrize("question", ["What is 608 * 125?", ROWS["dev-dorm-fees-2"]["question"]],
                         ids=["arithmetic", "retrieval"])
def test_primary_prompts_match_between_arms(question):
    adaptive, baseline = Fixed("The answer is 42."), Fixed("The answer is 42.")
    retr = bm.LocalRetriever().retrieve
    bm.run_arm("adaptive", Gateway(adaptive, S), question, retriever=retr, tools=bm.TOOLS)
    bm.run_arm("always_large", Gateway(baseline, S), question, retriever=retr, tools=bm.TOOLS)
    assert adaptive.calls[0][1:3] == baseline.calls[0][1:3]  # same system instructions and evidence
    assert len(adaptive.calls) == 2 and len(baseline.calls) == 1  # adaptive escalates; baseline never does


def test_scored_wrong_release_and_visible_model_failure(no_checks):
    row = ROWS["dev-multiplication-2"]
    out = bm.run_arm("always_large", Gateway(Fixed("The answer is 42."), S), row["question"],
                     retriever=bm.LocalRetriever().retrieve, tools=bm.TOOLS)
    s = bm.score_eval.score_answer(row, answer=out.answer, released=out.released)
    assert (s.answered, s.correct, s.status) == (True, False, "incorrect")
    failed = bm.run_arm("always_large", Gateway(Fixed(ConnectionError("fixture outage")), S), row["question"],
                        retriever=bm.LocalRetriever().retrieve, tools=bm.TOOLS)
    assert (failed.status, failed.stop_code, failed.released, failed.model_calls) == ("failed", "step_failed", False, 1)
    assert failed.stop_reason.startswith("model step failed:") and "fixture outage" in failed.stop_reason


def test_execute_unchecked_rejects_verify_plans():
    from neuroroute.executor import InvalidPlanError, execute_unchecked
    from neuroroute.schemas import Plan, PlanStep
    with pytest.raises(InvalidPlanError):
        execute_unchecked(Gateway(Fixed("x"), S), "q", Plan(steps=[PlanStep(kind="model", tier="large"),
                                                                    PlanStep(kind="verify")]))


# ---- failures stay visible --------------------------------------------------------------------------

def test_preprocessing_failure_is_a_row_in_both_arms():
    def broken(query):
        raise LookupError("fixture corpus offline")
    gws = {arm: Gateway(Scripted(), S) for arm in bm.ARMS}
    results = bm.run_benchmark([ROWS["dev-dorm-fees-2"]], gws, retriever=broken)
    for r in results:
        assert (r["status"], r["released"], r["model_calls"]) == ("failed", False, 0)
        assert "fixture corpus offline" in r["stop_reason"] and r["score"]["status"] == "unanswered"


def test_pipeline_exception_is_recorded_not_raised(monkeypatch):
    monkeypatch.setattr(bm, "estimate", lambda q: (_ for _ in ()).throw(RuntimeError("fixture estimator bug")))
    results, _ = run(["dev-multiplication-2"])
    for r in results:
        assert (r["status"], r["stop_code"], r["model_calls"]) == ("error", "pipeline_error", 0)
        assert "fixture estimator bug" in r["error"] and not r["score"]["correct"]


def test_latency_excludes_scoring(monkeypatch):
    real = bm.score_eval.score_answer

    def slow(*a, **k):
        time.sleep(0.2)
        return real(*a, **k)
    monkeypatch.setattr(bm.score_eval, "score_answer", slow)
    results, _ = run(["dev-multiplication-2"])
    assert all(0 < r["latency_ms"] < 200 for r in results)


def test_unavailable_rates():
    s = bm.summarize([])
    assert s["arms"]["adaptive"]["accuracy"] == "unavailable"
    assert s["arms"]["adaptive"]["latency_ms_mean"] == "unavailable"
    results, _ = run(["dev-calendar-1"])  # adaptive fails: nothing answered
    a = bm.summarize(results)["arms"]["adaptive"]
    assert (a["accuracy"], a["coverage"], a["accuracy_when_answered"]) == (0.0, 0.0, "unavailable")


# ---- artifacts ------------------------------------------------------------------------------------

def test_two_runs_write_separate_consistent_artifacts(tmp_path):
    dirs = []
    for _ in range(2):
        results, _ = run()
        meta = bm.build_meta("offline", "dev", [ROWS[i] for i in FIXTURE_IDS],
                             {arm: Gateway(Scripted(), S) for arm in bm.ARMS})
        dirs.append(bm.write_run(results, meta, tmp_path))
    assert dirs[0] != dirs[1] and all(d.parent == tmp_path for d in dirs)
    for d in dirs:
        lines = [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert len(lines) == len(FIXTURE_IDS) * 2 and all(l["run_id"] == d.name for l in lines)
        assert summary["selected_ids"] == FIXTURE_IDS and summary["fixture"] is True
        for arm in bm.ARMS:
            rs = [l for l in lines if l["arm"] == arm]
            got = summary["arms"][arm]
            assert got["model_calls"] == sum(l["model_calls"] for l in rs)
            assert got["correct"] == sum(l["score"]["correct"] for l in rs)
            assert got["priced_cost_usd"] == pytest.approx(sum(l["priced_cost_usd"] for l in rs))
            if any(l["cost_usd"] is None for l in rs):
                assert got["cost_usd"] is None  # one unknown call makes the arm total unknown
            else:
                assert got["cost_usd"] == pytest.approx(sum(l["cost_usd"] for l in rs))
        for k in ("code_revision", "code_dirty", "dataset_commit", "dataset_sha256", "models", "generation"):
            assert k in summary
        assert summary["generation"]["baseline"] == {"tier": "large", "max_model_calls": 1, "max_tokens": 512}


@pytest.mark.parametrize("limit", [0, -1, -60, True, 2.0, "3"])
def test_select_rows_rejects_non_positive_or_non_integer_limits(limit):
    rows = bm.dataset.load_jsonl(bm.dataset.DATA)
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        bm.select_rows(rows, "dev", limit)


def test_select_rows_limit_omitted_or_positive():
    rows = bm.dataset.load_jsonl(bm.dataset.DATA)
    assert len(bm.select_rows(rows, "dev")) == 60 and len(bm.select_rows(rows, "dev", None)) == 60
    assert [len(bm.select_rows(rows, "dev", n)) for n in (1, 2, 60, 500)] == [1, 2, 60, 60]


@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5"])
def test_cli_rejects_bad_limit_before_any_work(tmp_path, capsys, monkeypatch, value):
    touched = []
    monkeypatch.setattr(bm, "OfflineFixtureProvider", lambda *a, **k: touched.append("provider"))
    monkeypatch.setattr(bm, "Gateway", lambda *a, **k: touched.append("gateway"))
    monkeypatch.setattr(bm, "LocalRetriever", lambda *a, **k: touched.append("retriever"))
    monkeypatch.setattr(bm, "run_benchmark", lambda *a, **k: touched.append("inference"))
    with pytest.raises(SystemExit) as exc:
        bm.main(["--limit", value, "--runs-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert "must be a positive integer" in capsys.readouterr().err
    assert touched == [] and list(tmp_path.iterdir()) == []  # no gateway, calls or artifacts


def test_deterministic_selection():
    rows = bm.dataset.load_jsonl(bm.dataset.DATA)
    first = bm.select_rows(rows, "dev", 5)
    assert [r["id"] for r in first] == [r["id"] for r in rows if r["split"] == "dev"][:5]
    assert bm.select_rows(rows, "dev", 5) == first
    with pytest.raises(ValueError):
        bm.select_rows(rows, "dev", ids=["ho-elements-1"])


# ---- CLI ------------------------------------------------------------------------------------------

def test_cli_offline_default_and_guards(tmp_path, capsys):
    assert bm.main(["--limit", "3", "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OFFLINE FIXTURE RUN" in out and "3 dev rows x 2 arms" in out
    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.split("-")[1:3] == ["offline", "dev"]
    assert bm.main(["--split", "heldout", "--runs-dir", str(tmp_path)]) == 2
    assert bm.main(["--mode", "live", "--runs-dir", str(tmp_path)]) == 2
    assert len(list(tmp_path.iterdir())) == 1  # guarded runs wrote nothing


def test_offline_fixture_provider_never_reads_keys():
    # The fixture moved to neuroroute/fixtures.py (shared with the dashboard demo); the
    # benchmark uses that same class.
    from neuroroute import fixtures
    assert bm.OfflineFixtureProvider is fixtures.OfflineFixtureProvider
    src = (ROOT / "neuroroute" / "fixtures.py").read_text(encoding="utf-8")
    body = src[src.index("class OfflineFixtureProvider"):]
    for forbidden in ("dataset", "row[", "load_jsonl", "aliases", "confusers", '"check"', "questions.jsonl"):
        assert forbidden not in body
