"""Policy progression page: the read-only comparison loader and what a judge sees.

Edge cases use SYNTHETIC experiment folders written to temporary directories (three
development rows, invented replies, costs and latencies). One test opens the page
against the real saved runs when they are present and checks it against their files."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import benchmark_data as bd  # noqa: E402
import progression_data as pdata  # noqa: E402

PAGE = str(ROOT / "dashboard" / "pages" / "3_Policy_progression.py")
SHA = hashlib.sha256(bd.DATASET.read_bytes()).hexdigest()
IDS = ["dev-sequences-1", "dev-budget-1", "dev-dorm-fees-2"]
S20, Q27, L120 = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
TIER = {S20: "small", Q27: "medium", L120: "large"}
EXP = dict(zip(("escalate", "samecap", "combined"), pdata.DEFAULT_EXPERIMENTS))


def rec(answer, released, recorded, calls, cost, latency, **extra):
    """calls: [(model, cap, finish)]; recorded: the verdict status saved by the (synthetic) run."""
    out = {"answer": answer if released else "", "released": released,
           "score": {"correct": recorded == "correct", "answered": released, "status": recorded,
                     "reason": f"recorded {recorded}", "extracted": None},
           "models": [m for m, _, _ in calls], "tiers": [TIER[m] for m, _, _ in calls],
           "caps": [c for _, c, _ in calls], "finish_reasons": [f for _, _, f in calls],
           "model_calls": len(calls), "escalations": max(len(calls) - 1, 0),
           "cost_usd": cost, "priced_cost_usd": cost, "unpriced_models": [], "usage_unavailable_models": [],
           "latency_ms": latency, "stop_code": "accepted" if released else "budget_exhausted",
           "stop_reason": None if released else "escalation blocked: model-call limit reached (2/2 calls used)",
           "error": None, "status": "complete" if released else "budget_exhausted"}
    out.update(extra)
    return out


LARGE_OK = lambda a, c, l: rec(a, True, "correct", [(L120, 512, "stop")], c, l)  # noqa: E731
SPEC = {
    "escalate": {
        "dev-sequences-1": {"adaptive": rec("", False, "unanswered", [(S20, 128, "length"), (Q27, 128, "length")], 0.0007, 800.0),
                            "always_large": rec("The 8th term is 255.", True, "incorrect", [(L120, 512, "length")], 0.0004, 1400.0)},
        "dev-budget-1": {"adaptive": rec("", False, "unanswered", [(Q27, 256, "length"), (L120, 256, "length")], 0.0015, 1500.0),
                         "always_large": rec("", False, "unanswered", [(L120, 512, "length")], 0.0004, 1900.0)},
        "dev-dorm-fees-2": {"adaptive": rec("The total is $4,350.", True, "correct", [(S20, 128, "stop")], 0.0001, 300.0),
                            "always_large": LARGE_OK("The total is $4,350.", 0.0002, 700.0)},
    },
    "samecap": {
        "dev-sequences-1": {"adaptive": rec("The 8th term is 383.", True, "incorrect",  # recorded wrong, rescores correct
                                            [(S20, 128, "length"), (S20, 512, "stop")], 0.0002, 1200.0),
                            "always_large": rec("The 8th term is 255.", True, "incorrect", [(L120, 512, "length")], 0.0004, 1500.0)},
        "dev-budget-1": {"adaptive": rec("", False, "unanswered", [(Q27, 256, "length"), (Q27, 512, "length")], 0.0035, 1600.0),
                         "always_large": rec("", False, "unanswered", [(L120, 512, "length")], 0.0004, 1500.0)},
        "dev-dorm-fees-2": {"adaptive": rec("The total is $4,350.", True, "correct", [(S20, 128, "length"), (S20, 512, "stop")], 0.0002, 800.0),
                            "always_large": LARGE_OK("The total is $4,350.", 0.0002, 500.0)},
    },
    "combined": {
        "dev-sequences-1": {"adaptive": rec("The 8th term is 383.", True, "correct", [(S20, 128, "length"), (S20, 512, "stop")], 0.0002, 1100.0,
                                            drafter_reason=None),
                            "always_large": rec("The 8th term is 255.", True, "incorrect", [(L120, 512, "length")], 0.0004, 1500.0,
                                                drafter_reason=None)},
        "dev-budget-1": {"adaptive": rec("", False, "unanswered", [(L120, 256, "length"), (L120, 512, "length")], 0.0007, 2700.0,
                                         drafter_reason="drafted on large (openai/gpt-oss-120b): cheaper worst case"),
                         "always_large": rec("", False, "unanswered", [(L120, 512, "length")], 0.0004, 1500.0, drafter_reason=None)},
        "dev-dorm-fees-2": {"adaptive": rec("The total is $4,350.", True, "correct", [(S20, 128, "stop"), (Q27, 128, "stop")], 0.0006, 600.0,
                                            drafter_reason=None),
                            "always_large": rec("The total is $4,350.", True, "correct", [(L120, 512, "stop")], 0.0002, 700.0,
                                                drafter_reason=None)},
    },
}
POLICY = {"escalate": ("escalate", None), "samecap": ("same_model_larger_cap", None),
          "combined": ("same_model_larger_cap", "price_dominant")}
CREATED = {"escalate": "2026-12-05T03:35:41+00:00", "samecap": "2026-12-05T04:10:08+00:00",
           "combined": "2026-12-05T08:41:51+00:00"}


def write_run(root: Path, key: str, spec: dict, summary_edit=None, slot: str | None = None, tag: str = "") -> Path:
    """Write the synthetic `key` run (its policy and records) into experiment folder `slot` (default: its own).
    tag makes the run ID distinct when the same run is written more than once."""
    run_id = CREATED[key][:19].replace("-", "").replace(":", "") + f"Z-live-dev-{key[:6]}{tag}"
    run = root / EXP[slot or key] / run_id
    run.mkdir(parents=True)
    lines = []
    for row in IDS:
        for arm in bd.ARMS:
            r = dict(spec[row][arm], run_id=run_id, row_id=row, arm=arm, split="dev")
            lines.append(json.dumps(r))
    trunc, drafter = POLICY[key]
    gen = {"adaptive_truncation_retry": {"policy": trunc, "retry_cap": 512, "setting": "NR_TRUNCATION_RETRY"}}
    if drafter:
        gen["adaptive_medium_drafter"] = {"policy": drafter, "setting": "NR_MEDIUM_DRAFTER"}
    summary = {"run_id": run_id, "created_utc": CREATED[key], "mode": "live", "fixture": False, "split": "dev",
               "dataset_sha256": SHA, "code_revision": "abc1234" + key, "code_dirty": False, "selected_ids": IDS,
               "generation": gen, "arms": {a: {} for a in bd.ARMS}, "paired": dict.fromkeys(bd.PAIRED, 0)}
    if summary_edit:
        summary_edit(summary)
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


@pytest.fixture
def root(tmp_path):
    for key in ("combined", "escalate", "samecap"):  # written out of order on purpose
        write_run(tmp_path, key, SPEC[key])
    return tmp_path


def run_dir(root, key):
    (d,) = (root / EXP[key]).iterdir()
    return d


# ---- loader --------------------------------------------------------------------------------------

def test_runs_load_in_chronological_order_with_policy_labels(root):
    prog = pdata.load_progression(root)
    assert [r.experiment for r in prog.runs] == list(pdata.DEFAULT_EXPERIMENTS)
    assert [r.label for r in prog.runs] == ["Escalate on cutoff", "Same-model retry",
                                            "Same-model retry + price-based drafter"]
    assert prog.ids == IDS and prog.one_per_family and all(r.adaptive_first for r in prog.runs)


def test_figures_are_computed_from_records(root):
    final = pdata.load_progression(root).runs[-1]
    a, b = pdata.arm_metrics(final, "adaptive"), pdata.arm_metrics(final, "always_large")
    assert (a["correct"], a["wrong_releases"], a["withheld"], a["model_calls"]) == (2, 0, 1, 6)
    assert (b["correct"], b["wrong_releases"], b["withheld"], b["model_calls"]) == (1, 1, 1, 3)
    assert a["cost_usd"] == pytest.approx(0.0015) and b["cost_usd"] == pytest.approx(0.001)
    assert a["latency_ms_median"] == 1100.0 and b["latency_ms_median"] == 1500.0
    c = pdata.compare(a, b)
    assert c["correct_diff"] == 1 and c["saving_fraction"] == pytest.approx(-0.5)
    assert pdata.paired(final) == {"both_correct": 1, "adaptive_only": 1, "baseline_only": 0, "neither": 1}


def test_recorded_verdict_kept_and_rescored_separately(root):
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    samecap = pdata.load_progression(root).runs[1]
    m = pdata.arm_metrics(samecap, "adaptive")
    assert (m["recorded_correct"], m["correct"]) == (1, 2)
    r = samecap.pairs["dev-sequences-1"]["adaptive"]
    assert r["score"]["status"] == "incorrect" and r["rescore"]["status"] == "correct"
    assert pdata.rescore_changes(samecap) == [("dev-sequences-1", "adaptive", "incorrect", "correct")]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files  # nothing rewritten


def test_mismatched_cohort_names_the_questions(tmp_path):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"])
    spec = {**SPEC["combined"]}
    write_run(tmp_path, "combined", spec, summary_edit=lambda s: s.update(selected_ids=IDS[:2]))
    # the combined run's records for dev-dorm-fees-2 are now unselected -> load_run already rejects them
    with pytest.raises(pdata.ProgressionError, match="dev-dorm-fees-2"):
        pdata.load_progression(tmp_path)


def test_cohort_mismatch_between_valid_runs(tmp_path, monkeypatch):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"])
    d = write_run(tmp_path, "combined", SPEC["combined"])
    lines = [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    for l in lines:
        if l["row_id"] == "dev-dorm-fees-2":
            l["row_id"] = "dev-capitals-4"
    (d / "results.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n", encoding="utf-8")
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    s["selected_ids"] = IDS[:2] + ["dev-capitals-4"]
    (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(pdata.ProgressionError, match=r"mismatched question sets.*dev-dorm-fees-2.*dev-capitals-4"):
        pdata.load_progression(tmp_path)


@pytest.mark.parametrize("damage, message", [
    (lambda d: (d / "results.jsonl").unlink(), "missing results.jsonl"),
    (lambda d: (d / "results.jsonl").write_text(
        (d / "results.jsonl").read_text(encoding="utf-8") * 2, encoding="utf-8"), "duplicate adaptive record"),
    (lambda d: (d.parent / "20261205T090000Z-live-dev-zzz").mkdir() or
     (d.parent / "20261205T090000Z-live-dev-zzz" / "summary.json").write_text("{}"), "holds 2 runs"),
])
def test_damaged_experiment_gives_named_error(root, damage, message):
    damage(run_dir(root, "samecap"))
    with pytest.raises(pdata.ProgressionError, match=message) as e:
        pdata.load_progression(root)
    assert EXP["samecap"] in str(e.value)


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.update(fixture=True), "not a live run"),
    (lambda s: s.update(mode="offline"), "not a live run"),
    (lambda s: s.update(split="heldout"), "not 'dev'"),
    (lambda s: s.update(dataset_sha256="0" * 64), "different evaluation datasets"),
])
def test_unfair_runs_rejected(tmp_path, edit, message):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"], summary_edit=edit)
    write_run(tmp_path, "combined", SPEC["combined"])
    with pytest.raises(pdata.ProgressionError, match=message):
        pdata.load_progression(tmp_path)


def test_local_dataset_must_match_before_rescoring(root, tmp_path):
    other = tmp_path / "questions.jsonl"
    other.write_bytes(bd.DATASET.read_bytes() + b"\n")
    with pytest.raises(pdata.ProgressionError, match="not the dataset the runs used"):
        pdata.load_progression(root, dataset=other)


def test_missing_experiment_folder_and_env_root(tmp_path, monkeypatch):
    with pytest.raises(pdata.ProgressionError, match="experiment folder not found"):
        pdata.load_progression(tmp_path)
    monkeypatch.setenv(pdata.EXPERIMENTS_ENV, str(tmp_path / "elsewhere"))
    assert pdata.experiments_root() == tmp_path / "elsewhere"
    monkeypatch.delenv(pdata.EXPERIMENTS_ENV)
    assert pdata.DEFAULT_EXPERIMENTS_ROOT == ROOT.parent / "neuroroute_eval_logs"
    monkeypatch.setattr(pdata, "DEFAULT_EXPERIMENTS_ROOT", tmp_path)  # a sibling folder exists
    assert pdata.experiments_source() == (tmp_path, "sibling")
    monkeypatch.setattr(pdata, "DEFAULT_EXPERIMENTS_ROOT", tmp_path / "absent")  # fresh checkout: no sibling
    assert pdata.experiments_source() == (ROOT / "demo_data" / "policy_progression", "packaged")


def test_incomplete_cost_keeps_subtotal_and_suppresses_saving(tmp_path):
    spec = json.loads(json.dumps(SPEC["combined"]))
    spec["dev-budget-1"]["adaptive"].update(cost_usd=None, priced_cost_usd=0.0002, usage_unavailable_models=[L120])
    for key in ("escalate", "samecap"):
        write_run(tmp_path, key, SPEC[key])
    write_run(tmp_path, "combined", spec)
    final = pdata.load_progression(tmp_path).runs[-1]
    a = pdata.arm_metrics(final, "adaptive")
    assert a["cost_complete"] is False and a["cost_usd"] is None
    assert a["known_cost_usd"] == pytest.approx(0.0010) and a["cost_gaps"] == [f"usage unavailable: {L120}"]
    c = pdata.compare(a, pdata.arm_metrics(final, "always_large"))
    assert c["cost_comparable"] is False and c["saving_fraction"] is None and c["cost_diff_usd"] is None


def test_attempts_distinguish_same_model_retry_from_escalation():
    retry = pdata.attempts(SPEC["combined"]["dev-sequences-1"]["adaptive"])
    esc = pdata.attempts(SPEC["combined"]["dev-dorm-fees-2"]["adaptive"])
    assert [a["kind"] for a in retry] == ["first call", "same-model retry (cap 128 → 512), after a cutoff"]
    assert [a["kind"] for a in esc] == ["first call", "escalation small → medium, after a completed draft was not accepted"]
    # both bump the same counter, which alone cannot tell them apart
    assert SPEC["combined"]["dev-sequences-1"]["adaptive"]["escalations"] == \
        SPEC["combined"]["dev-dorm-fees-2"]["adaptive"]["escalations"] == 1
    gap = pdata.attempts({"models": [S20], "tiers": ["small", "small"], "caps": [128, 512],
                          "finish_reasons": ["length"], "model_calls": 2})
    assert gap[1]["model"] is None and gap[1]["kind"].startswith("unavailable")


def test_progression_code_never_imports_inference_or_network():
    import ast
    import subprocess
    for path in (ROOT / "dashboard" / "progression_data.py", Path(PAGE)):
        src = path.read_text(encoding="utf-8")
        names = {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names} |                 {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
        assert not {m for m in names if m.split(".")[0] in ("neuroroute", "live_client", "requests", "httpx",
                                                             "benchmark", "fastapi", "groq")}, names
        assert "Gateway(" not in src
    # a fresh interpreter: loading the real comparison pulls in no inference or HTTP code
    code = ("import sys; sys.path.insert(0, 'dashboard'); import progression_data; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('neuroroute', 'httpx', 'requests', 'fastapi', 'groq')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    env = {k: v for k, v in __import__("os").environ.items() if "GROQ" not in k.upper()}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


# ---- run identity: each experiment slot must hold its own run with its recorded policy ------------------

def test_same_run_in_several_slots_is_rejected(tmp_path):
    for slot in EXP:  # the combined run, same run ID, copied into all three slots
        write_run(tmp_path, "combined", SPEC["combined"], slot=slot)
    with pytest.raises(pdata.ProgressionError, match="same run") as e:
        pdata.load_progression(tmp_path)
    msg = str(e.value)
    assert all(name in msg for name in pdata.DEFAULT_EXPERIMENTS) and "-live-dev-combin" in msg


def test_wrong_policy_in_a_slot_is_rejected_even_with_unique_run_ids(tmp_path):
    write_run(tmp_path, "samecap", SPEC["samecap"], slot="escalate", tag="x")  # distinct ID, wrong policy
    write_run(tmp_path, "samecap", SPEC["samecap"])
    write_run(tmp_path, "combined", SPEC["combined"])
    ids = [d.name for name in pdata.DEFAULT_EXPERIMENTS for d in (tmp_path / name).iterdir()]
    assert len(set(ids)) == 3
    with pytest.raises(pdata.ProgressionError, match=EXP["escalate"]) as e:
        pdata.load_progression(tmp_path)
    assert "same_model_larger_cap + medium" in str(e.value) and "escalate + medium" in str(e.value)


def test_combined_slot_without_drafter_policy_is_rejected(tmp_path):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"])
    write_run(tmp_path, "samecap", SPEC["combined"], slot="combined", tag="y")  # retry only, no drafter field
    with pytest.raises(pdata.ProgressionError, match=EXP["combined"]) as e:
        pdata.load_progression(tmp_path)
    assert "same_model_larger_cap + price_dominant" in str(e.value)


def test_runs_before_the_drafter_field_count_as_medium(root):
    s = json.loads((run_dir(root, "escalate") / "summary.json").read_text(encoding="utf-8"))
    assert "adaptive_medium_drafter" not in s["generation"]
    assert [(r.truncation_policy, r.drafter_policy) for r in pdata.load_progression(root).runs] == [
        ("escalate", "medium"), ("same_model_larger_cap", "medium"), ("same_model_larger_cap", "price_dominant")]


def test_malformed_drafter_record_is_rejected(tmp_path):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"])
    write_run(tmp_path, "combined", SPEC["combined"],
              summary_edit=lambda s: s["generation"].update(adaptive_medium_drafter={"setting": "NR_MEDIUM_DRAFTER"}))
    with pytest.raises(pdata.ProgressionError, match=f"{EXP['combined']}.*medium-drafter policy"):
        pdata.load_progression(tmp_path)


# ---- the page (AppTest) ----------------------------------------------------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def page(root, monkeypatch):
    monkeypatch.setenv(pdata.EXPERIMENTS_ENV, str(root))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("NEUROROUTE_API_URL", "http://127.0.0.1:9")  # nothing listens: no server is needed
    return AppTest.from_file(PAGE, default_timeout=30).run()


def test_page_main_table_and_same_run_comparison(root, monkeypatch):
    at = page(root, monkeypatch)
    assert not at.exception and not at.error
    main = at.table[0].value
    assert list(main.index) == ["1. Escalate on cutoff", "2. Same-model retry",
                                "3. Same-model retry + price-based drafter"]
    assert list(main["Correct (of 3)"]) == ["1", "2", "2"]
    assert list(main["Withheld"]) == ["2", "1", "1"]
    assert list(main["Est. total cost (USD)"]) == ["$0.00230000", "$0.00390000", "$0.00150000"]
    assert list(main["Median latency (ms)"]) == ["800.0", "1,200.0", "1,100.0"]
    assert "3 preregistered development questions, one per family" in at.info[0].value
    assert "separate live execution" in at.info[0].value
    assert at.radio(key="pp_policy").value.startswith("3.")
    tiles = {m.label: (m.value, m.delta) for m in at.metric}
    assert tiles["Correct (adaptive, of 3)"] == ("2", "+1 vs always-large (1)")
    assert tiles["Estimated cost (adaptive)"][0] == "$0.00150000" and "+50.0%" in tiles["Estimated cost (adaptive)"][1]


def test_page_shows_recorded_vs_rescored(root, monkeypatch):
    at = page(root, monkeypatch)
    warn = " ".join(w.value for w in at.warning)
    assert "recorded **1/3**, rescored **2/3**" in warn and "dev-sequences-1 recorded `incorrect`, now `correct`" in warn
    at.radio(key="pp_policy").set_value("2. Same-model retry").run()
    cmp = at.table[2].value
    assert cmp.loc["Correct (rescored)", "Adaptive NeuroRoute"] == "2 / 3"
    assert cmp.loc["Correct (verdicts recorded by the run)", "Adaptive NeuroRoute"] == "1 / 3"


def test_page_question_selection_and_featured_examples(root, monkeypatch):
    at = page(root, monkeypatch)
    at.button(key="pp_feat_dev-dorm-fees-2").click().run()
    assert at.selectbox(key="pp_question").value == "dev-dorm-fees-2"
    detail = at.table[-1].value
    assert detail.loc["Adaptive · 3. Same-model retry + price-based drafter", "Calls (tier cap → …)"] == \
        "small 128 → medium 128"
    assert detail.loc["Adaptive · 2. Same-model retry", "Calls (tier cap → …)"] == "small 128 → retry 512"
    md = " ".join(m.value for m in at.markdown)
    assert "escalation small → medium, after a completed draft was not accepted" in md
    at.selectbox(key="pp_question").set_value("dev-budget-1").run()
    detail = at.table[-1].value
    assert list(detail["Row cost (USD)"]) == ["$0.00150000", "$0.00350000", "$0.00070000", "$0.00040000"]
    caps = " ".join(c.value for c in at.caption)
    assert "Drafter reason: drafted on large (openai/gpt-oss-120b): cheaper worst case" in caps
    assert "per-attempt cost or latency" in caps


def test_page_mismatched_cohort_shows_error(tmp_path, monkeypatch):
    write_run(tmp_path, "escalate", SPEC["escalate"])
    write_run(tmp_path, "samecap", SPEC["samecap"], summary_edit=lambda s: s.update(dataset_sha256="1" * 64))
    write_run(tmp_path, "combined", SPEC["combined"])
    at = page(tmp_path, monkeypatch)
    assert not at.table
    assert "Cannot compare the saved runs" in at.error[0].value and "different evaluation datasets" in at.error[0].value


def assert_refused_before_any_claim(at, *needles):
    assert not at.exception
    assert len(at.error) == 1 and "Cannot compare the saved runs" in at.error[0].value
    assert all(n in at.error[0].value for n in needles), at.error[0].value
    assert not at.table and not at.button and not at.metric and not at.radio and not at.selectbox
    assert not any("separate live execution" in i.value for i in at.info)


def test_page_refuses_same_run_in_several_slots(tmp_path, monkeypatch):
    for slot in EXP:
        write_run(tmp_path, "combined", SPEC["combined"], slot=slot)
    assert_refused_before_any_claim(page(tmp_path, monkeypatch), "same run", *pdata.DEFAULT_EXPERIMENTS)


def test_page_refuses_wrong_policy_with_unique_run_ids(tmp_path, monkeypatch):
    write_run(tmp_path, "samecap", SPEC["samecap"], slot="escalate", tag="x")
    write_run(tmp_path, "samecap", SPEC["samecap"])
    write_run(tmp_path, "combined", SPEC["combined"])
    assert_refused_before_any_claim(page(tmp_path, monkeypatch), EXP["escalate"], "escalate + medium")


def test_page_incomplete_cost_shows_subtotal_no_saving(tmp_path, monkeypatch):
    spec = json.loads(json.dumps(SPEC["combined"]))
    spec["dev-budget-1"]["adaptive"].update(cost_usd=None, priced_cost_usd=0.0002, usage_unavailable_models=[L120])
    for key in ("escalate", "samecap"):
        write_run(tmp_path, key, SPEC[key])
    write_run(tmp_path, "combined", spec)
    at = page(tmp_path, monkeypatch)
    assert not at.exception
    cell = at.table[0].value.iloc[2]["Est. total cost (USD)"]
    assert cell.startswith("incomplete (known-cost subtotal $0.00100000") and L120 in cell
    tiles = {m.label: m.value for m in at.metric}
    assert tiles["Estimated cost (adaptive)"] == "not comparable"
    assert "cheaper" not in at.table[1].value.iloc[2]["Est. cost vs always-large"]


# ---- the real saved runs (packaged in demo_data/) ---------------------------------------------------

REAL = pdata.PACKAGED_EXPERIMENTS_ROOT  # shipped in the repo: these tests always run
SIBLING = pdata.DEFAULT_EXPERIMENTS_ROOT  # the original measured runs, where present


def _raw(name):
    (d,) = [p for p in (REAL / name).iterdir() if p.is_dir()]
    return [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_page_matches_the_real_saved_runs(monkeypatch):
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for n in pdata.DEFAULT_EXPERIMENTS
              for p in (REAL / n).rglob("*") if p.is_file()}
    at = page(REAL, monkeypatch)
    assert not at.exception and not at.error
    main = at.table[0].value
    for i, name in enumerate(pdata.DEFAULT_EXPERIMENTS):  # independent sums straight from results.jsonl
        ad = [r for r in _raw(name) if r["arm"] == "adaptive"]
        assert main.iloc[i]["Model calls"] == str(sum(r["model_calls"] for r in ad))
        assert main.iloc[i]["Est. total cost (USD)"] == f"${sum(r['cost_usd'] for r in ad):.8f}"
        assert main.iloc[i]["Median latency (ms)"] == f"{statistics.median(r['latency_ms'] for r in ad):,.1f}"
        assert main.iloc[i]["Withheld"] == str(sum(not r["released"] for r in ad))
    assert list(main["Correct (of 18)"]) == ["10", "15", "15"]
    cmp = at.table[2].value  # final policy vs its own always-large
    assert cmp.loc["Correct (rescored)"].tolist() == ["15 / 18", "14 / 18"]
    assert cmp.loc["Estimated total cost (USD)"].tolist() == ["$0.00403518", "$0.00417112"]
    assert cmp.loc["Median latency (ms)"].tolist() == ["1,141.3", "817.7"]
    assert "recorded **14/18**, rescored **15/18**" in " ".join(w.value for w in at.warning)
    at.button(key="pp_feat_dev-budget-1").click().run()
    costs = at.table[-1].value["Row cost (USD)"].tolist()
    assert costs[1:3] == ["$0.00353840", "$0.00068124"]
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before


def _six_file_copy(dest: Path) -> Path:
    """The documented portable layout: only summary.json and results.jsonl of the three runs."""
    import shutil
    for name in pdata.DEFAULT_EXPERIMENTS:
        (src,) = [p for p in (REAL / name).iterdir() if p.is_dir()]
        (dest / name / src.name).mkdir(parents=True)
        for f in ("summary.json", "results.jsonl"):
            shutil.copyfile(src / f, dest / name / src.name / f)
    assert sorted(p.name for p in dest.rglob("*") if p.is_file()) == ["results.jsonl"] * 3 + ["summary.json"] * 3
    return dest


def _swap_in(dest: Path, slot: str, source: str, new_run_id: str | None = None) -> None:
    """Replace slot's run with a copy of source's run (in the temporary root only), optionally renamed."""
    import shutil
    (old,) = [p for p in (dest / slot).iterdir()]
    shutil.rmtree(old)
    (src,) = [p for p in (dest / source).iterdir()]
    run_id = new_run_id or src.name
    (dest / slot / run_id).mkdir()
    s = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    s["run_id"] = run_id
    (dest / slot / run_id / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    lines = [dict(json.loads(l), run_id=run_id) for l in (src / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    (dest / slot / run_id / "results.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n", encoding="utf-8")


def test_judge_rehearsal_on_the_six_file_layout(tmp_path, monkeypatch):
    dest = _six_file_copy(tmp_path / "neuroroute_eval_logs")
    at = page(dest, monkeypatch)  # NEUROROUTE_EXPERIMENTS_DIR -> the copy; no Groq key; no API server running
    assert not at.exception and not at.error
    assert list(at.table[0].value["Correct (of 18)"]) == ["10", "15", "15"]
    assert "run 2 (Same-model retry), Adaptive NeuroRoute: recorded **14/18**, rescored **15/18**" in \
        " ".join(w.value for w in at.warning)
    tiles = {m.label: (m.value, m.delta) for m in at.metric}
    assert tiles["Correct (adaptive, of 18)"] == ("15", "+1 vs always-large (14)")
    assert tiles["Estimated cost (adaptive)"][0] == "$0.00403518"
    assert tiles["Estimated cost (adaptive)"][1].startswith("-3.3% vs always-large ($0.00417112): cheaper")
    assert tiles["Median latency (adaptive)"][0] == "1,141.3 ms"
    assert "(+39.6%) vs always-large (817.7 ms): slower" in tiles["Median latency (adaptive)"][1]

    def detail(row_id):
        at.button(key=f"pp_feat_{row_id}").click().run()
        assert not at.exception and at.selectbox(key="pp_question").value == row_id
        t = at.table[-1].value
        return t, " ".join(m.value for m in at.markdown), " ".join(c.value for c in at.caption)

    t, md, _ = detail("dev-sequences-1")
    final, large = t.iloc[2], t.iloc[3]
    assert (final["Calls (tier cap → …)"], final["Outcome"], final["Verdict (rescored)"]) == \
        ("small 128 → retry 512", "released", "correct")
    assert (large["Calls (tier cap → …)"], large["Outcome"], large["Verdict (rescored)"]) == \
        ("large 512", "released", "incorrect")
    assert "same-model retry (cap 128 → 512), after a cutoff" in md and "(extracted `383`)" in md

    t, md, caps = detail("dev-budget-1")
    assert t["Row cost (USD)"].tolist()[1:3] == ["$0.00353840", "$0.00068124"]
    assert t["Outcome"].tolist()[1:3] == ["withheld (budget_exhausted)", "withheld (no_stronger_model)"]
    assert "Drafter reason: drafted on large (openai/gpt-oss-120b)" in caps and "qwen/qwen3.8-27b" in caps

    t, md, _ = detail("dev-dorm-fees-2")
    assert t.iloc[2]["Calls (tier cap → …)"] == "small 128 → medium 128" and t.iloc[2]["Verdict (rescored)"] == "correct"
    assert "escalation small → medium, after a completed draft was not accepted" in md

    # substituting a duplicate run, or a renamed run with the wrong recorded policy, is refused by name
    _swap_in(dest, pdata.DEFAULT_EXPERIMENTS[0], pdata.DEFAULT_EXPERIMENTS[2])
    assert_refused_before_any_claim(page(dest, monkeypatch), "same run", pdata.DEFAULT_EXPERIMENTS[0],
                                    pdata.DEFAULT_EXPERIMENTS[2])
    _swap_in(dest, pdata.DEFAULT_EXPERIMENTS[0], pdata.DEFAULT_EXPERIMENTS[1], "20261205T030000Z-live-dev-renamed")
    assert_refused_before_any_claim(page(dest, monkeypatch), pdata.DEFAULT_EXPERIMENTS[0],
                                    "same_model_larger_cap + medium", "escalate + medium")


# ---- packaging: a fresh checkout reads the packaged runs; overrides and damage still surface -------------

def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_package_holds_exactly_the_six_result_files():
    names = sorted(_files(REAL))
    assert len(names) == 6 and {n.split("/")[0] for n in names} == set(pdata.DEFAULT_EXPERIMENTS)
    assert sorted(n.rsplit("/", 1)[1] for n in names) == ["results.jsonl"] * 3 + ["summary.json"] * 3


@pytest.mark.skipif(not all((SIBLING / n).is_dir() for n in pdata.DEFAULT_EXPERIMENTS),
                    reason="original runs not present next to the repo")
def test_packaged_copies_are_byte_identical_to_the_originals():
    packaged = _files(REAL)
    assert {k: v for k, v in _files(SIBLING).items() if k in packaged} == packaged


def test_checkout_keeps_hashed_files_byte_exact():
    """questions.jsonl is checked by SHA-256 and the evidence must equal the originals, so Git must not
    rewrite their line endings on checkout (core.autocrlf=true would turn LF into CRLF on Windows)."""
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "data/eval/questions.jsonl -text" in attrs and "demo_data/** -text" in attrs
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in REAL.rglob("summary.json")]
    assert {s["dataset_sha256"] for s in summaries} == {SHA}


def default_page(monkeypatch, sibling: Path):
    """The judge's route: no override, no Groq key, the sibling folder as given."""
    monkeypatch.delenv(pdata.EXPERIMENTS_ENV, raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(pdata, "DEFAULT_EXPERIMENTS_ROOT", sibling)
    return AppTest.from_file(PAGE, default_timeout=30).run()


def test_page_without_sibling_or_override_reads_the_packaged_runs(tmp_path, monkeypatch):
    at = default_page(monkeypatch, tmp_path / "no_sibling_here")
    assert not at.exception and not at.error
    assert list(at.table[0].value["Correct (of 18)"]) == ["10", "15", "15"]
    assert any("copies packaged with the repo" in c.value for c in at.caption)


def test_present_sibling_is_used_and_its_damage_is_shown(tmp_path, monkeypatch):
    sib = _six_file_copy(tmp_path / "neuroroute_eval_logs")
    at = default_page(monkeypatch, sib)
    assert not at.error and any("folder next to the repo" in c.value for c in at.caption)
    (next((sib / pdata.DEFAULT_EXPERIMENTS[1]).iterdir()) / "summary.json").unlink()
    at = default_page(monkeypatch, sib)  # no silent fallback to the packaged copies
    assert_refused_before_any_claim(at, pdata.DEFAULT_EXPERIMENTS[1], "missing summary.json")


def test_invalid_override_is_named_and_not_bypassed(tmp_path, monkeypatch):
    at = page(tmp_path / "typo", monkeypatch)
    assert_refused_before_any_claim(at, "experiments folder not found", str(tmp_path / "typo"))
    assert any(pdata.EXPERIMENTS_ENV in c.value and "override" in c.value for c in at.caption)


def test_missing_packaged_file_gives_readable_error(tmp_path, monkeypatch):
    pkg = _six_file_copy(tmp_path / "policy_progression")
    (next((pkg / pdata.DEFAULT_EXPERIMENTS[2]).iterdir()) / "results.jsonl").unlink()
    monkeypatch.setattr(pdata, "PACKAGED_EXPERIMENTS_ROOT", pkg)
    at = default_page(monkeypatch, tmp_path / "no_sibling_here")
    assert_refused_before_any_claim(at, pdata.DEFAULT_EXPERIMENTS[2], "missing results.jsonl")
    assert any("copies packaged with the repo" in c.value for c in at.caption)
