"""Compare saved live benchmark runs of successive adaptive policies. Read only:
no Streamlit, no neuroroute imports, no inference, no file is ever written.

    prog = load_progression()   # override, else sibling folder, else packaged demo_data; chronological
    for run in prog.runs:
        arm_metrics(run, "adaptive"), arm_metrics(run, "always_large")

Each experiment directory (under the experiments root) holds exactly one run
written by scripts/benchmark.py. Before anything is compared, the loader checks
that every run is a live development run, that no run appears in two folders,
that each folder's run recorded the policy that folder stands for
(EXPECTED_POLICIES; a run saved before the medium-drafter setting existed counts
as the original "medium" policy), that all runs selected the same
question IDs with exactly one adaptive and one always-large record per ID, and
that all of them recorded the same evaluation dataset as the local copy (so the
local question text and keys are the ones the runs used). Any problem raises
ProgressionError with a message naming it.

One scoring basis: every saved answer is rescored in memory with the current
committed scorer (scripts/score_eval.py). The verdict recorded in the run stays
untouched under rec["score"]; the rescored one is rec["rescore"]. Costs, call
counts, token caps, finish reasons and latency are always the saved run's own
measurements.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_data as bd  # noqa: E402

sys.path.insert(0, str(bd.ROOT / "scripts"))
import score_eval  # noqa: E402  (pure scorer: frozen keys in, verdict out)

EXPERIMENTS_ENV = "NEUROROUTE_EXPERIMENTS_DIR"
DEFAULT_EXPERIMENTS_ROOT = bd.ROOT.parent / "neuroroute_eval_logs"  # sibling of the repo, wherever it lives
# Byte-for-byte copies of the three runs' summary.json and results.jsonl, shipped with the repo.
PACKAGED_EXPERIMENTS_ROOT = bd.ROOT / "demo_data" / "policy_progression"
SOURCE_LABELS = {
    "override": f"{EXPERIMENTS_ENV} override",
    "sibling": "the neuroroute_eval_logs folder next to the repo",
    "packaged": "the copies packaged with the repo (demo_data/policy_progression)",
}
DEFAULT_EXPERIMENTS = ("broad-dev18-80ab86d", "broad-dev18-samecap-80ab86d", "broad-dev18-combined-13ec665")
# The policy each experiment folder must have recorded: (truncation-retry policy, medium-drafter policy).
EXPECTED_POLICIES = {
    "broad-dev18-80ab86d": ("escalate", "medium"),
    "broad-dev18-samecap-80ab86d": ("same_model_larger_cap", "medium"),
    "broad-dev18-combined-13ec665": ("same_model_larger_cap", "price_dominant"),
}

# (NR_TRUNCATION_RETRY policy, NR_MEDIUM_DRAFTER policy) recorded in summary["generation"] -> label
POLICY_LABELS = {
    ("escalate", "medium"): "Escalate on cutoff",
    ("same_model_larger_cap", "medium"): "Same-model retry",
    ("same_model_larger_cap", "price_dominant"): "Same-model retry + price-based drafter",
}
POLICY_DESCRIPTIONS = {
    ("escalate", "medium"): "A reply cut off at its token cap is treated like a rejected draft: the next call "
                            "goes to a stronger tier at the same cap.",
    ("same_model_larger_cap", "medium"): "A reply cut off at its token cap is retried once on the same model "
                                         "with a 512-token cap before any escalation.",
    ("same_model_larger_cap", "price_dominant"): "Same-model retry, plus: a medium route drafts on the large "
                                                 "model when its prices are no higher and its worst-case "
                                                 "output cost is lower.",
}
WRONG = ("incorrect", "ambiguous")


class ProgressionError(ValueError):
    """The saved runs cannot be compared fairly (missing, malformed or mismatched)."""


@dataclass
class Run:
    experiment: str
    run_dir: Path
    summary: dict
    pairs: dict[str, dict[str, dict]]  # pairs[row_id][arm] -> record (with "rescore" added in memory)
    truncation_policy: str
    drafter_policy: str
    adaptive_first: bool  # adaptive record precedes always-large for every question in results.jsonl

    @property
    def run_id(self) -> str:
        return self.summary["run_id"]

    @property
    def revision(self) -> str:
        return str(self.summary.get("code_revision") or "unknown")[:7]

    @property
    def label(self) -> str:
        return POLICY_LABELS.get((self.truncation_policy, self.drafter_policy),
                                 f"truncation retry {self.truncation_policy}, drafter {self.drafter_policy}")

    @property
    def description(self) -> str:
        return POLICY_DESCRIPTIONS.get((self.truncation_policy, self.drafter_policy), "")


@dataclass
class Progression:
    root: Path
    runs: list[Run]  # chronological (by recorded creation time)
    ids: list[str]  # question IDs in the first run's selection order
    questions: dict[str, dict]  # dataset rows by id (verified against every run's dataset_sha256)
    dataset_sha256: str

    @property
    def one_per_family(self) -> bool:
        fams = [family(i) for i in self.ids]
        return len(set(fams)) == len(fams)


def family(row_id: str) -> str:
    """'dev-sequences-1' -> 'sequences' (the dataset's family naming)."""
    return re.sub(r"^(dev|heldout)-|-\d+$", "", row_id)


def experiments_source() -> tuple[Path, str]:
    """(root, kind). An explicit NEUROROUTE_EXPERIMENTS_DIR always wins, even if it is wrong (its error is
    shown); otherwise the sibling neuroroute_eval_logs folder if it exists (and is then validated like any
    other source); otherwise the runs packaged in demo_data/. kind is a key of SOURCE_LABELS."""
    override = os.environ.get(EXPERIMENTS_ENV)
    if override:
        return Path(override), "override"
    if DEFAULT_EXPERIMENTS_ROOT.is_dir():
        return DEFAULT_EXPERIMENTS_ROOT, "sibling"
    return PACKAGED_EXPERIMENTS_ROOT, "packaged"


def experiments_root() -> Path:
    return experiments_source()[0]


def _single_run(root: Path, name: str) -> Path:
    exp = root / name
    if not exp.is_dir():
        raise ProgressionError(f"experiment folder not found: {exp} (set {EXPERIMENTS_ENV} to the folder "
                               f"that contains {', '.join(DEFAULT_EXPERIMENTS)})")
    runs = bd.list_runs(exp)
    if not runs:
        raise ProgressionError(f"{name}: no saved run inside (expected one <run id> folder with "
                               f"summary.json and results.jsonl)")
    if len(runs) > 1:
        raise ProgressionError(f"{name}: holds {len(runs)} runs ({', '.join(r.name for r in runs)}); "
                               f"expected exactly one")
    return runs[0]


def _load(root: Path, name: str) -> Run:
    run_dir = _single_run(root, name)
    try:
        summary, pairs = bd.load_run(run_dir)  # missing files, duplicates, missing partners, foreign records
    except bd.RunError as e:
        raise ProgressionError(f"{name}: {e}") from None
    rid = summary["run_id"]
    if summary.get("mode") != "live" or summary.get("fixture") is not False:
        raise ProgressionError(f"{name} ({rid}): not a live run (mode={summary.get('mode')!r}, "
                               f"fixture={summary.get('fixture')!r}); only live measurements are compared")
    if summary.get("split") != "dev":
        raise ProgressionError(f"{name} ({rid}): split is {summary.get('split')!r}, not 'dev'")
    selected = summary["selected_ids"]
    dupes = sorted({i for i in selected if selected.count(i) > 1})
    if dupes:
        raise ProgressionError(f"{name} ({rid}): selected_ids lists {', '.join(dupes)} more than once")
    for row, pair in pairs.items():
        for arm, rec in pair.items():
            if rec.get("split") != "dev":
                raise ProgressionError(f"{name} ({rid}): {arm} record for {row} is from split "
                                       f"{rec.get('split')!r}, not 'dev'")
    gen = summary.get("generation") or {}
    trunc = (gen.get("adaptive_truncation_retry") or {}).get("policy")
    if not trunc:
        raise ProgressionError(f"{name} ({rid}): summary.json does not record the adaptive truncation-retry policy")
    if "adaptive_medium_drafter" not in gen:
        drafter = "medium"  # runs recorded before the drafter setting existed used the original medium policy
    else:
        entry = gen["adaptive_medium_drafter"]
        drafter = entry.get("policy") if isinstance(entry, dict) else None
        if not drafter:
            raise ProgressionError(f"{name} ({rid}): summary.json has an adaptive_medium_drafter entry without a "
                                   f"recorded medium-drafter policy")
    first = all(p["adaptive"]["_line"] < p["always_large"]["_line"] for p in pairs.values())
    return Run(name, run_dir, summary, pairs, trunc, drafter, first)


def _dataset_rows(data: bytes) -> dict[str, dict]:
    rows = {}
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def _fmt_policy(p: tuple[str, str]) -> str:
    return f"{p[0]} + {p[1]} ({POLICY_LABELS.get(p, 'unlabelled combination')})"


def load_progression(root: Path | None = None, experiments=DEFAULT_EXPERIMENTS,
                     dataset: Path = bd.DATASET, expected: dict = EXPECTED_POLICIES) -> Progression:
    root = Path(root) if root is not None else experiments_root()
    if not root.is_dir():
        raise ProgressionError(f"experiments folder not found: {root} (set {EXPERIMENTS_ENV} to the folder that "
                               f"contains {', '.join(experiments)})")
    runs = [_load(root, name) for name in experiments]

    # run identity: every slot holds its own live execution...
    by_id: dict[str, list[str]] = {}
    for r in runs:
        by_id.setdefault(r.run_id, []).append(r.experiment)
    shared = {rid: names for rid, names in by_id.items() if len(names) > 1}
    if shared:
        raise ProgressionError("; ".join(
            f"{', '.join(names)} contain the same run {rid}" for rid, names in shared.items())
            + ". Each experiment folder must hold its own live execution, so these cannot be compared as "
              "separate policies")
    # ...and that execution recorded the policy this slot stands for
    for r in runs:
        want = expected.get(r.experiment)
        if want is None:
            raise ProgressionError(f"{r.experiment}: no expected policy is registered for this experiment folder")
        got = (r.truncation_policy, r.drafter_policy)
        if got != want:
            raise ProgressionError(f"{r.experiment} ({r.run_id}): recorded policy is {_fmt_policy(got)}, but this "
                                   f"folder must hold {_fmt_policy(want)}; the wrong run is in this folder")

    # same question cohort
    ref = runs[0]
    ref_ids = set(ref.summary["selected_ids"])
    for r in runs[1:]:
        ids = set(r.summary["selected_ids"])
        if ids != ref_ids:
            only_ref, only_r = sorted(ref_ids - ids), sorted(ids - ref_ids)
            raise ProgressionError(
                f"mismatched question sets: {r.experiment} vs {ref.experiment}"
                + (f"; only in {ref.experiment}: {', '.join(only_ref)}" if only_ref else "")
                + (f"; only in {r.experiment}: {', '.join(only_r)}" if only_r else ""))

    # same dataset, and it is the local copy
    shas = {r.experiment: r.summary.get("dataset_sha256") for r in runs}
    if len(set(shas.values())) != 1 or not next(iter(shas.values())):
        raise ProgressionError("runs recorded different evaluation datasets: "
                               + ", ".join(f"{k}={str(v)[:12] if v else 'missing'}" for k, v in shas.items()))
    sha = next(iter(shas.values()))
    if not dataset.is_file():
        raise ProgressionError(f"evaluation dataset not found: {dataset}")
    data = dataset.read_bytes()
    local = hashlib.sha256(data).hexdigest()
    if local != sha:
        raise ProgressionError(f"local dataset {dataset.name} (sha256 {local[:12]}) is not the dataset the runs "
                               f"used (sha256 {sha[:12]}); question text and keys would not match, so nothing "
                               f"is rescored")
    rows = _dataset_rows(data)
    missing = sorted(i for i in ref_ids if i not in rows or rows[i].get("split") != "dev")
    if missing:
        raise ProgressionError(f"not development rows of the dataset: {', '.join(missing)}")

    # one scoring basis: rescore every saved answer in memory (recorded verdict kept as rec["score"])
    for r in runs:
        for row_id, pair in r.pairs.items():
            for rec in pair.values():
                s = score_eval.score_answer(rows[row_id], answer=rec.get("answer"), released=bool(rec.get("released")))
                rec["rescore"] = {"correct": s.correct, "answered": s.answered, "status": s.status,
                                  "reason": s.reason, "extracted": s.extracted}

    runs.sort(key=lambda r: (str(r.summary.get("created_utc") or ""), r.run_id))
    return Progression(root, runs, list(ref.summary["selected_ids"]), {i: rows[i] for i in ref_ids}, sha)


# ---- figures computed from records ---------------------------------------------------------------

def _complete(rec: dict) -> bool:
    return isinstance(rec.get("cost_usd"), (int, float)) and not bd.cost_incomplete(rec)


def arm_metrics(run: Run, arm: str) -> dict:
    recs = [p[arm] for p in run.pairs.values()]
    released = [r for r in recs if r.get("released")]
    complete = all(_complete(r) for r in recs)
    lat = [r["latency_ms"] for r in recs if isinstance(r.get("latency_ms"), (int, float))]
    gaps = sorted({g for r in recs for g in bd.cost_gaps(r)}
                  | ({"usage or rates unknown"} if not complete and not any(bd.cost_gaps(r) for r in recs) else set()))
    return {
        "questions": len(recs),
        "correct": sum(r["rescore"]["correct"] for r in recs),
        "recorded_correct": sum(bool(r.get("score", {}).get("correct")) for r in recs),
        "released": len(released),
        "wrong_releases": sum(r["rescore"]["status"] in WRONG for r in released),
        "withheld": len(recs) - len(released),
        "model_calls": sum(r.get("model_calls") or 0 for r in recs),
        "cost_complete": complete,
        "cost_usd": round(sum(r["cost_usd"] for r in recs), 8) if complete else None,
        "known_cost_usd": round(sum(r["cost_usd"] if _complete(r) else (r.get("priced_cost_usd") or 0)
                                    for r in recs), 8),
        "cost_gaps": gaps,
        "latency_ms_median": statistics.median(lat) if lat else None,
        "latency_measured": len(lat),
    }


def paired(run: Run) -> dict[str, int]:
    out = dict.fromkeys(bd.PAIRED, 0)
    for p in run.pairs.values():
        a, b = p["adaptive"]["rescore"]["correct"], p["always_large"]["rescore"]["correct"]
        out["both_correct" if a and b else "adaptive_only" if a else "baseline_only" if b else "neither"] += 1
    return out


def rescore_changes(run: Run) -> list[tuple[str, str, str, str]]:
    """(row_id, arm, recorded status, rescored status) where the two verdicts differ."""
    return [(row, arm, rec.get("score", {}).get("status"), rec["rescore"]["status"])
            for row, pair in run.pairs.items() for arm, rec in pair.items()
            if bool(rec.get("score", {}).get("correct")) != rec["rescore"]["correct"]
            or rec.get("score", {}).get("status") != rec["rescore"]["status"]]


def compare(adaptive: dict, large: dict) -> dict:
    """Adaptive vs always-large from the same run. A saving is only stated when both totals are complete."""
    both = adaptive["cost_complete"] and large["cost_complete"]
    saving = None
    if both and large["cost_usd"]:
        saving = 1 - adaptive["cost_usd"] / large["cost_usd"]
    la, ll = adaptive["latency_ms_median"], large["latency_ms_median"]
    return {
        "correct_diff": adaptive["correct"] - large["correct"],
        "cost_comparable": both,
        "cost_diff_usd": round(large["cost_usd"] - adaptive["cost_usd"], 8) if both else None,
        "saving_fraction": saving,
        "latency_diff_ms": (la - ll) if la is not None and ll is not None else None,
        "latency_ratio": (la / ll) if la is not None and ll else None,
    }


# ---- one record's model calls ---------------------------------------------------------------------

def attempts(rec: dict) -> list[dict]:
    """One entry per saved model call, with how it relates to the previous call. A same-model retry
    (same model ID, larger cap) and an escalation (a different model) both bump the escalations
    counter, so the distinction is read from the saved model IDs and caps, never from the counter."""
    models, tiers = rec.get("models") or [], rec.get("tiers") or []
    caps, finish = rec.get("caps") or [], rec.get("finish_reasons") or []
    n = max(len(models), len(tiers), len(caps), len(finish), rec.get("model_calls") or 0)
    at = lambda xs, i: xs[i] if i < len(xs) else None  # noqa: E731
    out = []
    for i in range(n):
        m, t, c, f = at(models, i), at(tiers, i), at(caps, i), at(finish, i)
        if i == 0:
            kind = "first call"
        else:
            pm, pt, pc, pf = at(models, i - 1), at(tiers, i - 1), at(caps, i - 1), at(finish, i - 1)
            after = {"length": ", after a cutoff", "stop": ", after a completed draft was not accepted"}.get(pf, "")
            if m is None or pm is None:
                kind = "unavailable (model ID not recorded)"
            elif m == pm:
                kind = "same-model retry" + (f" (cap {pc} → {c})" if c != pc else "") + after
            else:
                kind = (f"escalation {pt} → {t}" if t != pt else f"model change ({pm} → {m})") + after
        out.append({"attempt": i + 1, "model": m, "tier": t, "cap": c, "finish": f, "kind": kind})
    return out


def drafter_note(run: Run, rec: dict) -> str | None:
    """The recorded drafter reason; None when the run recorded no change for this row; a plain
    note when the run predates the field."""
    if "drafter_reason" not in rec:
        return "not recorded (this run predates the drafter field)"
    return rec["drafter_reason"]
