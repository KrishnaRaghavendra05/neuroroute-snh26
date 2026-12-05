"""Read saved benchmark runs for the dashboard. Pure file handling: no Streamlit,
no neuroroute imports, no inference.

    runs = list_runs()                       # newest first
    summary, pairs = load_run(runs[0])       # pairs: {row_id: {"adaptive": rec, "always_large": rec}}

A run directory is what scripts/benchmark.py writes: summary.json and
results.jsonl. load_run() reads only the selected run and checks that every
selected question has exactly one record per arm from that run; anything else
raises RunError with a readable message naming the problem.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
DATASET = ROOT / "data" / "eval" / "questions.jsonl"
ARMS = ("adaptive", "always_large")
SAMPLE_COMMAND = ("py scripts/benchmark.py --ids dev-multiplication-1,dev-dorm-fees-2,"
                  "dev-refunds-5,dev-capitals-1,dev-library-hours-1")


class RunError(ValueError):
    """A saved run is missing, malformed or incomplete."""


ARTIFACTS = ("summary.json", "results.jsonl")
PAIRED = ("both_correct", "adaptive_only", "baseline_only", "neither")


def list_runs(runs_dir: Path = RUNS_DIR) -> list[Path]:
    """Run directories (those containing either benchmark artifact), newest
    first. A run missing one artifact is still listed so that selecting it
    explains what is missing. Run IDs start with a UTC timestamp, so name
    order is time order."""
    if not runs_dir.is_dir():
        return []
    return sorted((d for d in runs_dir.iterdir() if d.is_dir() and any((d / a).is_file() for a in ARTIFACTS)),
                  key=lambda d: d.name, reverse=True)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise RunError(f"run {path.parent.name} is incomplete: missing {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RunError(f"{path.parent.name}/{path.name} is not valid JSON (line {e.lineno}: {e.msg})") from None
    if not isinstance(data, dict):
        raise RunError(f"{path.parent.name}/{path.name} must hold a JSON object")
    return data


def _read_results(path: Path) -> list[dict]:
    if not path.is_file():
        raise RunError(f"run {path.parent.name} is incomplete: missing {path.name}")
    records = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            raise RunError(f"{path.parent.name}/{path.name} line {n} is not valid JSON ({e.msg})") from None
        if not isinstance(rec, dict):
            raise RunError(f"{path.parent.name}/{path.name} line {n} must be a JSON object")
        rec["_line"] = n
        records.append(rec)
    return records


def load_run(run_dir: Path) -> tuple[dict, dict[str, dict[str, dict]]]:
    """(summary, pairs) for one run. pairs[row_id][arm] is that arm's record,
    in the summary's selected_ids order. Raises RunError on any problem."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise RunError(f"run directory not found: {run_dir}")
    summary = _read_json(run_dir / "summary.json")
    records = _read_results(run_dir / "results.jsonl")
    run_id = summary.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise RunError(f"run {run_dir.name}: summary.json has a missing or blank run_id")
    paired = summary.get("paired")
    if not isinstance(paired, dict):
        raise RunError(f"{run_id}: summary.json has no paired counts (field 'paired')")
    for bucket in PAIRED:
        n = paired.get(bucket)
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise RunError(f"{run_id}: summary.json paired.{bucket} is missing or not a count")
    selected = summary.get("selected_ids")
    if not isinstance(selected, list) or not selected:
        raise RunError(f"{run_id}: summary.json lists no selected_ids")
    for arm in ARMS:
        if not isinstance(summary.get("arms", {}).get(arm), dict):
            raise RunError(f"{run_id}: summary.json has no totals for arm {arm!r}")

    pairs: dict[str, dict[str, dict]] = {}
    for rec in records:
        where = f"results.jsonl line {rec['_line']}"
        if rec.get("run_id") != run_id:
            raise RunError(f"{run_id}: {where} belongs to run {rec.get('run_id')!r}, not this run")
        row, arm = rec.get("row_id"), rec.get("arm")
        if arm not in ARMS:
            raise RunError(f"{run_id}: {where} has unknown arm {arm!r}")
        if row not in selected:
            raise RunError(f"{run_id}: {where} is for {row!r}, which the summary did not select")
        if arm in pairs.setdefault(row, {}):
            raise RunError(f"{run_id}: duplicate {arm} record for {row} "
                           f"(lines {pairs[row][arm]['_line']} and {rec['_line']})")
        pairs[row][arm] = rec
    for row in selected:
        missing = [arm for arm in ARMS if arm not in pairs.get(row, {})]
        if missing:
            raise RunError(f"{run_id}: {row} has no {' or '.join(missing)} record (each question needs both arms)")
    return summary, {row: pairs[row] for row in selected}


def question_texts(summary: dict, dataset: Path = DATASET) -> dict[str, str]:
    """Question text by row id, only if the dataset file still matches the
    run's recorded dataset_sha256 (otherwise {}: the text may have changed)."""
    if not dataset.is_file():
        return {}
    data = dataset.read_bytes()
    if hashlib.sha256(data).hexdigest() != summary.get("dataset_sha256"):
        return {}
    out = {}
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "id" in row:
                out[row["id"]] = row.get("question", "")
    return out


def fmt_cost(usd) -> str:
    """Estimated cost with enough precision for sub-cent amounts."""
    if not isinstance(usd, (int, float)):
        return "unavailable"
    return f"${usd:.8f}".rstrip("0").rstrip(".") if usd else "$0"


INCOMPLETE_REASONS = (("unpriced_models", "unpriced"), ("usage_unavailable_models", "usage unavailable"))


def cost_incomplete(d: dict) -> bool:
    """True if this arm summary or record includes a call whose cost is unknown
    (missing model rates or missing provider usage). Runs saved before this
    tracking have a numeric cost_usd and neither list, so they read as complete."""
    return (any(d.get(key) for key, _ in INCOMPLETE_REASONS)
            or (d.get("cost_usd") is None and "priced_cost_usd" in d))


def cost_gaps(d: dict) -> list[str]:
    """Why the estimate is incomplete, e.g. ['usage unavailable: openai/gpt-oss-20b']."""
    return [f"{label}: {', '.join(d[key])}" for key, label in INCOMPLETE_REASONS if d.get(key)]


def fmt_arm_cost(d: dict) -> str:
    """Estimated cost for an arm summary or record. An incomplete estimate is
    never shown as a bare total: it reads 'incomplete', with the labelled
    known-cost subtotal and why the rest is unknown."""
    if cost_incomplete(d):
        why = "; ".join(cost_gaps(d)) or "unknown charges"
        return f"incomplete (known-cost subtotal {fmt_cost(d.get('priced_cost_usd'))}; {why})"
    return fmt_cost(d.get("cost_usd"))


def fmt_rate(num, den) -> str:
    return f"{num} / {den}" if isinstance(num, int) and isinstance(den, int) else "unavailable"
