"""The v6 reliability benchmark (Optimized vs Reliable profile, 31 knowledge questions), read from the minimum
public evidence packaged in demo_data/benchmark_v6. Read only: no Streamlit, no neuroroute imports, no network.

    study = load()            # verifies every packaged file against MANIFEST.json (sha256) first
    study.arms["reliable"]    # every figure computed here from tables/per_question.csv
    study.reconciles          # [] when each computed figure equals the run's own metrics.json

Every headline figure is computed from the per-question table, then checked against the run's metrics.json;
a mismatch is reported, never hidden. Nothing here re-runs, rescores or edits the frozen benchmark.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "demo_data" / "benchmark_v6"
ARMS = ("optimized", "reliable")
ARM_LABEL = {"optimized": "Optimized", "reliable": "Reliable"}
# A correct outcome: a correct answer, an appropriate clarification, or an explicit appropriate decline
# (the run's metric 02; withholding counts separately).
CORRECT = frozenset({"correct", "appropriate_clarification", "appropriate_decline"})
ANSWERABLE = frozenset({"element reference", "unit conversion", "unsupported factual"})


class V6Error(ValueError):
    """The packaged evidence is missing, altered or inconsistent."""


@dataclass
class Study:
    run_id: str
    rows: list[dict]
    metrics: dict
    paired: list[dict]
    resources: dict
    manifest: dict
    arms: dict = field(default_factory=dict)
    changes: dict = field(default_factory=dict)
    domains: list = field(default_factory=list)
    reconciles: list = field(default_factory=list)
    grader_misses: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.rows)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read(root: Path, rel: str, manifest: dict) -> bytes:
    p = root / rel
    if not p.is_file():
        raise V6Error(f"packaged evidence missing: {rel}")
    b = p.read_bytes()
    want = (manifest.get("files") or {}).get(rel, {}).get("sha256")
    if not want:
        raise V6Error(f"{rel} is not listed in MANIFEST.json")
    if _sha(b) != want:
        raise V6Error(f"{rel} does not match its sha256 in MANIFEST.json")
    return b


def _csv(b: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(b.decode("utf-8"))))


def p95_nearest_rank(xs: list[float]) -> float:
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def _frac(n: int, d: int) -> dict:
    return {"n": n, "d": d, "rate": round(n / d, 4) if d else None}


def _arm(rows: list[dict], arm: str) -> dict:
    answerable = [r for r in rows if r["domain"] in ANSWERABLE]
    out = [r[f"{arm}_outcome"] for r in rows]
    calls = [int(r[f"{arm}_calls"]) for r in rows]
    ms = [float(r[f"{arm}_ms"]) for r in rows]

    def reviewed_ok(r):  # "-": the review kept the automated verdict (clarifications, withholding)
        v = r[f"{arm}_reviewed"]
        return v == "correct" if v != "-" else r[f"{arm}_outcome"] in CORRECT

    return {
        "correct_auto": _frac(sum(o in CORRECT for o in out), len(rows)),
        "correct_reviewed": _frac(sum(reviewed_ok(r) for r in rows), len(rows)),
        "factual_auto": _frac(sum(r[f"{arm}_outcome"] == "correct" for r in answerable), len(answerable)),
        "incorrect_releases": _frac(sum(o == "incorrect_release" for o in out), len(rows)),
        "withheld": sum(o == "withheld" for o in out),
        "clarifications": sum(o == "appropriate_clarification" for o in out),
        # zero-call ANSWERS (completions); a clarification asked without a model call is counted apart
        "zero_call": sum(c == 0 and o != "appropriate_clarification" for c, o in zip(calls, out)),
        "local_clarifications": sum(c == 0 and o == "appropriate_clarification" for c, o in zip(calls, out)),
        "calls": sum(calls),
        "cost_usd": round(sum(float(r[f"{arm}_cost_usd"]) for r in rows), 8),
        "median_ms": round(statistics.median(ms), 1),
        "p95_ms": round(p95_nearest_rank(ms), 1),
    }


def _domains(rows: list[dict]) -> list[dict]:
    out = []
    for d in dict.fromkeys(r["domain"] for r in rows):
        rs = [r for r in rows if r["domain"] == d]
        row = {"domain": d, "questions": len(rs)}
        for a in ARMS:
            row[a] = {"correct": sum(r[f"{a}_outcome"] in CORRECT for r in rs),
                      "calls": sum(int(r[f"{a}_calls"]) for r in rs),
                      "zero_call": sum(int(r[f"{a}_calls"]) == 0 for r in rs),
                      "median_ms": round(statistics.median(float(r[f"{a}_ms"]) for r in rs), 1)}
        out.append(row)
    return out


def _reconcile(s: Study) -> list[str]:
    """Each computed figure against the run's own metrics.json. Returns the mismatches (empty when all agree)."""
    bad = []
    auto = s.metrics.get("per_arm_metrics_automated") or {}
    for a in ARMS:
        m, c = auto.get(a) or {}, s.arms[a]
        checks = {
            "correct outcomes": ((m.get("02_correct_outcomes_of_all") or {}).get("n"), c["correct_auto"]["n"]),
            "correct factual": ((m.get("01_correct_factual_of_answerable") or {}).get("n"), c["factual_auto"]["n"]),
            "incorrect releases": ((m.get("03_incorrect_releases_of_all") or {}).get("n"), c["incorrect_releases"]["n"]),
            "zero-call": ((m.get("10_zero_model_call_completions_of_all") or {}).get("n"), c["zero_call"]),
            "model calls": ((m.get("11_model_calls_per_question") or {}).get("calls"), c["calls"]),
            "cost": ((m.get("14_cost") or {}).get("known_usd"), c["cost_usd"]),
            "median ms": ((m.get("16_latency_ms") or {}).get("median"), c["median_ms"]),
            "p95 ms": ((m.get("16_latency_ms") or {}).get("p95_nearest_rank"), c["p95_ms"]),
        }
        for k, (recorded, computed) in checks.items():
            if recorded is None or not math.isclose(float(recorded), float(computed), rel_tol=0, abs_tol=1e-8):
                bad.append(f"{a} {k}: metrics.json {recorded}, per-question table {computed}")
    review = next((p for p in s.paired if p["measure"].startswith("developer-assisted review: correct outcome")), None)
    for a in ARMS:
        if review is None or review[a] != f"{s.arms[a]['correct_reviewed']['n']}/{s.n}":
            bad.append(f"{a} reviewed: paired_outcomes.csv {review and review[a]}, per-question table "
                       f"{s.arms[a]['correct_reviewed']['n']}/{s.n}")
    for k in ("output_tokens", "known_cost_usd"):
        if k not in s.resources:
            bad.append(f"resources.csv has no {k}")
    return bad


def load(root: Path | None = None) -> Study:
    root = Path(root) if root is not None else PACKAGE
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise V6Error(f"MANIFEST.json unreadable: {e}") from e
    metrics = json.loads(_read(root, "metrics.json", manifest))
    rows = _csv(_read(root, "tables/per_question.csv", manifest))
    paired = _csv(_read(root, "tables/paired_outcomes.csv", manifest))
    resources = {r["measure"]: r for r in _csv(_read(root, "tables/resources.csv", manifest))}
    if len(rows) != len({r["id"] for r in rows}):
        raise V6Error("per_question.csv has duplicate question IDs")
    s = Study(run_id=manifest.get("run_id", ""), rows=rows, metrics=metrics, paired=paired, resources=resources,
              manifest=manifest)
    s.arms = {a: _arm(rows, a) for a in ARMS}
    for a in ARMS:
        s.arms[a]["output_tokens"] = int(resources["output_tokens"][a])
        s.arms[a]["reasoning_tokens"] = int(resources["reasoning_tokens"][a])
    o, r = s.arms["optimized"], s.arms["reliable"]
    s.changes = {
        "output_tokens_pct": round(100 * (r["output_tokens"] - o["output_tokens"]) / o["output_tokens"], 1),
        "cost_pct": round(100 * (r["cost_usd"] - o["cost_usd"]) / o["cost_usd"], 1),
        "calls": r["calls"] - o["calls"],
    }
    s.domains = _domains(rows)
    s.grader_misses = [x["id"] for x in rows if all(x[f"{a}_outcome"] == "incorrect_release"
                                                     and x[f"{a}_reviewed"] == "correct" for a in ARMS)]
    s.reconciles = _reconcile(s)
    return s


def paired_row(s: Study, prefix: str) -> dict | None:
    return next((p for p in s.paired if p["measure"].startswith(prefix)), None)


# ---- the five recorded traces -------------------------------------------------------------------------------

def traces(root: Path | None = None) -> list[dict]:
    """The five recorded paired traces: {id, pathway, question, reference, domain, reliable, optimized}."""
    root = Path(root) if root is not None else PACKAGE
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise V6Error(f"MANIFEST.json unreadable: {e}") from e
    out = []
    for rel in sorted(k for k in manifest["files"] if k.startswith("traces/")):
        d = json.loads(_read(root, rel, manifest))
        if not all(isinstance(d.get(a), dict) for a in ARMS):
            raise V6Error(f"{rel}: both arms are required")
        out.append(d)
    return out
