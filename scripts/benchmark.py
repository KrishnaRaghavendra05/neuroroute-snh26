"""Paired benchmark: adaptive NeuroRoute vs always-large with matched tools.

    py scripts/benchmark.py                          # offline fixture, dev split, all dev rows
    py scripts/benchmark.py --limit 6                # first 6 dev rows (file order)
    py scripts/benchmark.py --ids dev-units-2,dev-shopping-1

Arms (both get ONLY the question text):
  adaptive     the POST /ask path: estimate -> route -> execute (retrieval/tools,
               primary, verify, confidence check, escalation or termination).
               Released answer = trace.answer when status == "complete".
  always_large the same estimate -> route preprocessing (same retrieval and
               calculator steps, corpus, evidence formatting and step code), but
               the model step is retargeted to the large tier and the verify step
               dropped, and it runs through executor.execute_unchecked(): one
               answer-generation call (budget 1 call x BASELINE_MAX_TOKENS) and NO
               confidence check, verification or escalation. Released answer =
               that draft whenever the call succeeded (stop_code
               released_unchecked); the scorer alone judges it.
Both arms: gateway default temperature, preprocessing run separately per arm
and timed, scored afterwards with score_answer() from scripts/score_eval.py.
Opt-in adaptive policies (the same settings as POST /ask; the baseline keeps its fixed plan):
  NR_TRUNCATION_RETRY=same_model_larger_cap  one same-model retry after a cut-off first answer
  NR_MEDIUM_DRAFTER=price_dominant           price-based drafter for Auto medium routes
                                             (neuroroute.drafter)
  NR_TOKEN_POLICY=adaptive_first_call        first answer call's cap from the query's measured
                                             workload (router.first_call_allocation)

Modes: offline (default) uses OfflineFixtureProvider; every reply, token count
and cost is FIXTURE data. live uses the Groq gateway and requires --confirm-live.
Held-out rows require --allow-heldout. Results go to runs/<run id>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

ROOT =Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neuroroute import confidence  # noqa: E402
from neuroroute.api import TOOLS  # noqa: E402  (production tool table)
from neuroroute.config import RUNS_DIR, Settings  # noqa: E402
from neuroroute.drafter import DEFAULT_MEDIUM_DRAFTER, MEDIUM_DRAFTER_ENV, apply_medium_drafter  # noqa: E402
from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.executor import execute, execute_unchecked  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402,F401  (shared offline fixture)
from neuroroute.models.gateway import Gateway  # noqa: E402
from neuroroute.planning import TOKEN_POLICY_ENV, Policies, plan_request  # noqa: E402
from neuroroute.router import (BUDGETS, COMPLEX_FIRST_CAP, DEFAULT_ANSWER_LENGTH, DEFAULT_TOKEN_POLICY,  # noqa: E402
                               DEFAULT_TRUNCATION_RETRY, LONG_FORM_MIN_CAP, MULTI_STEP_FIRST_CAP,
                               TRUNCATION_RETRY_CAP, route)
from neuroroute.schemas import MediumDrafter, TokenPolicy, TruncationRetry  # noqa: E402
from neuroroute.schemas import ComputeBudget, Plan, PlanStep, Trace  # noqa: E402
from neuroroute.tools.retrieval import LocalRetriever  # noqa: E402

import score_eval  # noqa: E402
import validate_eval as dataset  # noqa: E402

ARMS = ("adaptive", "always_large")
BASELINE_TIER = "large"
BASELINE_MAX_TOKENS = 512        # the largest per-call cap in the adaptive budget policy
TEMPERATURE = 0.2                # Gateway.generate default, used by both arms
UNAVAILABLE = "unavailable"      # a rate whose denominator is zero


# ---- the two arms -------------------------------------------------------------------------------

@dataclass
class ArmOutcome:
    arm: str
    status: str                  # trace status (adaptive), complete/failed (baseline), or error
    stop_code: str | None
    released: bool
    answer: str | None
    latency_ms: float            # monotonic wall clock around the whole inference path
    model_calls: int
    input_tokens: int
    output_tokens: int           # provider-reported
    output_tokens_charged: int   # budget reservation accounting (kept separate)
    cost_usd: float | None       # None = incomplete (some call's cost unknown), never $0
    escalations: int
    tiers: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    # Provider stop reason per call, aligned with tiers/models: "length" = cut off at its
    # max_tokens cap; None = not reported. Audit only: the baseline still releases unchecked.
    finish_reasons: list[str | None] = field(default_factory=list)
    caps: list[int] = field(default_factory=list)  # max_tokens actually sent with each call, aligned with tiers
    released_length_limited: bool = False  # the released answer itself was reported cut off
    priced_cost_usd: float = 0.0  # known-cost subtotal; equals cost_usd when complete
    unpriced_models: list[str] = field(default_factory=list)           # unknown: missing rates
    usage_unavailable_models: list[str] = field(default_factory=list)  # unknown: missing usage
    # Why the opt-in price-based drafter kept or moved a nominal medium route (None = not applied).
    drafter_reason: str | None = None
    # EXPERIMENTAL adaptive first-call allocation (None = the route-cap policy recorded no allocation).
    first_call_workload: str | None = None
    first_call_explanation: str | None = None
    stop_reason: str | None = None
    error: str | None = None


def baseline_plan(plan: Plan) -> Plan:
    """Same retrieval/tool steps as the routed plan; one large-tier model step; no verify."""
    steps = [s.model_copy() for s in plan.steps if s.kind in ("retrieval", "tool")]
    steps.append(PlanStep(kind="model", tier=BASELINE_TIER))
    return Plan(steps=steps, budget=ComputeBudget(max_model_calls=1, max_tokens_per_call=BASELINE_MAX_TOKENS,
                                                  max_output_tokens=BASELINE_MAX_TOKENS))


def _outcome(arm: str, trace: Trace, latency_ms: float) -> ArmOutcome:
    calls = [s for s in trace.steps if s.step.kind in ("model", "verify") and s.max_tokens is not None]
    released = trace.status == "complete"  # both arms: only a complete trace releases its answer
    answer = trace.answer if released else None
    ledger = trace.budget
    return ArmOutcome(
        arm=arm, status=trace.status or "unknown", stop_code=trace.stop_code, released=released, answer=answer,
        latency_ms=latency_ms,
        model_calls=ledger.model_calls_used if ledger else len(calls),
        input_tokens=sum(s.input_tokens for s in trace.steps),
        output_tokens=sum(s.output_tokens for s in trace.steps),
        output_tokens_charged=ledger.output_tokens_charged if ledger else 0,
        cost_usd=trace.total_cost_usd, escalations=trace.escalations,
        tiers=[s.step.tier for s in calls], models=[s.model or "" for s in calls],
        finish_reasons=[s.finish_reason for s in calls],
        caps=[s.max_tokens for s in calls],
        released_length_limited=released and confidence.length_limited(confidence.draft_step(trace)),
        priced_cost_usd=trace.priced_cost_usd, unpriced_models=trace.unpriced_models,
        usage_unavailable_models=trace.usage_unavailable_models, stop_reason=trace.stop_reason,
        drafter_reason=_drafter_reason(trace),
        first_call_workload=trace.plan.first_call.workload if trace.plan and trace.plan.first_call else None,
        first_call_explanation=trace.plan.first_call.explanation if trace.plan and trace.plan.first_call else None)


def _drafter_reason(trace: Trace) -> str | None:
    steps = [s for s in trace.plan.steps if s.kind == "model"] if trace.plan else []
    return steps[0].args.get("drafter_reason") if steps else None


def run_arm(arm: str, gw: Gateway, question: str, *, retriever, tools,
            truncation_retry: str = DEFAULT_TRUNCATION_RETRY,
            medium_drafter: str = DEFAULT_MEDIUM_DRAFTER,
            token_policy: str = DEFAULT_TOKEN_POLICY) -> ArmOutcome:
    """Run one arm on one question. Only `question` reaches inference. truncation_retry
    selects the adaptive arm's policy after a cut-off first answer (default: the original);
    medium_drafter selects who drafts an eligible Auto medium route (default: medium). The
    always-large arm never uses medium_drafter or token_policy: its fixed plan replaces the model
    step and its budget. token_policy selects how the adaptive arm sizes its first answer call."""
    t0 = time.perf_counter()
    try:
        est = estimate(question)
        plan = route(est, DEFAULT_ANSWER_LENGTH, truncation_retry)
        if arm == "always_large":  # same preprocessing; one large attempt, no check or escalation
            trace = execute_unchecked(gw, question, baseline_plan(plan), retriever=retriever,
                                      tools=tools, estimate=est)
        else:  # the POST /ask path (neuroroute.planning), including its opt-in policies
            plan = plan_request(est, DEFAULT_ANSWER_LENGTH, gw.spec,
                                Policies(truncation_retry, medium_drafter, token_policy))
            trace = execute(gw, question, plan, retriever=retriever, tools=tools, estimate=est)
    except Exception as e:  # preprocessing/routing failure stays visible as a row
        latency = (time.perf_counter() - t0) * 1000
        return ArmOutcome(arm=arm, status="error", stop_code="pipeline_error", released=False, answer=None,
                          latency_ms=latency, model_calls=0, input_tokens=0, output_tokens=0,
                          output_tokens_charged=0, cost_usd=0.0, escalations=0,
                          error=f"{type(e).__name__}: {e}")
    latency = (time.perf_counter() - t0) * 1000
    return _outcome(arm, trace, latency)


# ---- run, score, summarize --------------------------------------------------------------------------

def check_limit(limit) -> int | None:
    """None = the whole split; otherwise a positive integer (0 and negatives are rejected)."""
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    return limit


def _positive_int(text: str) -> int:
    try:
        return check_limit(int(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}") from None


def select_rows(rows: list[dict], split: str, limit: int | None = None, ids: list[str] | None = None) -> list[dict]:
    """Deterministic: file order, filtered by split (and ids), then the first `limit`.
    An omitted limit selects the whole split; 0 or a negative limit raises ValueError."""
    limit = check_limit(limit)
    chosen = [r for r in rows if isinstance(r, dict) and r["split"] == split]
    if ids:
        wanted = set(ids)
        missing = wanted - {r["id"] for r in chosen}
        if missing:
            raise ValueError(f"ids not in split {split}: {sorted(missing)}")
        chosen = [r for r in chosen if r["id"] in wanted]
    return chosen[:limit] if limit else chosen


TRUNCATION_RETRY_ENV = "NR_TRUNCATION_RETRY"  # same setting as POST /ask; unset = the original policy


def truncation_retry_setting() -> str:
    """The adaptive arm's truncation-retry policy from NR_TRUNCATION_RETRY (unset = escalate).
    Raises ValueError for an unknown value."""
    value = os.getenv(TRUNCATION_RETRY_ENV, "").strip() or DEFAULT_TRUNCATION_RETRY
    if value not in get_args(TruncationRetry):
        raise ValueError(f"{TRUNCATION_RETRY_ENV} must be one of {', '.join(get_args(TruncationRetry))}, got {value!r}")
    return value


def medium_drafter_setting() -> str:
    """The adaptive arm's medium-drafter policy from NR_MEDIUM_DRAFTER (same setting as POST /ask;
    unset = medium). Raises ValueError for an unknown value."""
    value = os.getenv(MEDIUM_DRAFTER_ENV, "").strip() or DEFAULT_MEDIUM_DRAFTER
    if value not in get_args(MediumDrafter):
        raise ValueError(f"{MEDIUM_DRAFTER_ENV} must be one of {', '.join(get_args(MediumDrafter))}, got {value!r}")
    return value


def token_policy_setting() -> str:
    """The adaptive arm's first-call token policy from NR_TOKEN_POLICY (same setting as POST /ask;
    unset = route_cap). Raises ValueError for an unknown value."""
    value = os.getenv(TOKEN_POLICY_ENV, "").strip() or DEFAULT_TOKEN_POLICY
    if value not in get_args(TokenPolicy):
        raise ValueError(f"{TOKEN_POLICY_ENV} must be one of {', '.join(get_args(TokenPolicy))}, got {value!r}")
    return value


def run_benchmark(rows: list[dict], gateways: dict[str, Gateway], *, retriever, tools=TOOLS,
                  truncation_retry: str = DEFAULT_TRUNCATION_RETRY,
                  medium_drafter: str = DEFAULT_MEDIUM_DRAFTER,
                  token_policy: str = DEFAULT_TOKEN_POLICY) -> list[dict]:
    """Both arms on every row (adaptive first, then baseline), then scoring. truncation_retry
    and medium_drafter apply to the adaptive arm only; the baseline keeps its one-call,
    512-token plan."""
    results = []
    for row in rows:
        for arm in ARMS:
            adaptive = arm == "adaptive"
            out = run_arm(arm, gateways[arm], row["question"], retriever=retriever, tools=tools,
                          truncation_retry=truncation_retry if adaptive else DEFAULT_TRUNCATION_RETRY,
                          medium_drafter=medium_drafter if adaptive else DEFAULT_MEDIUM_DRAFTER,
                          token_policy=token_policy if adaptive else DEFAULT_TOKEN_POLICY)
            s = score_eval.score_answer(row, answer=out.answer, released=out.released)  # after inference
            results.append({
                "row_id": row["id"], "split": row["split"], "difficulty": row["difficulty"], "task": row["task"],
                **asdict(out),
                "score": {"correct": s.correct, "answered": s.answered, "status": s.status,
                          "reason": s.reason, "extracted": s.extracted},
            })
    return results


def _rate(num: int, den: int):
    return round(num / den, 4) if den else UNAVAILABLE


def _priced(rec: dict) -> float:
    """A record's known charges (records written before priced_cost_usd were fully priced)."""
    if "priced_cost_usd" in rec:
        return rec["priced_cost_usd"]
    return rec["cost_usd"] or 0.0


def fmt_cost_cell(d: dict) -> str:
    """cost_usd for the text table; an incomplete estimate is never shown as a number alone."""
    if d.get("cost_usd") is None:
        return f"incomplete:{d.get('priced_cost_usd', 0.0)}+?"
    return str(d["cost_usd"])


def summarize(results: list[dict]) -> dict:
    arms = {}
    for arm in ARMS:
        rs = [r for r in results if r["arm"] == arm]
        n = len(rs)
        correct = sum(r["score"]["correct"] for r in rs)
        answered = sum(r["score"]["answered"] for r in rs)
        lat = [r["latency_ms"] for r in rs]
        arms[arm] = {
            "questions": n, "correct": correct, "answered": answered,
            "accuracy": _rate(correct, n),
            "coverage": _rate(answered, n),
            "accuracy_when_answered": _rate(correct, answered),
            "ambiguous": sum(r["score"]["status"] == "ambiguous" for r in rs),
            "latency_ms_mean": round(statistics.fmean(lat), 3) if lat else UNAVAILABLE,
            "latency_ms_median": round(statistics.median(lat), 3) if lat else UNAVAILABLE,
            "model_calls": sum(r["model_calls"] for r in rs),
            "input_tokens": sum(r["input_tokens"] for r in rs),
            "output_tokens": sum(r["output_tokens"] for r in rs),
            "output_tokens_charged": sum(r["output_tokens_charged"] for r in rs),
            # None = incomplete: some call's cost is unknown. priced_cost_usd is the
            # known-cost subtotal; unpriced_models (missing rates) and
            # usage_unavailable_models (missing provider usage) say why.
            "cost_usd": (round(sum(r["cost_usd"] for r in rs), 8)
                         if all(r["cost_usd"] is not None for r in rs) else None),
            "priced_cost_usd": round(sum(_priced(r) for r in rs), 8),
            "unpriced_models": sorted({m for r in rs for m in r.get("unpriced_models") or []}),
            "usage_unavailable_models": sorted({m for r in rs for m in r.get("usage_unavailable_models") or []}),
            "escalations": sum(r["escalations"] for r in rs),
            # Audit of provider-reported truncation (records written before finish_reasons count 0).
            "length_limited_calls": sum(f == "length" for r in rs for f in r.get("finish_reasons") or []),
            "length_limited_released": sum(bool(r.get("released_length_limited")) for r in rs),
            "statuses": dict(Counter(r["status"] for r in rs)),
        }
    by_row: dict[str, dict] = {}
    for r in results:
        by_row.setdefault(r["row_id"], {})[r["arm"]] = r["score"]["correct"]
    paired = Counter()
    for v in by_row.values():
        a, b = v.get("adaptive", False), v.get("always_large", False)
        paired["both_correct" if a and b else "adaptive_only" if a else "baseline_only" if b else "neither"] += 1
    return {"arms": arms, "paired": {k: paired.get(k, 0) for k in
                                     ("both_correct", "adaptive_only", "baseline_only", "neither")}}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def provenance() -> dict:
    data_bytes = dataset.DATA.read_bytes()
    status = _git("status", "--porcelain")
    return {
        "code_revision": _git("rev-parse", "HEAD") or "unknown",
        "code_dirty": (bool(status) if status is not None else "unknown"),
        "dataset_commit": _git("log", "-1", "--format=%H", "--", "data/eval/questions.jsonl") or "unknown",
        "dataset_sha256": hashlib.sha256(data_bytes).hexdigest(),
    }


def write_run(results: list[dict], meta: dict, runs_dir: Path = RUNS_DIR) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_dir / f"{stamp}-{meta['mode']}-{meta['split']}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"run_id": run_dir.name, **r}, ensure_ascii=False) + "\n")
    summary = {"run_id": run_dir.name, **meta, **summarize(results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def build_meta(mode: str, split: str, rows: list[dict], gateways: dict[str, Gateway],
               truncation_retry: str = DEFAULT_TRUNCATION_RETRY,
               medium_drafter: str = DEFAULT_MEDIUM_DRAFTER,
               token_policy: str = DEFAULT_TOKEN_POLICY) -> dict:
    gw = gateways["adaptive"]
    return {
        "mode": mode,
        "fixture": mode == "offline",
        "note": ("OFFLINE FIXTURE RUN: model replies, token counts and costs are scripted fixture data; "
                 "only the pipeline mechanics and local latency are real." if mode == "offline"
                 else "Live run against the configured provider."),
        "split": split,
        "selected_ids": [r["id"] for r in rows],
        "models": {tier: spec.model for tier, spec in gw.settings.tiers.items()},
        "generation": {
            "temperature": TEMPERATURE,
            "adaptive_budgets": {k: v.model_dump() for k, v in BUDGETS.items()},
            # The adaptive arm uses route()'s default answer length; long-form questions
            # ("why", "explain", a story...) get at least LONG_FORM_MIN_CAP per answer call.
            "adaptive_answer_length": {"mode": DEFAULT_ANSWER_LENGTH, "long_form_min_cap": LONG_FORM_MIN_CAP},
            # After a first answer cut off at its cap: "escalate" (original) or the opt-in
            # "same_model_larger_cap" (one same-model retry with up to retry_cap tokens).
            "adaptive_truncation_retry": {"policy": truncation_retry, "retry_cap": TRUNCATION_RETRY_CAP,
                                          "setting": TRUNCATION_RETRY_ENV},
            # Who drafts an eligible Auto medium route: "medium" (original) or the opt-in
            # "price_dominant" (neuroroute.drafter; per-row reason in results drafter_reason).
            "adaptive_medium_drafter": {"policy": medium_drafter, "setting": MEDIUM_DRAFTER_ENV},
            # How the first answer call is sized: "route_cap" (original) or the opt-in
            # "adaptive_first_call" (per-row workload/explanation in results first_call_*).
            "adaptive_token_policy": {"policy": token_policy, "setting": TOKEN_POLICY_ENV,
                                      "multi_step_first_cap": MULTI_STEP_FIRST_CAP,
                                      "complex_first_cap": COMPLEX_FIRST_CAP},
            "baseline": {"tier": BASELINE_TIER, "max_model_calls": 1, "max_tokens": BASELINE_MAX_TOKENS},
        },
        "arms": {"adaptive": "NeuroRoute POST /ask path",
                 "always_large": "always-large with matched tools"},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **provenance(),
    }


def format_table(summary: dict) -> str:
    keys = ["accuracy", "coverage", "accuracy_when_answered", "ambiguous", "latency_ms_mean", "latency_ms_median",
            "model_calls", "input_tokens", "output_tokens", "output_tokens_charged", "cost_usd", "escalations",
            "length_limited_calls", "length_limited_released"]
    lines = [f"{'metric':24}{'adaptive':>16}{'always_large':>16}"]
    arms = summary["arms"]
    for k in keys:
        a, b = ((fmt_cost_cell(arms[x]) if k == "cost_usd" else str(arms[x][k])) for x in ("adaptive", "always_large"))
        lines.append(f"{k:24}{a:>16}{b:>16}")
    why = []
    for key, label in (("unpriced_models", "no configured rates"), ("usage_unavailable_models", "usage unavailable")):
        models = sorted({m for x in ("adaptive", "always_large") for m in arms[x].get(key) or []})
        if models:
            why.append(f"{label}: {', '.join(models)}")
    if why or any(arms[x].get("cost_usd") is None for x in ("adaptive", "always_large")):
        lines.append(f"cost incomplete ({'; '.join(why) or 'unknown charges'}); 'incomplete:X+?' = known-cost "
                     f"subtotal X plus unknown charges, so costs are not comparable")
    p = summary["paired"]
    lines.append(f"paired: both {p['both_correct']}, adaptive only {p['adaptive_only']}, "
                 f"baseline only {p['baseline_only']}, neither {p['neither']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired benchmark: adaptive vs always-large with matched tools.")
    ap.add_argument("--mode", choices=("offline", "live"), default="offline")
    ap.add_argument("--split", choices=("dev", "heldout"), default="dev")
    ap.add_argument("--limit", type=_positive_int, default=None,
                    help="first N selected rows (file order); a positive integer, omit for the whole split")
    ap.add_argument("--ids", default=None, help="comma-separated row ids")
    ap.add_argument("--confirm-live", action="store_true", help="required for --mode live (real API calls)")
    ap.add_argument("--allow-heldout", action="store_true", help="required for --split heldout")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)

    if args.split == "heldout" and not args.allow_heldout:
        print("held-out evaluation needs --allow-heldout (run it once per frozen configuration)")
        return 2
    if args.mode == "live" and not args.confirm_live:
        print("live mode makes real provider calls; pass --confirm-live to proceed")
        return 2
    try:
        truncation_retry = truncation_retry_setting()
        medium_drafter = medium_drafter_setting()
        token_policy = token_policy_setting()
    except ValueError as e:
        print(e)
        return 2
    rows = select_rows(dataset.load_jsonl(dataset.DATA), args.split, args.limit,
                       args.ids.split(",") if args.ids else None)
    if args.mode == "offline":
        settings = Settings(groq_api_key="offline-fixture")
        gateways = {arm: Gateway(OfflineFixtureProvider(settings), settings) for arm in ARMS}
    else:
        from neuroroute.models.gateway import default_gateway
        gw = default_gateway()
        gateways = {arm: gw for arm in ARMS}
    retriever = LocalRetriever().retrieve
    results = run_benchmark(rows, gateways, retriever=retriever, truncation_retry=truncation_retry,
                            medium_drafter=medium_drafter, token_policy=token_policy)
    meta = build_meta(args.mode, args.split, rows, gateways, truncation_retry, medium_drafter, token_policy)
    run_dir = write_run(results, meta, args.runs_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if meta["fixture"]:
        print(meta["note"])
    print(f"{len(rows)} {args.split} rows x {len(ARMS)} arms -> {run_dir}")
    print(format_table(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
