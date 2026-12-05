"""EXPERIMENT (dev split only): the adaptive arm under two truncation-retry policies.

    py scripts/retry_experiment.py --ids dev-a,dev-b,...                       # offline fixture
    py scripts/retry_experiment.py --ids dev-a,dev-b,... --mode live --confirm-live

Policies (router.route truncation_retry):
  current    "escalate": a first answer cut off at its cap escalates to the next stronger
             model with the route's own per-call cap (the evaluated configuration).
  candidate  "same_model_larger_cap": one retry on the same model with up to 512 tokens,
             total budget raised up front, same call ceiling; every other rejection escalates.

Both policies use the same models, prices, retriever, calculator, scorer and question
order; per question the current policy runs first, then the candidate. Only the question
text reaches inference; scoring happens after both runs of a question. No always-large
calls. Held-out rows are refused. Results go to runs/<stamp>-<mode>-dev-retryexp-<hex>/.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark as bm  # noqa: E402
import score_eval  # noqa: E402
import validate_eval as dataset  # noqa: E402
from neuroroute.config import RUNS_DIR, Settings  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402
from neuroroute.models.gateway import Gateway  # noqa: E402
from neuroroute.router import TRUNCATION_RETRY_CAP  # noqa: E402
from neuroroute.tools.retrieval import LocalRetriever  # noqa: E402

POLICIES = {"current": "escalate", "candidate": "same_model_larger_cap"}


def truncation_recovered(rec: dict) -> bool:
    """First call cut off by the provider, and the request still released an answer."""
    return bool(rec["finish_reasons"]) and rec["finish_reasons"][0] == "length" and rec["released"]


def run(rows: list[dict], gw: Gateway) -> list[dict]:
    retriever = LocalRetriever().retrieve
    out = []
    for row in rows:
        pair = []
        for policy, setting in POLICIES.items():
            o = bm.run_arm("adaptive", gw, row["question"], retriever=retriever, tools=bm.TOOLS,
                           truncation_retry=setting)
            pair.append((policy, setting, o))
        for policy, setting, o in pair:  # scored only after both policies ran on this question
            s = score_eval.score_answer(row, answer=o.answer, released=o.released)
            out.append({"row_id": row["id"], "split": row["split"], "difficulty": row["difficulty"],
                        "task": row["task"], "policy": policy, "truncation_retry": setting, **asdict(o),
                        "score": {"correct": s.correct, "answered": s.answered, "status": s.status,
                                  "reason": s.reason, "extracted": s.extracted}})
    return out


def summarize(results: list[dict]) -> dict:
    by = {}
    for policy in POLICIES:
        rs = [r for r in results if r["policy"] == policy]
        st = Counter(r["score"]["status"] for r in rs)
        costs = [r["cost_usd"] for r in rs]
        by[policy] = {
            "questions": len(rs), "correct": st["correct"], "wrong_released": st["incorrect"] + st["ambiguous"],
            "ambiguous": st["ambiguous"], "unanswered": st["unanswered"],
            "truncation_recoveries": sum(truncation_recovered(r) for r in rs),
            "first_call_truncated": sum(bool(r["finish_reasons"]) and r["finish_reasons"][0] == "length" for r in rs),
            "length_limited_calls": sum(f == "length" for r in rs for f in r["finish_reasons"]),
            "model_calls": sum(r["model_calls"] for r in rs), "escalations": sum(r["escalations"] for r in rs),
            "output_tokens": sum(r["output_tokens"] for r in rs),
            "cost_usd": round(sum(costs), 8) if all(c is not None for c in costs) else None,
            "priced_cost_usd": round(sum(r["priced_cost_usd"] for r in rs), 8),
            "latency_ms_median": round(statistics.median(r["latency_ms"] for r in rs), 3) if rs else None,
            "stop_codes": dict(Counter(r["stop_code"] for r in rs)),
        }
    return by


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", required=True, help="comma-separated DEV row ids, run in this order")
    ap.add_argument("--mode", choices=("offline", "live"), default="offline")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)
    if args.mode == "live" and not args.confirm_live:
        print("live mode makes real provider calls; pass --confirm-live")
        return 2
    ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    rows_by_id = {r["id"]: r for r in dataset.load_jsonl(dataset.DATA)}
    bad = [i for i in ids if i not in rows_by_id or rows_by_id[i]["split"] != "dev"]
    if bad or len(set(ids)) != len(ids):
        print(f"ids must be unique DEV rows; refused: {bad or 'duplicates'}")
        return 2
    rows = [rows_by_id[i] for i in ids]
    if args.mode == "offline":
        settings = Settings(groq_api_key="offline-fixture")
        gw = Gateway(OfflineFixtureProvider(settings), settings)
    else:
        from neuroroute.models.gateway import default_gateway
        gw = default_gateway()
    results = run(rows, gw)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.runs_dir / f"{stamp}-{args.mode}-dev-retryexp-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"run_id": run_dir.name, **r}, ensure_ascii=False) + "\n")
    meta = {"run_id": run_dir.name, "experiment": "truncation retry: escalate vs same_model_larger_cap",
            "mode": args.mode, "fixture": args.mode == "offline", "split": "dev", "selected_ids": ids,
            "policies": POLICIES, "truncation_retry_cap": TRUNCATION_RETRY_CAP, "answer_length": "auto",
            "order": "per question: current, then candidate; scored after both",
            "models": {t: s.model for t, s in gw.settings.tiers.items()},
            "prices_per_million": {s.model: [s.price_in, s.price_out] for s in gw.settings.tiers.values()},
            "temperature": bm.TEMPERATURE, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **bm.provenance()}
    summary = {**meta, "policies_summary": summarize(results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} dev rows x {len(POLICIES)} policies -> {run_dir}")
    print(json.dumps(summary["policies_summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
