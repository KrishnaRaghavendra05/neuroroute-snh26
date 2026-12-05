"""Day 1: exercise all three tiers on one input.

Usage:  py scripts/smoke_tiers.py "What is 17 * 23?"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute.models.gateway import default_gateway  # noqa: E402
from neuroroute.schemas import TIERS  # noqa: E402


def main() -> int:
    q = " ".join(sys.argv[1:]) or "In one sentence: why is the sky blue?"
    gw = default_gateway()
    print(f"Q: {q}\n")
    failed = 0
    for tier in TIERS:
        r = gw.generate(tier, q, max_tokens=200)
        cost = (f"est ${r.cost_usd:.6f}" if r.cost_usd is not None else
                "cost unknown (unpriced model)" if r.cost_unknown_reason == "missing_rates" else
                "cost unknown (usage unavailable)")
        head = f"[{tier:6}] {r.model}  {r.latency_ms:7.0f} ms  " \
               f"{r.input_tokens}+{r.output_tokens} tok  {cost}"
        print(head)
        if r.ok:
            print("  " + r.text.strip().replace("\n", "\n  ") + "\n")
        else:
            failed += 1
            print(f"  ERROR {r.error}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
