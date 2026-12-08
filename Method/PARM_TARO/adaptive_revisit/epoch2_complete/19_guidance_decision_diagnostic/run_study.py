#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from study import DEFAULT_OUT, DEFAULT_SOURCE, analyze, generate, prepare, report, score


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 19 exploratory guidance-decision and counterfactual audit")
    p.add_argument("--phase", choices=("prepare", "smoke", "generate", "reward", "cost", "analyze", "report", "all"), required=True)
    p.add_argument("--study-mode", choices=("exploratory",), default="exploratory")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--resume", action="store_true", help="Validate and reuse completed state, rollout, and score caches")
    p.add_argument("--min-free-mib", type=int, default=15000)
    p.add_argument("--bootstrap-replicates", type=int, default=5000)
    return p


def main() -> int:
    args = parser().parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if args.min_free_mib <= 0:
        raise ValueError("--min-free-mib must be positive")
    if args.bootstrap_replicates < 5000:
        raise ValueError("--bootstrap-replicates must be at least 5000")
    phases = ("prepare", "smoke", "generate", "reward", "cost", "analyze", "report") if args.phase == "all" else (args.phase,)
    for phase in phases:
        if phase == "prepare":
            result = prepare(out, source)
        elif phase == "smoke":
            result = generate(out, source, args.min_free_mib, smoke=True)
        elif phase == "generate":
            result = generate(out, source, args.min_free_mib)
        elif phase in ("reward", "cost"):
            result = score(out, source, phase, args.min_free_mib)
        elif phase == "analyze":
            result = analyze(out, source, args.bootstrap_replicates)
        else:
            result = report(out)
        print(json.dumps({phase: result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
