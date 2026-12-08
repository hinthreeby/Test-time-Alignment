#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from diagnosis import (
    analyze,
    analyze_router_quality,
    build_diagnostic_states,
    build_state_values,
    generate_all_k,
    prepare,
    report,
    score_generation,
    score_state_rollouts,
)


PHASES = (
    "prepare",
    "generate",
    "reward",
    "cost",
    "states",
    "state_reward",
    "state_cost",
    "values",
    "router_quality",
    "analyze",
    "report",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=(*PHASES, "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=15000)
    args = parser.parse_args()
    phases = PHASES if args.phase == "all" else (args.phase,)
    for phase in phases:
        if phase == "prepare":
            result = prepare()
        elif phase == "generate":
            result = generate_all_k(resume=args.resume, min_free_mib=args.min_free_mib)
        elif phase in {"reward", "cost"}:
            result = score_generation(phase, resume=args.resume, min_free_mib=min(args.min_free_mib, 10000))
        elif phase == "states":
            result = build_diagnostic_states(resume=args.resume, min_free_mib=args.min_free_mib)
        elif phase == "state_reward":
            result = score_state_rollouts("reward", resume=args.resume, min_free_mib=min(args.min_free_mib, 10000))
        elif phase == "state_cost":
            result = score_state_rollouts("cost", resume=args.resume, min_free_mib=min(args.min_free_mib, 10000))
        elif phase == "values":
            result = build_state_values()
        elif phase == "router_quality":
            result = analyze_router_quality()
        elif phase == "analyze":
            result = analyze()
        elif phase == "report":
            result = report()
        print(json.dumps({phase: result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

