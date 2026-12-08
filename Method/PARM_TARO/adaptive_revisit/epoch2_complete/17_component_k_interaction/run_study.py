#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from study import analyze, build_onpolicy_values, generate, generate_onpolicy_labels, prepare, report, score, score_onpolicy_labels, train

PHASES = ("prepare", "train", "generate", "reward", "cost", "label-generate", "label-reward", "label-cost", "label-values", "analyze", "report")


def run_child(phase: str, args: argparse.Namespace) -> None:
    command = [sys.executable, str(Path(__file__).resolve()), "--mode", args.mode, "--phase", phase, "--min-free-mib", str(args.min_free_mib)]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--phase", choices=(*PHASES, "all", "analysis-only"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=15000)
    args = parser.parse_args()
    if args.phase == "all":
        for phase in PHASES:
            run_child(phase, args)
        result = {"status": "COMPLETE", "mode": args.mode, "phases": list(PHASES)}
    elif args.phase == "analysis-only":
        result = analyze(args.mode)
        report()
    elif args.phase == "prepare":
        result = prepare(args.mode)
    elif args.phase == "train":
        result = train(args.mode, args.resume)
    elif args.phase == "generate":
        result = generate(args.mode, args.resume, args.min_free_mib)
    elif args.phase == "reward":
        result = score(args.mode, "reward", args.resume, args.min_free_mib)
    elif args.phase == "cost":
        result = score(args.mode, "cost", args.resume, args.min_free_mib)
    elif args.phase == "label-generate":
        result = generate_onpolicy_labels(args.mode, args.resume, args.min_free_mib)
    elif args.phase == "label-reward":
        result = score_onpolicy_labels(args.mode, "reward", args.resume, args.min_free_mib)
    elif args.phase == "label-cost":
        result = score_onpolicy_labels(args.mode, "cost", args.resume, args.min_free_mib)
    elif args.phase == "label-values":
        result = build_onpolicy_values(args.mode)
    elif args.phase == "analyze":
        result = analyze(args.mode)
    else:
        result = report()
    print(json.dumps({args.phase: result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
