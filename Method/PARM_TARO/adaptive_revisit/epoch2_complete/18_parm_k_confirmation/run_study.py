#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from study import DEFAULT_OUT, analyze, diagnose_static_mismatch, generate, gpu_check, prepare, report, score, smoke_generation, train

PHASES = ("prepare", "gpu-check", "diagnose-static", "smoke-generate", "train", "generate", "reward", "cost", "analyze", "report")
FULL_PHASES = ("train", "smoke-generate", "generate", "reward", "cost", "analyze", "report")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Phase 18 PARM-feature × intervention-budget confirmation")
    result.add_argument("--phase", choices=(*PHASES, "all"), required=True)
    result.add_argument("--study-mode", choices=("confirmation", "exploratory"), default="confirmation")
    result.add_argument("--confirmation-manifest", "--data-manifest", dest="confirmation_manifest", type=Path, default=DEFAULT_OUT / "confirmation_manifest.json")
    result.add_argument("--output", type=Path, default=DEFAULT_OUT)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--min-free-mib", type=int, default=15000)
    result.add_argument("--bootstrap-replicates", type=int, default=5000)
    return result


def run_child(phase: str, args: argparse.Namespace) -> None:
    command = [
        sys.executable, str(Path(__file__).resolve()), "--phase", phase,
        "--confirmation-manifest", str(args.confirmation_manifest.resolve()),
        "--study-mode", args.study_mode,
        "--output", str(args.output.resolve()), "--min-free-mib", str(args.min_free_mib),
        "--bootstrap-replicates", str(args.bootstrap_replicates),
    ]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)


def main() -> int:
    args = parser().parse_args()
    args.output = args.output.resolve()
    args.confirmation_manifest = args.confirmation_manifest.resolve()
    if args.phase == "all":
        prepared = prepare(args.output, args.confirmation_manifest, args.study_mode)
        print(json.dumps({"prepare": prepared}, indent=2), flush=True)
        if prepared["status"] != "READY":
            print(
                "DATA_GATE_BLOCKED: CONFIRMATION_PROMPTS_UNAVAILABLE. "
                "This is not a GPU detection failure; GPU/NVML was intentionally not queried. "
                "Run --phase gpu-check to test CUDA independently.",
                flush=True,
            )
            return 2
        for phase in FULL_PHASES:
            run_child(phase, args)
        return 0
    if args.phase == "prepare":
        result = prepare(args.output, args.confirmation_manifest, args.study_mode)
    elif args.phase == "gpu-check":
        result = gpu_check()
    elif args.phase == "diagnose-static":
        result = diagnose_static_mismatch(args.output, args.min_free_mib)
    elif args.phase == "smoke-generate":
        result = smoke_generation(args.output, args.min_free_mib)
    elif args.phase == "train":
        result = train(args.output, args.resume, args.min_free_mib)
    elif args.phase == "generate":
        result = generate(args.output, args.resume, args.min_free_mib)
    elif args.phase == "reward":
        result = score(args.output, "reward", args.resume, args.min_free_mib)
    elif args.phase == "cost":
        result = score(args.output, "cost", args.resume, args.min_free_mib)
    elif args.phase == "analyze":
        result = analyze(args.output, args.bootstrap_replicates)
    else:
        result = report(args.output)
    print(json.dumps({args.phase: result}, indent=2), flush=True)
    if args.phase in {"prepare", "gpu-check"}:
        return 0
    return 0 if result.get("status") in {"READY", "COMPLETE", "PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
