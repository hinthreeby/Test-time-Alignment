#!/usr/bin/env python3
"""Train DAP-PARM through PARM's original ARM entry point."""

from __future__ import annotations

import json
import runpy
import sys
import time
from pathlib import Path

import torch


METHOD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"
PEFT_SRC = PARM_ROOT / "peft" / "src"
TRAINING_ROOT = PARM_ROOT / "code" / "training"
for path in (METHOD_ROOT / "src", PEFT_SRC, TRAINING_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dap_trainer import AnnealedPreferenceSchedule, install_dap_patch  # noqa: E402


def cli_value(name: str) -> str | None:
    flag = f"--{name}"
    for index, value in enumerate(sys.argv[1:]):
        if value.startswith(flag + "="):
            return value.split("=", 1)[1]
        if value == flag and index + 2 <= len(sys.argv) - 1:
            return sys.argv[index + 2]
    return None


def main() -> None:
    max_steps = int(cli_value("max_steps") or "-1")
    output = cli_value("output_dir")
    if max_steps < 2:
        raise ValueError("DAP requires an explicit --max_steps >= 2 for a reproducible schedule")
    schedule = AnnealedPreferenceSchedule(max_steps=max_steps)
    install_dap_patch(schedule)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        payload = {
            "schema_version": 1,
            "method": "DAP-PARM",
            "baseline": "PARM/PBLoRA",
            "changed_component": "training preference sampler only",
            "formula": "lambda_i(t)=u_i^p(t)/sum_j u_j^p(t)",
            "helpfulness_rays": list(schedule.helpfulness_rays),
            "min_exponent": schedule.min_exponent,
            "anneal_horizon": schedule.anneal_horizon,
            "max_steps": max_steps,
            "additional_trainable_parameters": 0,
            "additional_inference_compute": 0,
            "train_wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
        }
        for directory in (Path(output), Path(output) / "final_checkpoint"):
            if directory.is_dir():
                (directory / "dap_method.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

