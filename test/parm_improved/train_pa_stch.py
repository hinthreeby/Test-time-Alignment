#!/usr/bin/env python3
"""Train PA-STCH through PARM's original entrypoint."""

from __future__ import annotations

import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch

METHOD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"
TRAINING_ROOT = PARM_ROOT / "code" / "training"
for path in (METHOD_ROOT / "src", PARM_ROOT / "peft" / "src", TRAINING_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pa_stch_trainer import install_pa_stch_patch  # noqa: E402


def cli_value(name: str) -> str | None:
    flag = f"--{name}"
    for index, value in enumerate(sys.argv[1:]):
        if value.startswith(flag + "="):
            return value.split("=", 1)[1]
        if value == flag and index + 2 <= len(sys.argv[1:]):
            return sys.argv[1:][index + 1]
    return None


def main() -> None:
    mu = 0.1
    power = float(os.environ.get("PA_STCH_POWER", "1"))
    install_pa_stch_patch(mu=mu, power=power)
    output = cli_value("output_dir")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        payload = {
            "schema_version": 1,
            "method": "PA-STCH",
            "baseline": "PARM/PBLoRA",
            "formula": "(1-g)*L_linear + g*stopgrad(|L_linear|/|L_STCH|)*L_STCH",
            "gate": "g(alpha)=alpha_safe**power",
            "mu": mu,
            "power": power,
            "scale_matching": "detached per-microbatch loss-magnitude ratio; training data only",
            "additional_trainable_parameters": 0,
            "additional_forward_passes": 0,
            "additional_inference_compute": 0,
            "train_wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
        }
        for directory in (Path(output), Path(output) / "final_checkpoint"):
            if directory.is_dir():
                (directory / "pa_stch_method.json").write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    main()
