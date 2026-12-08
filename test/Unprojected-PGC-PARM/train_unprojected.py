#!/usr/bin/env python3
"""Train the unprojected PARM-to-STCH correction control."""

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

from unprojected_trainer import install_unprojected_patch  # noqa: E402


def cli_value(name: str) -> str | None:
    flag = f"--{name}"
    values = sys.argv[1:]
    for index, value in enumerate(values):
        if value.startswith(flag + "="):
            return value.split("=", 1)[1]
        if value == flag and index + 1 < len(values):
            return values[index + 1]
    return None


def main() -> None:
    mu = 0.1
    strength = float(os.environ.get("UNPROJECTED_STRENGTH", "0.25"))
    install_unprojected_patch(mu=mu, strength=strength)
    output = cli_value("output_dir")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        payload = {
            "schema_version": 1,
            "method": "Unprojected-PGC-PARM",
            "method_id": "UNPROJECTED_BLEND",
            "backbone": "PARM/PBLoRA",
            "gradient_rule": "g_linear + lambda * (g_stch - g_linear)",
            "stch_mu": mu,
            "ideal_point": [0.0, 0.0],
            "correction_strength": strength,
            "projection_enabled": False,
            "additional_trainable_parameters": 0,
            "additional_inference_compute": 0,
            "backward_passes_per_microbatch": 2,
            "train_wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        }
        for directory in (Path(output), Path(output) / "final_checkpoint"):
            if directory.is_dir():
                (directory / "method.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()

