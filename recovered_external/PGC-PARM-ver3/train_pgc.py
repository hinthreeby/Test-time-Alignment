#!/usr/bin/env python3
"""Train conflict-gated PGC-PARM v3 via the original PARM entrypoint."""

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

from pgc_trainer import install_pgc_patch  # noqa: E402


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
    strength = float(os.environ.get("PGC_STRENGTH", "0.25"))
    max_injected_ratio = float(os.environ.get("PGC_MAX_INJECTED_RATIO", "0.05"))
    install_pgc_patch(
        mu=mu,
        strength=strength,
        max_injected_ratio=max_injected_ratio,
    )
    output = cli_value("output_dir")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        payload = {
            "schema_version": 1,
            "method": "CG-PGC-PARM",
            "version": 3,
            "baseline": "PARM/PBLoRA",
            "main_gradient": "linear preference-weighted PARM loss",
            "auxiliary_gradient": "STCH(mu=0.1)",
            "correction": (
                "d=g_stch-g_linear; drop d when dot(d,g_linear)<=0; "
                "otherwise weight by positive cosine and cap injected norm"
            ),
            "strength": strength,
            "max_injected_ratio": max_injected_ratio,
            "additional_trainable_parameters": 0,
            "additional_forward_passes": 0,
            "backward_passes_per_microbatch": 2,
            "additional_inference_compute": 0,
            "train_wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
        }
        for directory in (Path(output), Path(output) / "final_checkpoint"):
            if directory.is_dir():
                (directory / "pgc_method.json").write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    main()
