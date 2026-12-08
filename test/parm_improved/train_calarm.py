#!/usr/bin/env python3
"""Train Cal-ARM through PARM's original entrypoint."""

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
for path in (METHOD_ROOT / "src", PARM_ROOT / "peft" / "src", PARM_ROOT / "code" / "training"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from calarm_trainer import install_calarm_patch  # noqa: E402


if __name__ == "__main__":
    output_dir = Path(sys.argv[sys.argv.index("--output_dir") + 1].split("=", 1)[-1]) if "--output_dir" in sys.argv else None
    for argument in sys.argv:
        if argument.startswith("--output_dir="):
            output_dir = Path(argument.split("=", 1)[1])
    started = time.monotonic()
    install_calarm_patch()
    runpy.run_path(str(PARM_ROOT / "code" / "training" / "train_pref_arm.py"), run_name="__main__")
    if output_dir is not None:
        metadata = {
            "schema_version": 1,
            "method": "Cal-ARM",
            "baseline": "PARM/PBLoRA",
            "pairwise_term": "unchanged summed-logp ARM",
            "implicit_reward": "beta*(logp_adapter-logp_adapter_disabled_base)",
            "calibration_targets": {"preferred": 0.5, "rejected": -0.5},
            "calibration_coefficient": 1.0,
            "additional_trainable_parameters": 0,
            "additional_forward_passes_per_microbatch": 1,
            "additional_inference_compute": 0,
            "train_wall_seconds": time.monotonic() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
        }
        (output_dir / "calarm_method.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

