#!/usr/bin/env python3
"""Train condition-aware PPCG through PARM's original entrypoint."""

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
TRAINING_ROOT = PARM_ROOT / "code" / "training"
for path in (METHOD_ROOT / "src", PARM_ROOT / "peft" / "src", TRAINING_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ppcg_trainer import install_ppcg_patch  # noqa: E402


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
    install_ppcg_patch(
        shared_rank=int(cli_value("lora_r") or "4"),
        condition_aware=True,
    )
    output = cli_value("output_dir")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        payload = {
            "schema_version": 1,
            "method": "CA-PPCG-PARM",
            "baseline": "PARM/PBLoRA",
            "changed_component": "shared-branch gradient only",
            "formula": "apply endpoint-scaled PPCG only when cosine <= -2||gs||||gh||/(||gs||^2+||gh||^2)",
            "additional_trainable_parameters": 0,
            "additional_forward_passes": 0,
            "additional_backward_vector_products_per_microbatch": 2,
            "additional_inference_compute": 0,
            "train_wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
        }
        for directory in (Path(output), Path(output) / "final_checkpoint"):
            if directory.is_dir():
                (directory / "ca_ppcg_method.json").write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    main()
