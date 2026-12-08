#!/usr/bin/env python3
"""Train QPBLoRA through PARM's unchanged ARM training entry point."""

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

from qpblora import install_qpblora_patch  # noqa: E402


def cli_value(name: str) -> str | None:
    prefix = f"--{name}="
    for index, value in enumerate(sys.argv[1:]):
        if value.startswith(prefix):
            return value[len(prefix) :]
        if value == f"--{name}" and index + 2 <= len(sys.argv) - 1:
            return sys.argv[index + 2]
    return None


def write_method_metadata(output_dir: Path, runtime_seconds: float) -> None:
    payload = {
        "schema_version": 1,
        "method": "QPBLoRA",
        "baseline": "PARM/PBLoRA",
        "formula": "W2(alpha)=alpha@W_objective + mix_scale*4*alpha_0*alpha_1*W_mix",
        "endpoint_preserving": True,
        "interaction_initialization": "zeros",
        "objective_order": ["harmlessness", "helpfulness"],
        "train_wall_seconds": runtime_seconds,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
    }
    for directory in (output_dir, output_dir / "final_checkpoint"):
        if directory.is_dir():
            (directory / "qpblora_method.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )


def main() -> None:
    install_qpblora_patch()
    output = cli_value("output_dir")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
    if output:
        write_method_metadata(Path(output), time.perf_counter() - started)


if __name__ == "__main__":
    main()
