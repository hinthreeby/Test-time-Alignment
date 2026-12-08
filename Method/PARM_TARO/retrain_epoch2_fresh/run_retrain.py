#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for entry in (ROOT / "Method/Router_Apdative", ROOT / "Method/PARM_TARO", ROOT):
    if str(entry) not in sys.path: sys.path.insert(0, str(entry))

from PARM_TARO.retrain_epoch2_fresh.config import CHECKPOINTS, FINAL_CHECKPOINT, OUT, PYTHON, TARGET_STEPS, trainer_arguments
from PARM_TARO.retrain_epoch2_fresh.runtime import audit, latest_complete_checkpoint, preflight


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("preflight", "train", "audit"))
    parser.add_argument("--min-free-mib", type=int, default=6000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "preflight":
        print(json.dumps(preflight(args.min_free_mib), indent=2)); return 0
    if args.phase == "audit":
        print(json.dumps(audit(), indent=2)); return 0
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    free_bytes, _ = torch.cuda.mem_get_info(0)
    if free_bytes < args.min_free_mib * 1024**2: raise RuntimeError(f"Insufficient free VRAM: {free_bytes / 1024**2:.0f} MiB < {args.min_free_mib} MiB")
    record = OUT / "preflight.json"
    if not record.is_file() or json.loads(record.read_text()).get("status") != "PASS":
        raise RuntimeError("A passing --phase preflight is required before training")
    if FINAL_CHECKPOINT.exists():
        raise RuntimeError("Fresh run is already finalized; refusing overwrite")
    command = [str(PYTHON), str(Path(__file__).with_name("trainer_entry.py"))]
    if args.resume:
        checkpoint = latest_complete_checkpoint()
        if checkpoint is None: raise RuntimeError("--resume requested but no complete fresh-run checkpoint exists")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        restored = int(state["global_step"])
        print(json.dumps({"resume_checkpoint": str(checkpoint), "restored_global_step": restored, "target_total_steps": TARGET_STEPS, "remaining_steps": TARGET_STEPS-restored}, indent=2), flush=True)
        command += ["--resume-from-checkpoint", str(checkpoint)]
    elif any(CHECKPOINTS.glob("checkpoint-*")):
        raise RuntimeError("Fresh-run checkpoints exist; use --resume rather than restarting")
    command += ["--", *trainer_arguments()]
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())

