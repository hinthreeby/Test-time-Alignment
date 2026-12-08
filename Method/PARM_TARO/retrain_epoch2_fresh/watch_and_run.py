#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for entry in (ROOT / "Method/PARM_TARO", ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from PARM_TARO.retrain_epoch2_fresh.config import PYTHON, ROOT


def free_mib() -> int:
    value = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    return int(value.strip())


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--min-free-mib", type=int, default=6000); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    while free_mib() < args.min_free_mib:
        print(f"Waiting: {free_mib()} MiB free; need {args.min_free_mib} MiB", flush=True); time.sleep(30)
    command = [str(PYTHON), str(Path(__file__).with_name("run_retrain.py")), "--phase", "train", "--min-free-mib", str(args.min_free_mib)]
    if args.resume: command.append("--resume")
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__": raise SystemExit(main())

