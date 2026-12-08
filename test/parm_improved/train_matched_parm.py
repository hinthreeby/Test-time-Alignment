#!/usr/bin/env python3
"""Run an unchanged, budget-matched PARM baseline while persisting its curve."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


METHOD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"
for path in (METHOD_ROOT / "src", PARM_ROOT / "peft" / "src", PARM_ROOT / "code" / "training"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dap_trainer import install_state_persistence  # noqa: E402


if __name__ == "__main__":
    install_state_persistence()
    runpy.run_path(str(PARM_ROOT / "code" / "training" / "train_pref_arm.py"), run_name="__main__")
