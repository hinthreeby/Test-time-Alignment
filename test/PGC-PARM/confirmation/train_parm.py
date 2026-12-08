#!/usr/bin/env python3
"""Train an unchanged matched PARM baseline and persist its trainer state."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path


METHOD_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"
TRAINING_ROOT = PARM_ROOT / "code" / "training"
for path in (PARM_ROOT / "peft" / "src", TRAINING_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def install_state_persistence() -> None:
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_confirmation_persistence_installed", False):
        return
    original_train = PrefARMTrainer.train

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        metadata = {
            "schema_version": 1,
            "method": "PARM",
            "role": "matched confirmatory baseline",
            "seed": int(self.args.seed),
        }
        for directory in (output_dir, output_dir / "final_checkpoint"):
            if directory.is_dir():
                (directory / "confirmation_method.json").write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
        return result

    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._confirmation_persistence_installed = True


if __name__ == "__main__":
    install_state_persistence()
    runpy.run_path(str(TRAINING_ROOT / "train_pref_arm.py"), run_name="__main__")
