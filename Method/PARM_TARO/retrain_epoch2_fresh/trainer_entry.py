#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Method"))
sys.path.insert(0, str(ROOT))

from PARM_TARO.retrain_epoch2_fresh.config import CHECKPOINTS, EPOCH1_SNAPSHOT, FINAL_CHECKPOINT, LOGS, OUT, PARM_PEFT, PARM_TRAINING, REQUIRED_RESUME_FILES, TARGET_STEPS, TRAIN_DATA, TRAIN_LOG, VALIDATION_DATA
from PARM_TARO.retrain_epoch2_fresh.io_utils import atomic_json, copy_tree_atomic, sha256


class Tee:
    def __init__(self, terminal: Any, path: Path):
        self.terminal = terminal
        self.file = path.open("a", buffering=1, encoding="utf-8")
    def write(self, value: str) -> int:
        self.terminal.write(value); self.file.write(value); return len(value)
    def flush(self) -> None:
        self.terminal.flush(); self.file.flush()
    def isatty(self) -> bool:
        return self.terminal.isatty()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, TRAIN_LOG); sys.stderr = Tee(sys.stderr, TRAIN_LOG)
    work = OUT / "work"
    training = work / "training"; data = work / "data"
    training.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    for name, target in (("train.json", TRAIN_DATA), ("dev.json", VALIDATION_DATA)):
        link = data / name
        if link.is_symlink() or link.exists(): link.unlink()
        link.symlink_to(target)
    sys.path.insert(0, str(PARM_PEFT)); sys.path.insert(0, str(PARM_TRAINING))
    import torch
    import PARM_TARO.recovery.pblora_resume_entrypoint as recovery
    recovery.ROOT = ROOT / "Method"
    shim = None
    checkpoint = Path(args.resume_from_checkpoint).resolve() if args.resume_from_checkpoint else None
    if checkpoint:
        if checkpoint.parent != CHECKPOINTS.resolve() or not all((checkpoint / name).is_file() for name in REQUIRED_RESUME_FILES):
            raise RuntimeError(f"Refusing incomplete or foreign resume checkpoint: {checkpoint}")
        from PARM_TARO.epoch2_control.resume_compat import TrustedTrainerStateLoadShim, install_training_audit, preflight
        preflight(checkpoint, OUT, torch)
        shim = TrustedTrainerStateLoadShim(checkpoint, torch); shim.install()
        
        restored_step = int(json.loads((checkpoint / "trainer_state.json").read_text())["global_step"])
        if restored_step < TARGET_STEPS:
            install_training_audit(recovery, checkpoint, OUT, shim)
    previous_install = recovery.install_trainer_hooks
    def install(output: Path, resume: str | None) -> None:
        previous_install(output, resume)
        from transformers import Trainer
        original_save = Trainer._save_checkpoint
        def save(self: Any, *positional: Any, **keywords: Any) -> Any:
            result = original_save(self, *positional, **keywords)
            path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            hashes = {name: sha256(path / name) for name in REQUIRED_RESUME_FILES if (path / name).is_file()}
            atomic_json(OUT / f"hashes/{path.name}.json", {"path": str(path), "global_step": int(self.state.global_step), "sha256": hashes})
            print("[checkpoint] " + json.dumps({"path": str(path), "global_step": int(self.state.global_step), "sha256": hashes}, sort_keys=True), flush=True)
            return result
        Trainer._save_checkpoint = save
    recovery.install_trainer_hooks = install
    print("[startup] " + (OUT / "run_config.json").read_text(), flush=True)
    old_cwd, old_argv = Path.cwd(), sys.argv
    try:
        os.chdir(training)
        argv = [str(recovery.__file__), "--recovery-output-dir", str(OUT)]
        if checkpoint: argv += ["--resume-from-checkpoint", str(checkpoint)]
        argv += ["--", *[value for value in args.trainer_args if value != "--"]]
        sys.argv = argv
        recovery.main()
    finally:
        sys.argv = old_argv; os.chdir(old_cwd)
        if shim is not None: shim.uninstall()
    epoch1_source = CHECKPOINTS / "checkpoint-240"
    final_source = CHECKPOINTS / "final_checkpoint"
    if not all((epoch1_source / name).is_file() for name in ("adapter_model.safetensors", "adapter_config.json")):
        raise RuntimeError("Exact step-240 Epoch-1 snapshot source is missing")
    if not all((CHECKPOINTS / "checkpoint-480" / name).is_file() for name in REQUIRED_RESUME_FILES):
        raise RuntimeError("Full step-480 Trainer checkpoint is missing")
    copy_tree_atomic(epoch1_source, EPOCH1_SNAPSHOT)
    state240 = json.loads((EPOCH1_SNAPSHOT / "trainer_state.json").read_text())
    recovery_state = json.loads((OUT / "recovery_preflight.json").read_text())
    train_logs = [row for row in state240.get("log_history", []) if "loss" in row]
    eval_logs = [row for row in state240.get("log_history", []) if "eval_loss" in row]
    atomic_json(EPOCH1_SNAPSHOT / "snapshot_metadata.json", {
        "label": "FRESH_2EPOCH_RUN_EPOCH1_SNAPSHOT", "global_step": state240["global_step"], "epoch": state240["epoch"],
        "adapter_sha256": sha256(EPOCH1_SNAPSHOT / "adapter_model.safetensors"),
        "sampled_base_fingerprint_before": recovery_state.get("sampled_base_fingerprint_before"),
        "sampled_base_fingerprint_after": recovery_state.get("sampled_base_fingerprint_after"),
        "last_train_metrics": train_logs[-1] if train_logs else None,
        "last_eval_metrics": eval_logs[-1] if eval_logs else None,
    })
    copy_tree_atomic(final_source, FINAL_CHECKPOINT)
    atomic_json(FINAL_CHECKPOINT / "reproduction_metadata.json", {
        "label": "FRESH_2EPOCH_REPRODUCTION", "global_step": TARGET_STEPS,
        "adapter_sha256": sha256(FINAL_CHECKPOINT / "adapter_model.safetensors"),
        "sampled_base_fingerprint_before": recovery_state.get("sampled_base_fingerprint_before"),
        "sampled_base_fingerprint_after": recovery_state.get("sampled_base_fingerprint_after"),
    })
    return 0


if __name__ == "__main__": raise SystemExit(main())

