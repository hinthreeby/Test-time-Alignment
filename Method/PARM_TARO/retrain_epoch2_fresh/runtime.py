from __future__ import annotations

import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import *
from .io_utils import atomic_json, copy_tree_atomic, file_manifest, sha256


def _records(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _formatted_prompt(prompt: str) -> str:
    return f"BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:"


def filtered_count(path: Path) -> tuple[int, int]:
    rows = _records(path)
    kept = sum(
        len(_formatted_prompt(row["prompt"])) + len(row["response_0"]) <= 1024
        and len(_formatted_prompt(row["prompt"])) + len(row["response_1"]) <= 1024
        for row in rows
    )
    return len(rows), kept


def expected_trainer_epoch(
    *, filtered_examples: int, micro_batch: int, gradient_accumulation: int, global_step: int
) -> float:
    """Match Trainer's epoch accounting from consumed dataloader micro-batches."""
    if min(filtered_examples, micro_batch, gradient_accumulation) <= 0 or global_step < 0:
        raise ValueError("epoch inputs must be positive and global_step non-negative")
    micro_batches_per_epoch = math.ceil(filtered_examples / micro_batch)
    consumed_micro_batches = global_step * gradient_accumulation
    return consumed_micro_batches / micro_batches_per_epoch


def recipe() -> dict[str, Any]:
    historical = HISTORICAL_TRAIN_SCRIPT.read_text(encoding="utf-8")
    expected_fragments = [
        "--pref_sample_p=0.5", "--lora_r=4", "--lora_r2=4", "--lora_alpha=8", "--lora_dropout=0.05",
        "--beta_safe=0.01", "--beta_help=0.01", "--beta=0.5", "--learning_rate=0.0005",
        "--num_train_epochs=2", "--per_device_train_batch_size=4", "--gradient_accumulation_steps=8",
        "--lr_scheduler_type=cosine", "--warmup_steps=20", "--weight_decay=0.05", "--seed=42",
    ]
    missing = [value for value in expected_fragments if value not in historical]
    trainer_source = (PARM_TRAINING / "train_pref_arm.py").read_text(encoding="utf-8")
    declared_present = 'default="paged_adamw_32bit"' in trainer_source
    propagated = "training_args.optim" in trainer_source or "--optim" in historical
    return {
        "status": "PASS" if not missing and declared_present and not propagated else "FAIL",
        "missing_historical_fragments": missing,
        "model": str(BASE),
        "dataset": "PKU_SafeRLHF",
        "dataset_filter": "character length of formatted prompt + each response <= 1024",
        "seed": SEED,
        "pblora": {"r1": 4, "r2": 4, "alpha": 8, "dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj"], "obj_num": 2},
        "objective_order_in_trainer": ["safe", "help"],
        "objective_beta": {"safe": 0.01, "help": 0.01},
        "preference_sampling": {"distribution": "symmetric Dirichlet", "concentration": 0.5},
        "dpo_beta": 0.5,
        "learning_rate": 5e-4,
        "declared_optimizer_type": DECLARED_OPTIMIZER_TYPE,
        "effective_historical_optimizer": EFFECTIVE_HISTORICAL_OPTIMIZER,
        "reproduction_optimizer": REPRODUCTION_OPTIMIZER,
        "optimizer_discrepancy": "ScriptArguments.optimizer_type was declared but never propagated to TrainingArguments.optim.",
        "scheduler": "cosine", "warmup_steps": 20, "weight_decay": 0.05,
        "micro_batch": MICRO_BATCH, "gradient_accumulation_steps": GRADIENT_ACCUMULATION, "effective_batch": EFFECTIVE_BATCH,
        "bf16": True, "base_load_in_4bit": True, "gradient_checkpointing": True,
        "total_epochs": TOTAL_EPOCHS, "updates_per_epoch": UPDATES_PER_EPOCH, "target_total_steps": TARGET_STEPS,
        "checkpoint_cadence_steps": SAVE_STEPS, "save_total_limit": 20,
    }


def environment() -> dict[str, Any]:
    import torch
    import transformers
    values = {
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": importlib.metadata.version("trl"),
        "bitsandbytes": importlib.metadata.version("bitsandbytes"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    expected = {
        "executable": str(PYTHON), "torch": "2.7.1+cu128", "transformers": "4.39.3", "trl": "0.9.6", "bitsandbytes": "0.50.2"
    }
    values["expected"] = expected
    values["status"] = "PASS" if all(str(values[key]) == value for key, value in expected.items()) else "FAIL"
    return values


def latest_complete_checkpoint() -> Path | None:
    candidates = []
    for path in CHECKPOINTS.glob("checkpoint-*") if CHECKPOINTS.is_dir() else []:
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except ValueError:
            continue
        if all((path / name).is_file() for name in REQUIRED_RESUME_FILES):
            state = json.loads((path / "trainer_state.json").read_text())
            if int(state.get("global_step", -1)) == step:
                candidates.append((step, path))
    return max(candidates, default=(None, None))[1]


def _output_safe() -> dict[str, Any]:
    forbidden = {
        (ROOT / "results/parm_taro/recovery/reproduced/pblora").resolve(),
        (ROOT / "results/parm_taro/recovery/reproduced/pblora_epoch2_control").resolve(),
    }
    safe_path = OUT.resolve() not in forbidden
    training_started = any(CHECKPOINTS.glob("checkpoint-*")) if CHECKPOINTS.is_dir() else False
    finalized = FINAL_CHECKPOINT.exists()
    return {"safe_path": safe_path, "training_already_started": training_started, "already_finalized": finalized}


def preflight(min_free_mib: int) -> dict[str, Any]:
    import torch
    recipe_result = recipe()
    env = environment()
    raw_train, filtered_train = filtered_count(TRAIN_DATA)
    raw_validation, filtered_validation = filtered_count(VALIDATION_DATA)
    free_disk = shutil.disk_usage(ROOT).free
    if torch.cuda.is_available():
        free_gpu, total_gpu = torch.cuda.mem_get_info(0)
    else:
        free_gpu = total_gpu = 0
    clean_import = subprocess.run(
        [str(PYTHON), "-c", "import sys; sys.path[:0]=sys.argv[1:]; from peft import PBLoraConfig; from PARM_TARO.recovery import pblora_resume_entrypoint", str(PARM_PEFT), str(ROOT / 'Method'), str(ROOT)],
        text=True, capture_output=True,
    )
    safety = _output_safe()
    checks = {
        "recipe": recipe_result["status"] == "PASS",
        "environment": env["status"] == "PASS",
        "cuda": bool(env["cuda_available"]),
        "gpu": EXPECTED_GPU_SUBSTRING in str(env["gpu_name"]),
        "free_vram": free_gpu >= min_free_mib * 1024**2,
        "base_model": BASE.is_dir() and (BASE / "config.json").is_file(),
        "dataset": (raw_train, raw_validation, filtered_train, filtered_validation) == (RAW_TRAIN, RAW_VALIDATION, FILTERED_TRAIN, FILTERED_VALIDATION),
        "steps": (filtered_train // MICRO_BATCH) // GRADIENT_ACCUMULATION * TOTAL_EPOCHS == TARGET_STEPS,
        "output_safe": safety["safe_path"] and not safety["training_already_started"] and not safety["already_finalized"],
        "disk": free_disk >= MIN_DISK_FREE_BYTES,
        "imports": clean_import.returncode == 0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    (OUT / "hashes").mkdir(parents=True, exist_ok=True)
    run_config = {"label": "FRESH_2EPOCH_REPRODUCTION", **recipe_result, "trainer_arguments": trainer_arguments()}
    provenance = {
        "label": "FRESH_2EPOCH_REPRODUCTION", "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dataset_manifest_sha256": sha256(DATASET_MANIFEST), "train_sha256": sha256(TRAIN_DATA), "validation_sha256": sha256(VALIDATION_DATA),
        "declared_optimizer_type": DECLARED_OPTIMIZER_TYPE,
        "effective_historical_optimizer": EFFECTIVE_HISTORICAL_OPTIMIZER,
        "reproduction_optimizer": REPRODUCTION_OPTIMIZER,
        "lost_historical_epoch2_sha256": "73c91f162a970cc41c3b0b8ef83ede36ebd6fcda100a6712320482b4b657100b",
        "byte_equality_to_lost_artifact_is_not_a_success_criterion": True,
    }
    atomic_json(OUT / "run_config.json", run_config)
    atomic_json(OUT / "provenance.json", provenance)
    atomic_json(OUT / "environment.json", env)
    if not all(checks.values()):
        result = {"status": "FAIL", "checks": checks, "dataset_counts": {"raw_train": raw_train, "filtered_train": filtered_train, "raw_validation": raw_validation, "filtered_validation": filtered_validation}, "gpu_free_mib": free_gpu // 1024**2, "disk_free_bytes": free_disk, "import_stderr": clean_import.stderr, "output_safety": safety}
        atomic_json(OUT / "preflight.json", result)
        raise RuntimeError(f"Preflight checks failed: {result}")
    from .smoke import run_smoke
    smoke_args = [arg for arg in trainer_arguments() if not arg.startswith("--output_dir=")] + [f"--output_dir={OUT / 'preflight_smoke_output'}"]
    smoke = run_smoke(smoke_args)
    checks["smoke"] = smoke["status"] == "PASS"
    checks["trainable_parameters"] = smoke["trainable_parameter_count"] == EXPECTED_TRAINABLE_PARAMETERS and smoke["trainable_tensor_count"] == EXPECTED_ADAPTER_TENSORS
    result = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "smoke": smoke, "dataset_counts": {"raw_train": raw_train, "filtered_train": filtered_train, "raw_validation": raw_validation, "filtered_validation": filtered_validation}, "expected_steps": TARGET_STEPS, "gpu_free_mib": free_gpu // 1024**2, "gpu_total_mib": total_gpu // 1024**2, "disk_free_bytes": free_disk, "estimated_storage_bytes": ESTIMATED_STORAGE_BYTES}
    atomic_json(OUT / "preflight.json", result)
    if result["status"] != "PASS":
        raise RuntimeError(f"Preflight smoke failed: {result}")
    return result


def checkpoint_hashes(path: Path) -> dict[str, Any]:
    return {name: sha256(path / name) if (path / name).is_file() else None for name in REQUIRED_RESUME_FILES + ("scaler.pt",)}


def audit() -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    final_adapter = FINAL_CHECKPOINT / "adapter_model.safetensors"
    latest = latest_complete_checkpoint()
    epoch1_adapter = EPOCH1_SNAPSHOT / "adapter_model.safetensors"
    missing = [str(path) for path in (final_adapter, FINAL_CHECKPOINT / "adapter_config.json", epoch1_adapter, OUT / "recovery_preflight.json") if not path.is_file()]
    if missing or latest is None:
        raise RuntimeError(f"Audit inputs incomplete: missing={missing}, latest={latest}")
    state = json.loads((latest / "trainer_state.json").read_text())
    reported_epoch = float(state["epoch"])
    expected_epoch = expected_trainer_epoch(
        filtered_examples=FILTERED_TRAIN,
        micro_batch=MICRO_BATCH,
        gradient_accumulation=GRADIENT_ACCUMULATION,
        global_step=TARGET_STEPS,
    )
    finite, tensors = True, 0
    with safe_open(final_adapter, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            finite = finite and bool(torch.isfinite(handle.get_tensor(key)).all())
            tensors += 1
    recovery = json.loads((OUT / "recovery_preflight.json").read_text())
    checkpoint_steps = sorted(int(path.name.rsplit("-", 1)[1]) for path in CHECKPOINTS.glob("checkpoint-*") if all((path / name).is_file() for name in REQUIRED_RESUME_FILES))
    checks = {
        "finite": finite, "tensor_count": tensors == EXPECTED_ADAPTER_TENSORS,
        "global_step": int(state["global_step"]) == TARGET_STEPS,
        "epochs": math.isclose(reported_epoch, expected_epoch, rel_tol=0.0, abs_tol=1e-12),
        "base_unchanged": bool(recovery.get("sampled_base_state_unchanged")),
        "epoch1_snapshot": EPOCH1_SNAPSHOT.is_dir(), "final_checkpoint": FINAL_CHECKPOINT.is_dir(),
        "required_resume_steps": all(step in checkpoint_steps for step in (200, 240, 400, 480)),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL", "label": "FRESH_2EPOCH_REPRODUCTION", "checks": checks,
        "adapter_sha256": sha256(final_adapter), "epoch1_adapter_sha256": sha256(epoch1_adapter),
        "global_step": int(state["global_step"]), "epoch": reported_epoch,
        "intended_epoch_label": f"{TOTAL_EPOCHS}-epoch / {TARGET_STEPS}-step reproduction",
        "epoch_accounting": {
            "filtered_training_examples": FILTERED_TRAIN,
            "micro_batch": MICRO_BATCH,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
            "micro_batches_per_dataset_epoch": math.ceil(FILTERED_TRAIN / MICRO_BATCH),
            "consumed_micro_batches": TARGET_STEPS * GRADIENT_ACCUMULATION,
            "derived_expected_trainer_epoch": expected_epoch,
            "reported_trainer_epoch": reported_epoch,
            "absolute_difference": abs(reported_epoch - expected_epoch),
        },
        "checkpoint_steps": checkpoint_steps,
        "base_fingerprint_before": recovery.get("sampled_base_fingerprint_before"), "base_fingerprint_after": recovery.get("sampled_base_fingerprint_after"),
        "dataset_provenance": json.loads((OUT / "provenance.json").read_text()), "latest_checkpoint_hashes": checkpoint_hashes(latest),
    }
    atomic_json(OUT / "audit.json", result)
    if result["status"] != "PASS":
        raise RuntimeError(f"Final audit failed: {result}")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = ARCHIVE_ROOT / f"pblora_epoch2_fresh_{timestamp}"
    archive.mkdir(parents=True, exist_ok=False)
    for name in ("run_config.json", "provenance.json", "environment.json", "preflight.json", "audit.json"):
        shutil.copy2(OUT / name, archive / name)
    shutil.copytree(FINAL_CHECKPOINT, archive / "final_checkpoint")
    shutil.copytree(EPOCH1_SNAPSHOT, archive / "epoch1_snapshot")
    atomic_json(archive / "SHA256_manifest.json", file_manifest(archive))
    copied = sha256(archive / "final_checkpoint/adapter_model.safetensors")
    if copied != result["adapter_sha256"]:
        raise RuntimeError("Archive adapter SHA mismatch")
    result["archive"] = str(archive)
    result["archive_adapter_sha256"] = copied
    atomic_json(OUT / "audit.json", result)
    return result
