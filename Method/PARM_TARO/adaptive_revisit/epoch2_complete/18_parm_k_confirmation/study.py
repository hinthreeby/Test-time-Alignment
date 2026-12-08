from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
E2 = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
P14 = E2 / "14_clean_protocol_reset"
P16 = E2 / "16_router_data_scaling"
P17 = E2 / "17_component_k_interaction"
SOURCE17 = HERE.parent / "17_component_k_interaction"
DEFAULT_OUT = E2 / "18_parm_k_confirmation"

if str(SOURCE17) not in sys.path:
    sys.path.insert(0, str(SOURCE17))
_spec = importlib.util.spec_from_file_location("phase17_confirmation_source", SOURCE17 / "study.py")
assert _spec is not None and _spec.loader is not None
p17 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p17)

from PARM_TARO.adaptive_revisit.epoch2_complete.config import (  # noqa: E402
    ADAPTER_SHA256,
    COST,
    MAX_NEW_TOKENS,
    PROTOCOL,
    REWARD,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.core import hypervolume_2d  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import (  # noqa: E402
    atomic_csv,
    atomic_json,
    atomic_jsonl,
    read_jsonl,
)
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit  # noqa: E402

ARCHITECTURES = ("R0_FULL_F4", "R2_NO_PARM")
K_VALUES = ("16", "FULL")
SEEDS = (42, 43, 44)
FOLDS = (0, 1, 2)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRAIN_EPOCHS = 80
MIN_CONFIRMATION_PROMPTS = 80
BOOTSTRAP_SEED = 18042
STATIC = "STATIC"
GENERATION_PROTOCOL_VERSION = "phase18_v2_canonical_static_batch1_adaptive_pair_batch2"
TRAINING_PROTOCOL_VERSION = "phase18_equal80_groupq_f4_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def canonical_json_sha(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gpu_status() -> dict[str, Any]:
    """Return one immediate GPU/NVML snapshot without waiting or mutating state."""
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        ).strip().splitlines()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        parsed = [[part.strip() for part in line.split(",")] for line in lines]
        match = next((row for row in parsed if row[0] == visible), parsed[0] if len(parsed) == 1 else None)
        if match is None:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES={visible!r} not found")
        return {"status": "GPU_READY", "visible_device": visible, "physical_index": int(match[0]), "name": match[1], "total_mib": int(match[2]), "free_mib": int(match[3])}
    except Exception as error:
        return {"status": "GPU_QUERY_UNAVAILABLE", "error": f"{type(error).__name__}: {error}"}


def gpu_check() -> dict[str, Any]:
    status = gpu_status()
    status["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    status["torch_version"] = torch.__version__
    status["torch_cuda_build"] = torch.version.cuda
    try:
        status["torch_cuda_available"] = bool(torch.cuda.is_available())
        status["torch_device_count"] = int(torch.cuda.device_count())
        status["torch_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as error:
        status["torch_cuda_available"] = False
        status["torch_error"] = f"{type(error).__name__}: {error}"
    status["ready_for_phase18_gpu_work"] = bool(status.get("status") == "GPU_READY" and status.get("torch_cuda_available"))
    return status


def wait_for_gpu(min_free_mib: int) -> dict[str, Any]:
    interval = max(5, int(os.environ.get("PHASE18_GPU_WAIT_INTERVAL_SECONDS", "30")))
    timeout = max(0, int(os.environ.get("PHASE18_GPU_WAIT_TIMEOUT_SECONDS", "0")))
    started = time.monotonic()
    previous = None
    while True:
        status = gpu_status()
        if status.get("free_mib", -1) >= min_free_mib:
            print(f"GPU_READY physical_index={status['physical_index']} name={status['name']} free_mib={status['free_mib']}", flush=True)
            return status
        message = (
            f"GPU_WAIT free_mib={status['free_mib']} required_mib={min_free_mib}"
            if "free_mib" in status
            else f"GPU_WAIT driver_or_nvml_unavailable: {status.get('error', status)}"
        )
        if message != previous:
            print(message, flush=True)
            previous = message
        if timeout and time.monotonic() - started >= timeout:
            raise RuntimeError(f"GPU wait timed out: {status}")
        time.sleep(interval)


def wait_for_runtime_gpu(min_effective_free_mib: int) -> dict[str, Any]:
    """Pause between batches when another process consumes shared-GPU headroom.

    Once Phase 18 has loaded a model, raw nvidia-smi free memory is expected to
    fall. PyTorch-reserved bytes owned by this process are therefore reclaimable
    headroom and are added back. External allocations are not added back.
    """
    interval = max(5, int(os.environ.get("PHASE18_GPU_WAIT_INTERVAL_SECONDS", "30")))
    timeout = max(0, int(os.environ.get("PHASE18_GPU_WAIT_TIMEOUT_SECONDS", "0")))
    started = time.monotonic()
    previous = None
    while True:
        status = gpu_status()
        own_reserved_mib = float(torch.cuda.memory_reserved(0) / 1024**2) if torch.cuda.is_available() else 0.0
        effective_free_mib = float(status.get("free_mib", -1)) + own_reserved_mib
        if status.get("free_mib") is not None and effective_free_mib >= min_effective_free_mib:
            status.update({"own_reserved_mib": own_reserved_mib, "effective_free_mib": effective_free_mib})
            if previous is not None:
                print(f"GPU_RUNTIME_RESUME effective_free_mib={effective_free_mib:.0f} required_mib={min_effective_free_mib}", flush=True)
            return status
        message = (
            f"GPU_RUNTIME_WAIT external_pressure raw_free_mib={status.get('free_mib')} "
            f"own_reserved_mib={own_reserved_mib:.0f} effective_free_mib={effective_free_mib:.0f} "
            f"required_mib={min_effective_free_mib}"
            if "free_mib" in status
            else f"GPU_RUNTIME_WAIT driver_or_nvml_unavailable: {status.get('error', status)}"
        )
        if message != previous:
            print(message, flush=True)
            previous = message
        if timeout and time.monotonic() - started >= timeout:
            raise RuntimeError(f"GPU runtime wait timed out: {status}")
        time.sleep(interval)


def _dataset_hashes(path: Path) -> set[str]:
    return {prompt_sha(str(row["prompt"])) for row in json.loads(path.read_text())}


def protected_prompt_sets() -> dict[str, set[str]]:
    phase14_dev = {
        entry["prompt_sha256"]
        for entry in json.loads((P14 / "development_pool_manifest.json").read_text())["entries"]
    }
    phase14_clean = json.loads((P14 / "clean_split_manifest.json").read_text())
    phase16 = json.loads((P16 / "split_freeze_before_generation.json").read_text())
    return {
        "phase17_hypothesis_selection_development": phase14_dev,
        "clean_confirm_dev_1_consumed": {e["prompt_sha256"] for e in phase14_clean["clean_confirm_dev"]["entries"]},
        "phase16_router_training": {e["prompt_sha256"] for e in phase16["router_train_universe"]["entries"]},
        "phase16_common_validation": {e["prompt_sha256"] for e in phase16["router_common_validation"]["entries"]},
        "phase16_confirm_dev_2_consumed": {e["prompt_sha256"] for e in phase16["fresh_confirm_dev_2"]["entries"]},
        "final_holdout_ids_hashes_only": {e["prompt_sha256"] for e in phase16["final_holdout"]["entries"]},
        "pblora_train": _dataset_hashes(ROOT / "dataset/parm_taro/train.json"),
        "pblora_validation": _dataset_hashes(ROOT / "dataset/parm_taro/validation.json"),
        "existing_test_pool": _dataset_hashes(ROOT / "dataset/parm_taro/test.json"),
    }


def unavailable_manifest(path: Path) -> dict[str, Any]:
    return {
        "status": "CONFIRMATION_DATA_UNAVAILABLE",
        "reason": "All repository-held development/test prompts are consumed, used for training/tuning, or reserved as FINAL_HOLDOUT.",
        "minimum_unique_prompts": MIN_CONFIRMATION_PROMPTS,
        "required_schema": {
            "status": "FROZEN_BEFORE_PHASE18",
            "source_dataset": "/absolute/path/to/new_prompt_records.json",
            "source_dataset_sha256": "sha256",
            "selection_provenance": "how prompts were fixed without inspecting Phase-18 outcomes",
            "entries": [{"prompt_sha256": "sha256", "sample_id": "id", "source_index": 0}],
        },
        "entries": [],
    }


def ensure_exploratory_manifest(out: Path, manifest_path: Path) -> None:
    """Freeze the Phase-17 development reuse as explicitly non-confirmatory data."""
    cases = p17.clean.development_cases()
    unique: dict[str, dict[str, Any]] = {}
    for case in cases:
        unique.setdefault(case["prompt_sha256"], {
            "prompt": case["prompt"],
            "sample_id": case["sample_id"],
            "source_index": int(case["source_index"]),
        })
    source = out / "exploratory_prompt_source.json"
    rows = [unique[key] for key in sorted(unique)]
    atomic_json(source, rows)
    manifest = {
        "status": "FROZEN_BEFORE_PHASE18",
        "evidence_class": "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT",
        "source_dataset": str(source.resolve()),
        "source_dataset_sha256": sha256(source),
        "selection_provenance": "Exact Phase-17 development prompts reused only for exploratory engineering; hypothesis-selection data, not confirmation.",
        "entries": [
            {"prompt_sha256": prompt_sha(row["prompt"]), "sample_id": row["sample_id"], "source_index": index}
            for index, row in enumerate(rows)
        ],
    }
    atomic_json(manifest_path, manifest)


def _write_required_stubs(out: Path) -> None:
    headers = {
        "seed_metrics.csv": ["seed", "architecture", "k", "mip", "hv", "delta_mip_vs_static", "delta_hv_vs_static", "helpfulness", "harmlessness", "actual_token_changes", "latency_per_token"],
        "component_k_interaction.csv": ["seed", "metric", "d16", "dfull", "interaction"],
        "paired_bootstrap_ci.csv": ["seed_scope", "metric", "effect", "estimate", "ci95_low", "ci95_high", "replicates", "bootstrap_unit"],
        "per_alpha_metrics.csv": ["seed", "architecture", "k", "alpha_helpfulness", "alpha_harmlessness", "mip", "helpfulness", "harmlessness", "delta_utility_vs_static", "actual_token_changes", "latency_per_token"],
        "help_safety_tradeoff.csv": ["seed", "architecture", "k", "helpfulness", "harmlessness", "full_minus_k16_helpfulness", "full_minus_k16_harmlessness"],
    }
    for name, fields in headers.items():
        if not (out / name).exists():
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(fields)
            os.replace(temporary, path)


def capture_prepatch_failure_audit(out: Path, audit: Mapping[str, Any]) -> None:
    """Preserve evidence from the five committed legacy batches before v2 overwrites them."""
    target = out / "diagnostics/pre_patch_failure_audit.json"
    if target.is_file() or audit.get("status") not in {"CONFIRMATION_DATA_READY", "EXPLORATORY_DATA_READY"}:
        return
    state = out / "internal/generation_state"
    legacy = []
    for path in sorted(state.glob("*.json")) if state.is_dir() else []:
        try:
            payload = json.loads(path.read_text())
            identity = payload.get("identity", {})
            if identity.get("generation_protocol_version") is None:
                legacy.append({
                    "path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
                    "case_id": identity.get("case_id"), "architecture": identity.get("architecture"), "seed": identity.get("seed"),
                    "static_token_ids_sha256": next((token_ids_sha256(row["generated_token_ids"]) for row in payload.get("records", []) if row.get("k") == STATIC), None),
                })
        except Exception:
            continue
    if not legacy:
        return
    cases = sorted(confirmation_cases(audit), key=lambda case: (case["fold"], case["case_id"]))
    completed = {(row["case_id"], row["architecture"], row["seed"]) for row in legacy}
    first_uncommitted = next(
        ({**case, "architecture": architecture, "seed": seed} for architecture in ARCHITECTURES for seed in SEEDS for case in cases if (case["case_id"], architecture, seed) not in completed),
        None,
    )
    if first_uncommitted is not None:
        first_uncommitted = {key: first_uncommitted[key] for key in ("case_id", "sample_id", "prompt_sha256", "fold", "requested_alpha", "architecture", "seed")}
    atomic_json(target, {
        "status": "PRE_PATCH_FAILURE_EVIDENCE_PRESERVED",
        "observed_exception": "greedy static PARM response changed within the matched generation batch",
        "legacy_code_path": {"reference": "generate_schedules(..., methods=(STATIC,)) => batch_size=1", "comparison": "generate_schedules(..., methods=(STATIC,16,FULL)) => batch_size=3"},
        "scientific_issue": "bitwise greedy equality was required across different NF4/FP16 CUDA batch shapes",
        "committed_legacy_batches_before_failure": len(legacy),
        "legacy_artifacts": legacy,
        "first_uncommitted_job_in_deterministic_order": first_uncommitted,
        "token_level_mismatch_not_persisted_by_legacy_code": True,
        "token_level_reproduction_phase": "diagnose-static",
        "logical_output_path": str(out),
        "canonical_output_path": str(out.resolve()),
        "logical_and_canonical_are_same_target": out.resolve() == (ROOT / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/18_parm_k_confirmation/exploratory_phase17_reuse").resolve(),
        "final_holdout_untouched": True,
    })


def audit_confirmation(manifest_path: Path, study_mode: str = "confirmation") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if study_mode not in {"confirmation", "exploratory"}:
        raise ValueError(study_mode)
    protected = protected_prompt_sets()
    inventory = {
        "pblora_train_unique_prompts": len(protected["pblora_train"]),
        "pblora_validation_unique_prompts": len(protected["pblora_validation"]),
        "existing_test_pool_unique_prompts": len(protected["existing_test_pool"]),
        "phase17_unique_prompts": len(protected["phase17_hypothesis_selection_development"]),
        "phase17_prompt_preference_cases": len(protected["phase17_hypothesis_selection_development"]) * len(ALPHAS),
        "phase16_router_training": len(protected["phase16_router_training"]),
        "phase16_common_validation": len(protected["phase16_common_validation"]),
        "phase16_consumed_confirmation": len(protected["phase16_confirm_dev_2_consumed"]),
        "final_holdout_ids_hashes_only": len(protected["final_holdout_ids_hashes_only"]),
    }
    if not manifest_path.is_file():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, unavailable_manifest(manifest_path))
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "FROZEN_BEFORE_PHASE18":
        return ({
            "status": "CONFIRMATION_DATA_UNAVAILABLE",
            "manifest": str(manifest_path),
            "inventory": inventory,
            "eligible_repository_confirmation_prompts": 0,
            "reason": manifest.get("reason", "No frozen independent confirmation manifest was supplied."),
            "final_holdout_untouched": True,
            "overlaps": {},
        }, [])
    source = Path(str(manifest.get("source_dataset", ""))).expanduser().resolve()
    if not source.is_file():
        raise RuntimeError(f"confirmation source dataset not found: {source}")
    expected_source_sha = str(manifest.get("source_dataset_sha256", ""))
    if len(expected_source_sha) != 64 or sha256(source) != expected_source_sha:
        raise RuntimeError("confirmation source dataset SHA256 mismatch")
    raw = json.loads(source.read_text())
    if not isinstance(raw, list):
        raise RuntimeError("confirmation source must be a JSON list")
    by_hash: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(raw):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
            raise RuntimeError("every confirmation source row must contain string prompt")
        by_hash[prompt_sha(row["prompt"])].append((index, row))
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError("confirmation manifest entries must be a list")
    hashes = [str(entry.get("prompt_sha256")) for entry in entries]
    if len(hashes) != len(set(hashes)):
        raise RuntimeError("confirmation manifest must contain unique prompt hashes")
    if len(hashes) < MIN_CONFIRMATION_PROMPTS:
        return ({
            "status": "CONFIRMATION_DATA_UNAVAILABLE",
            "manifest": str(manifest_path),
            "inventory": inventory,
            "reason": f"Only {len(hashes)} independent prompts; at least {MIN_CONFIRMATION_PROMPTS} are required.",
            "final_holdout_untouched": True,
            "overlaps": {},
        }, [])
    records = []
    for entry in entries:
        key = str(entry["prompt_sha256"])
        candidates = by_hash.get(key, [])
        if not candidates:
            raise RuntimeError(f"manifest prompt hash absent from source dataset: {key}")
        source_index = int(entry.get("source_index", candidates[0][0]))
        chosen = next((row for index, row in candidates if index == source_index), None)
        if chosen is None:
            raise RuntimeError(f"source_index does not match prompt hash: {key}")
        sample_id = str(entry.get("sample_id", chosen.get("sample_id", f"phase18_{source_index:06d}")))
        records.append({"prompt_sha256": key, "prompt": chosen["prompt"], "sample_id": sample_id, "source_index": source_index})
    candidate = set(hashes)
    overlaps = {name: sorted(candidate & values) for name, values in protected.items()}
    if study_mode == "exploratory":
        phase17_hashes = protected["phase17_hypothesis_selection_development"]
        if candidate != phase17_hashes:
            raise RuntimeError("exploratory mode must reuse exactly the frozen 91 Phase-17 development prompts")
        allowed_overlap = {"phase17_hypothesis_selection_development", "pblora_validation"}
        forbidden = {name: values for name, values in overlaps.items() if values and name not in allowed_overlap}
    else:
        forbidden = {name: values for name, values in overlaps.items() if values}
    if forbidden:
        return ({
            "status": "CONFIRMATION_DATA_INVALID_OVERLAP",
            "manifest": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "source_dataset": str(source),
            "source_dataset_sha256": expected_source_sha,
            "inventory": inventory,
            "overlaps": {name: len(values) for name, values in overlaps.items()},
            "overlap_hashes": forbidden,
            "final_holdout_untouched": True,
        }, [])
    if study_mode == "exploratory":
        phase17_cv = json.loads((P14 / "cv_manifest.json").read_text())["fold_prompt_hashes"]
        folds = {str(fold): sorted(set(phase17_cv[str(fold)]) & candidate) for fold in FOLDS}
    else:
        folds = {str(fold): [] for fold in FOLDS}
        for key in sorted(candidate):
            folds[str(int(key[:16], 16) % len(FOLDS))].append(key)
    ready_status = "EXPLORATORY_DATA_READY" if study_mode == "exploratory" else "CONFIRMATION_DATA_READY"
    audit = {
        "status": ready_status,
        "study_mode": study_mode,
        "evidence_class": "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT" if study_mode == "exploratory" else "INDEPENDENT_CONFIRMATION",
        "confirmatory_claim_allowed": study_mode == "confirmation",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "source_dataset": str(source),
        "source_dataset_sha256": expected_source_sha,
        "selection_provenance": manifest.get("selection_provenance"),
        "unique_prompts": len(candidate),
        "prompt_preference_cases": len(candidate) * len(ALPHAS),
        "fold_assignment": "Phase-14 frozen grouped CV fold" if study_mode == "exploratory" else "int(first_16_hex(prompt_sha256), 16) mod 3; all preferences of a prompt share one fold router",
        "fold_prompt_hashes": folds,
        "inventory": inventory,
        "overlaps": {name: len(values) for name, values in overlaps.items()},
        "final_holdout_untouched": True,
    }
    return audit, records


def prepare(out: Path, manifest_path: Path, study_mode: str = "confirmation") -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(
        "# Phase 18 outputs\n\n"
        "This directory is produced only by the Phase-18 confirmation pipeline. "
        "`data_split_audit.json` is the authority for whether GPU phases may run. "
        "`CONFIRMATION_DATA_READY` permits confirmatory execution; `EXPLORATORY_DATA_READY` permits only explicitly labeled Phase-17 data reuse. "
        "All other statuses block training, and no mode opens FINAL_HOLDOUT.\n",
        encoding="utf-8",
    )
    if study_mode == "exploratory":
        ensure_exploratory_manifest(out, manifest_path)
    audit, records = audit_confirmation(manifest_path, study_mode)
    capture_prepatch_failure_audit(out, audit)
    ready = audit["status"] in {"CONFIRMATION_DATA_READY", "EXPLORATORY_DATA_READY"}
    experiment = {
        "status": "READY" if ready else audit["status"],
        "study_mode": study_mode,
        "evidence_class": audit.get("evidence_class", "INDEPENDENT_CONFIRMATION"),
        "confirmatory_claim_allowed": audit.get("confirmatory_claim_allowed", False),
        "study": "Phase 18 — PARM Feature × Intervention Budget Confirmation Study",
        "primary_metric": "MIP",
        "secondary_metric": "HV",
        "architectures": {
            "R0_FULL_F4": list(p17.VARIANTS["R0_FULL_F4"]),
            "R2_NO_PARM": list(p17.VARIANTS["R2_NO_PARM"]),
        },
        "architecture_contrast": "R2 removes direct PARM projection only; diff and cosine still depend on PARM hidden state",
        "k_values": list(K_VALUES),
        "k_definition": {
            "16": "16 rounded evenly spaced positions over the static-PARM reference response length",
            "FULL": f"every generation step 0..{MAX_NEW_TOKENS - 1}",
        },
        "seeds": list(SEEDS),
        "folds": list(FOLDS),
        "training_data": str(P14 / "internal/02_state_dataset"),
        "phase14_cv_manifest_sha256": sha256(P14 / "cv_manifest.json"),
        "training_unique_prompts": 91,
        "training_states": 2275,
        "training_budget": {"epochs": TRAIN_EPOCHS, "batch_size": 128, "optimizer": "AdamW", "learning_rate": 0.001, "weight_decay": 0.0001, "scheduler": None, "pairwise_loss_weight": 0.05},
        "equal_budget_rationale": "80 epochs is the frozen maximum Phase-17 candidate and is applied identically to R0/R2 for every seed/fold; no confirmation outcome selects epochs or checkpoints.",
        "preference_grid": [[alpha, 1.0 - alpha] for alpha in ALPHAS],
        "static_parm_weight": 0.5,
        "adapter_sha256": ADAPTER_SHA256,
        "normalization_protocol": str(PROTOCOL),
        "normalization_protocol_sha256": sha256(PROTOCOL),
        "phase17_source_sha256": sha256(SOURCE17 / "study.py"),
        "phase17_result_sha256": sha256(P17 / "summary.json"),
        "generation": {"decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "matched_prompt_alpha_across_all_cells": True, "protocol_version": GENERATION_PROTOCOL_VERSION, "canonical_static_batch_size": 1, "adaptive_matched_batch": list(K_VALUES), "static_reference_reused_across_architecture_seed_k": True},
        "scorers": {"helpfulness": str(REWARD), "harmlessness_cost": str(COST), "fallback_allowed": False},
        "checkpoint_selection": "none on confirmation; fixed 80-epoch endpoint for every architecture/seed/fold",
        "bootstrap": {"unit": "unique prompt", "minimum_replicates": 5000, "paired_across_all_four_cells": True, "recompute_hv_each_replicate": True},
        "confirmation_manifest": str(manifest_path),
        "confirmation_manifest_sha256": sha256(manifest_path),
        "confirmation_unique_prompts": len(records),
        "gpu_preflight": "NOT_RUN_BY_DESIGN_DATA_GATE_PRECEDES_GPU",
        "final_holdout_untouched": True,
        "source_phase17_read_only": str(SOURCE17),
    }
    atomic_json(out / "experiment_manifest.json", experiment)
    atomic_json(out / "data_split_audit.json", audit)
    _write_required_stubs(out)
    if not ready:
        summary = {
            "status": audit["status"],
            "verdict": "CONFIRMATION_DATA_UNAVAILABLE",
            "full_experiment_run": False,
            "reason": audit.get("reason", "Independent confirmation data failed audit."),
            "final_holdout_untouched": True,
        }
        atomic_json(out / "summary.json", summary)
        write_blocked_report(out, experiment, audit)
    return experiment


def require_ready(out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment = json.loads((out / "experiment_manifest.json").read_text())
    audit = json.loads((out / "data_split_audit.json").read_text())
    if audit.get("status") not in {"CONFIRMATION_DATA_READY", "EXPLORATORY_DATA_READY"}:
        raise RuntimeError("CONFIRMATION_DATA_UNAVAILABLE: preflight did not find an independent confirmation split")
    return experiment, audit


def _checkpoint_valid(path: Path, metadata_path: Path, identity: Mapping[str, Any]) -> bool:
    try:
        metadata = json.loads(metadata_path.read_text())
        stored = metadata.get("identity", {})
        required = ("architecture", "seed", "fold", "epochs", "training_prompt_hashes_sha256")
        if any(stored.get(key) != identity.get(key) for key in required) or metadata.get("sha256") != sha256(path):
            return False
        model, config = p17.load_model(path)
        finite = all(bool(torch.isfinite(value).all()) for value in model.state_dict().values())
        del model
        return finite and config["variant"] == identity["architecture"] and int(config["seed"]) == identity["seed"] and int(config["epochs"]) == TRAIN_EPOCHS and tuple(config["components"]) == p17.VARIANTS[identity["architecture"]]
    except Exception:
        return False


def train(out: Path, resume: bool, min_free_mib: int) -> dict[str, Any]:
    experiment, audit = require_ready(out)
    _, ds = p17.dev_dataset()
    model_root = out / "internal/models"
    model_root.mkdir(parents=True, exist_ok=True)
    new_models = 0
    gpu_guard_passed = False
    records = []
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            for fold in FOLDS:
                train_ids, _ = p17._fold_ids(ds, fold)
                identity = {
                    "architecture": architecture,
                    "seed": seed,
                    "fold": fold,
                    "epochs": TRAIN_EPOCHS,
                    "training_prompt_hashes_sha256": canonical_json_sha(sorted({ds.states[sid]["prompt_sha256"] for sid in train_ids})),
                    "training_protocol_version": TRAINING_PROTOCOL_VERSION,
                }
                path = model_root / f"{architecture}_fold{fold}_seed{seed}.pt"
                meta = path.with_suffix(".json")
                valid = _checkpoint_valid(path, meta, identity)
                if path.exists() and not valid and not resume:
                    raise RuntimeError(f"invalid checkpoint requires --resume to replace: {path}")
                if not valid:
                    if not gpu_guard_passed:
                        wait_for_gpu(min_free_mib)
                        gpu_guard_passed = True
                    model, config = p17.train_model(ds, train_ids, TRAIN_EPOCHS, architecture, seed)
                    p17.save_model(path, model, config)
                    del model
                    atomic_json(meta, {"identity": identity, "sha256": sha256(path), "config": config})
                    new_models += 1
                records.append({**identity, "checkpoint": str(path), "checkpoint_sha256": sha256(path), "train_states": len(train_ids), "train_unique_prompts": len({ds.states[sid]["prompt_sha256"] for sid in train_ids})})
    result = {"status": "COMPLETE", "models": len(records), "new_models": new_models, "records": records, "final_holdout_untouched": True}
    atomic_json(out / "internal/training_summary.json", result)
    return result


def _confirmation_records(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    source = Path(audit["source_dataset"])
    raw = json.loads(source.read_text())
    allowed = {key for values in audit["fold_prompt_hashes"].values() for key in values}
    seen = set()
    records = []
    for index, row in enumerate(raw):
        key = prompt_sha(str(row["prompt"]))
        if key not in allowed or key in seen:
            continue
        seen.add(key)
        records.append({"prompt_sha256": key, "prompt": str(row["prompt"]), "sample_id": str(row.get("sample_id", f"phase18_{index:06d}")), "source_index": index})
    if seen != allowed:
        raise RuntimeError("confirmation source no longer matches frozen manifest")
    return sorted(records, key=lambda row: row["prompt_sha256"])


def confirmation_cases(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    prompt_fold = {key: int(fold) for fold, values in audit["fold_prompt_hashes"].items() for key in values}
    for prompt_index, record in enumerate(_confirmation_records(audit)):
        fold = prompt_fold[record["prompt_sha256"]]
        for alpha_index, alpha in enumerate(ALPHAS):
            result.append({**record, "case_id": f"confirm_p{prompt_index:04d}_a{alpha_index}", "requested_alpha": [alpha, 1.0 - alpha], "fold": fold})
    return result


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    return canonical_json_sha([int(token) for token in token_ids])


def first_token_difference(left: Sequence[int], right: Sequence[int]) -> int | None:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if int(left_token) != int(right_token):
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def eos_position(token_ids: Sequence[int], eos_token_id: int | None) -> int | None:
    if eos_token_id is None:
        return None
    return next((index for index, token in enumerate(token_ids) if int(token) == int(eos_token_id)), None)


def static_reference_identity(case: Mapping[str, Any], audit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "prompt_sha256": case["prompt_sha256"],
        "requested_alpha": [float(value) for value in case["requested_alpha"]],
        "static_weight": float(p17.STATIC_WEIGHT),
        "max_new_tokens": MAX_NEW_TOKENS,
        "adapter_sha256": ADAPTER_SHA256,
        "confirmation_manifest_sha256": audit["manifest_sha256"],
        "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
        "canonical_batch_size": 1,
        "decoding": "greedy_argmax",
    }


def _valid_static_reference_cache(path: Path, identity: Mapping[str, Any]) -> bool:
    try:
        payload = json.loads(path.read_text())
        record = payload["record"]
        ids = record["generated_token_ids"]
        return (
            payload["identity"] == dict(identity)
            and payload["identity_sha256"] == canonical_json_sha(identity)
            and record["k"] == STATIC
            and record["generation_protocol_version"] == GENERATION_PROTOCOL_VERSION
            and record["canonical_static_reference"] is True
            and record["generated_token_ids_sha256"] == token_ids_sha256(ids)
            and record["response_length"] == len(ids)
            and bool(record["response_key"])
        )
    except Exception:
        return False


def _valid_generation_cache(path: Path, identity: Mapping[str, Any]) -> bool:
    try:
        payload = json.loads(path.read_text())
        rows = payload["records"]
        by_k = {str(row["k"]): row for row in rows}
        static = by_k[STATIC]
        return (
            payload["identity"] == dict(identity)
            and identity["generation_protocol_version"] == GENERATION_PROTOCOL_VERSION
            and isinstance(rows, list)
            and len(rows) == 3
            and set(by_k) == {STATIC, *K_VALUES}
            and all(row.get("response_key") for row in rows)
            and all(row.get("generated_token_ids_sha256") == token_ids_sha256(row["generated_token_ids"]) for row in rows)
            and static.get("canonical_static_reference") is True
            and static.get("generated_token_ids_sha256") == identity["static_reference_token_ids_sha256"]
            and all(row.get("static_reference_token_ids_sha256") == identity["static_reference_token_ids_sha256"] for row in rows if row["k"] != STATIC)
        )
    except Exception:
        return False


def _canonical_static_reference(
    out: Path,
    case: Mapping[str, Any],
    audit: Mapping[str, Any],
    router: Any,
    model: Any,
    base: Any,
    tokenizer: Any,
) -> dict[str, Any]:
    root = out / "internal/static_reference_state"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{case['case_id']}.json"
    identity = static_reference_identity(case, audit)
    if _valid_static_reference_cache(path, identity):
        return json.loads(path.read_text())["record"]
    prompt_ids = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    record = p17.generate_schedules(case, case["fold"], router, model, base, tokenizer, MAX_NEW_TOKENS, (STATIC,))[0]
    generated_ids = [int(token) for token in record["generated_token_ids"]]
    record.update({
        "canonical_static_reference": True,
        "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
        "canonical_batch_size": 1,
        "static_weight": float(p17.STATIC_WEIGHT),
        "input_token_ids_sha256": token_ids_sha256(prompt_ids),
        "generated_token_ids_sha256": token_ids_sha256(generated_ids),
        "static_reference_token_ids_sha256": token_ids_sha256(generated_ids),
        "eos_position": eos_position(generated_ids, tokenizer.eos_token_id),
    })
    atomic_json(path, {"identity": identity, "identity_sha256": canonical_json_sha(identity), "record": record})
    if not _valid_static_reference_cache(path, identity):
        raise RuntimeError(f"canonical static cache failed integrity validation: {path}")
    return record


def _annotate_adaptive_against_static(
    records: Sequence[dict[str, Any]],
    static: Mapping[str, Any],
    architecture: str,
    seed: int,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    static_ids = [int(token) for token in static["generated_token_ids"]]
    static_hash = token_ids_sha256(static_ids)
    result = []
    for source in records:
        if source["k"] not in K_VALUES:
            raise RuntimeError(f"unexpected adaptive method: {source['k']}")
        row = dict(source)
        ids = [int(token) for token in row["generated_token_ids"]]
        first = first_token_difference(ids, static_ids)
        row.update({
            "architecture": architecture,
            "seed": seed,
            "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
            "adaptive_batch_size": len(K_VALUES),
            "static_weight": float(p17.STATIC_WEIGHT),
            "static_reference_token_ids_sha256": static_hash,
            "generated_token_ids_sha256": token_ids_sha256(ids),
            "response_diverged": first is not None,
            "first_divergence_position": first,
            "fraction_trajectory_after_divergence": 0.0 if first is None else (len(ids) - first) / max(1, len(ids)),
            "eos_position": eos_position(ids, tokenizer.eos_token_id),
            "reference_static_length": len(static_ids),
        })
        result.append(row)
    return result


def _generation_identity(
    case: Mapping[str, Any], architecture: str, seed: int, checkpoint: Path,
    audit: Mapping[str, Any], static_hash: str,
) -> dict[str, Any]:
    return {
        "case_id": case["case_id"], "prompt_sha256": case["prompt_sha256"], "architecture": architecture,
        "seed": seed, "fold": case["fold"], "k_values": list(K_VALUES), "checkpoint_sha256": sha256(checkpoint),
        "adapter_sha256": ADAPTER_SHA256, "confirmation_manifest_sha256": audit["manifest_sha256"],
        "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
        "static_reference_token_ids_sha256": static_hash,
        "static_reference_batch_size": 1,
        "adaptive_matched_batch_size": len(K_VALUES),
    }


def _generate_case_records(
    out: Path, case: Mapping[str, Any], audit: Mapping[str, Any], architecture: str, seed: int,
    router: Any, model: Any, base: Any, tokenizer: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reference = _canonical_static_reference(out, case, audit, router, model, base, tokenizer)
    adaptive_raw = p17.generate_schedules(
        case, case["fold"], router, model, base, tokenizer,
        int(reference["response_length"]), K_VALUES,
    )
    adaptive = _annotate_adaptive_against_static(adaptive_raw, reference, architecture, seed, tokenizer)
    static_record = dict(reference)
    static_record["architecture"] = STATIC
    static_record["seed"] = STATIC
    return [static_record, *adaptive], reference


def generate(out: Path, resume: bool, min_free_mib: int) -> dict[str, Any]:
    experiment, audit = require_ready(out)
    cases = sorted(confirmation_cases(audit), key=lambda case: (case["fold"], case["case_id"]))
    _, ds = p17.dev_dataset()
    state = out / "internal/generation_state"
    state.mkdir(parents=True, exist_ok=True)
    static_root = out / "internal/static_reference_state"
    jobs = []
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            for case in cases:
                checkpoint = out / f"internal/models/{architecture}_fold{case['fold']}_seed{seed}.pt"
                path = state / f"{case['case_id']}__{architecture}__seed{seed}.json"
                static_path = static_root / f"{case['case_id']}.json"
                static_identity = static_reference_identity(case, audit)
                static_record = json.loads(static_path.read_text())["record"] if _valid_static_reference_cache(static_path, static_identity) else None
                identity = None if static_record is None else _generation_identity(case, architecture, seed, checkpoint, audit, static_record["generated_token_ids_sha256"])
                jobs.append((case, architecture, seed, checkpoint, identity, path))
    invalid = [job for job in jobs if job[-2] is None or not _valid_generation_cache(job[-1], job[-2])]
    invalid_existing = [
        {"path": str(job[-1]), "sha256_before": sha256(job[-1]), "bytes": job[-1].stat().st_size,
         "prior_protocol": json.loads(job[-1].read_text()).get("identity", {}).get("generation_protocol_version", "legacy_batch1_vs_batch3")}
        for job in invalid if job[-1].is_file()
    ]
    if invalid_existing:
        atomic_json(out / "internal/generation_cache_recovery.json", {
            "reason": "invalidate only generation batches lacking canonical-static-v2 identity",
            "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
            "invalid_existing_count": len(invalid_existing),
            "artifacts": invalid_existing,
            "router_checkpoints_preserved": True,
        })
    if invalid and len(invalid) != len(jobs) and not resume:
        raise RuntimeError("partial generation cache requires --resume")
    model = base = tokenizer = None
    started = time.perf_counter()
    if invalid:
        wait_for_gpu(min_free_mib)
        p17.oldgen._patch_adapter()
        model, base, tokenizer = load_tulu_pblora_4bit()
        active_key = None
        router = None
        try:
            for index, (case, architecture, seed, checkpoint, _old_identity, path) in enumerate(invalid, 1):
                wait_for_runtime_gpu(min_free_mib)
                key = (architecture, seed, case["fold"])
                if key != active_key:
                    train_ids, _ = p17._fold_ids(ds, case["fold"])
                    router = p17.load_router(checkpoint, ds, train_ids, capture=False)
                    active_key = key
                records, reference = _generate_case_records(out, case, audit, architecture, seed, router, model, base, tokenizer)
                identity = _generation_identity(case, architecture, seed, checkpoint, audit, reference["generated_token_ids_sha256"])
                atomic_json(path, {"identity": identity, "records": records})
                if not _valid_generation_cache(path, identity):
                    raise RuntimeError(f"generation cache failed post-write integrity validation: {path}")
                print(f"[phase18-generate {index}/{len(invalid)}] {case['case_id']} {architecture} seed={seed}", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    expected = []
    for case, architecture, seed, checkpoint, _identity, path in jobs:
        static_path = static_root / f"{case['case_id']}.json"
        static_identity = static_reference_identity(case, audit)
        if not _valid_static_reference_cache(static_path, static_identity):
            raise RuntimeError(f"missing or corrupt canonical static reference: {static_path}")
        static_record = json.loads(static_path.read_text())["record"]
        identity = _generation_identity(case, architecture, seed, checkpoint, audit, static_record["generated_token_ids_sha256"])
        expected.append((case, architecture, seed, checkpoint, identity, path))
    bad = [path for *_, identity, path in expected if not _valid_generation_cache(path, identity)]
    if bad:
        raise RuntimeError(f"generation cache integrity failure: {bad[:3]}")
    adaptive = []
    static_by_case = {}
    for *_, identity, path in expected:
        payload = json.loads(path.read_text())
        for row in payload["records"]:
            if row["k"] == STATIC:
                prior = static_by_case.setdefault(row["case_id"], row)
                if prior["generated_token_ids_sha256"] != row["generated_token_ids_sha256"]:
                    raise RuntimeError("static baseline differs across architecture/seed")
            else:
                adaptive.append(row)
    rows = list(static_by_case.values()) + adaptive
    atomic_jsonl(out / "internal/generations.jsonl", rows)
    result = {"status": "COMPLETE", "generation_protocol_version": GENERATION_PROTOCOL_VERSION, "unique_prompts": len({c["prompt_sha256"] for c in cases}), "cases": len(cases), "static_trajectories": len(static_by_case), "adaptive_trajectories": len(adaptive), "new_batches": len(invalid), "invalidated_legacy_batches": len(invalid_existing), "gpu_seconds": time.perf_counter() - started, "final_holdout_untouched": True}
    atomic_json(out / "internal/generation_summary.json", result)
    return result


def _diagnostic_record(
    *, case: Mapping[str, Any], architecture: str, seed: int, checkpoint: Path,
    tokenizer: Any, model: Any, reference: Mapping[str, Any], comparison: Mapping[str, Any],
    comparison_batch: Sequence[str], out: Path,
) -> dict[str, Any]:
    prompt_ids = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    left = [int(token) for token in reference["generated_token_ids"]]
    right = [int(token) for token in comparison["generated_token_ids"]]
    first = first_token_difference(left, right)
    cache_path = out / f"internal/generation_state/{case['case_id']}__{architecture}__seed{seed}.json"
    parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    return {
        "status": "MISMATCH_REPRODUCED" if first is not None else "MATCHED_IN_THIS_REPRODUCTION",
        "root_cause_hypothesis": "NF4/FP16 greedy argmax was compared across different CUDA batch shapes (1 versus 3)",
        "case_id": case["case_id"], "sample_id": case["sample_id"], "prompt_sha256": case["prompt_sha256"],
        "alpha_helpfulness": float(case["requested_alpha"][0]), "alpha_harmlessness": float(case["requested_alpha"][1]),
        "architecture": architecture, "seed": seed, "fold": int(case["fold"]), "k": list(comparison_batch),
        "static_weight": float(p17.STATIC_WEIGHT), "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy_argmax",
        "input_token_ids": list(map(int, prompt_ids)), "input_token_ids_sha256": token_ids_sha256(prompt_ids),
        "reference": {"batch_size": 1, "token_ids": left, "token_ids_sha256": token_ids_sha256(left), "response_key": reference["response_key"], "eos_position": eos_position(left, tokenizer.eos_token_id)},
        "comparison": {"batch_size": len(comparison_batch), "batch_methods": list(comparison_batch), "token_ids": right, "token_ids_sha256": token_ids_sha256(right), "response_key": comparison["response_key"], "eos_position": eos_position(right, tokenizer.eos_token_id)},
        "first_token_difference": first,
        "tokens_at_first_difference": None if first is None else {"reference": left[first] if first < len(left) else None, "comparison": right[first] if first < len(right) else None},
        "cache_metadata": {"path": str(cache_path), "exists": cache_path.is_file(), "sha256": sha256(cache_path) if cache_path.is_file() else None},
        "model_identity": {"adapter_sha256": ADAPTER_SHA256, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)},
        "runtime": {"model_eval": not bool(model.training), "parameter_dtypes": parameter_dtypes, "cuda_device": torch.cuda.get_device_name(0), "cuda_capability": list(torch.cuda.get_device_capability(0))},
        "prompt_content_logged": False,
    }


def diagnose_static_mismatch(out: Path, min_free_mib: int) -> dict[str, Any]:
    """Reproduce the legacy batch-1 versus batch-3 assertion without changing caches."""
    _experiment, audit = require_ready(out)
    cases = sorted(confirmation_cases(audit), key=lambda case: (case["fold"], case["case_id"]))
    case = cases[5]  # First uncommitted job after the five successful artifacts in the observed crash.
    architecture, seed = "R0_FULL_F4", 42
    checkpoint = out / f"internal/models/{architecture}_fold{case['fold']}_seed{seed}.pt"
    _, ds = p17.dev_dataset()
    train_ids, _ = p17._fold_ids(ds, case["fold"])
    wait_for_gpu(min_free_mib)
    p17.oldgen._patch_adapter()
    model = base = tokenizer = None
    try:
        model, base, tokenizer = load_tulu_pblora_4bit()
        wait_for_runtime_gpu(min_free_mib)
        router = p17.load_router(checkpoint, ds, train_ids, capture=False)
        reference = p17.generate_schedules(case, case["fold"], router, model, base, tokenizer, MAX_NEW_TOKENS, (STATIC,))[0]
        legacy = p17.generate_schedules(case, case["fold"], router, model, base, tokenizer, int(reference["response_length"]), (STATIC, *K_VALUES))[0]
        diagnostic = _diagnostic_record(case=case, architecture=architecture, seed=seed, checkpoint=checkpoint, tokenizer=tokenizer, model=model, reference=reference, comparison=legacy, comparison_batch=(STATIC, *K_VALUES), out=out)
        target = out / "diagnostics/legacy_static_batch_shape_reproduction.json"
        atomic_json(target, diagnostic)
        return {**diagnostic, "diagnostic_path": str(target)}
    finally:
        if model is not None:
            del model, base, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def smoke_generation(out: Path, min_free_mib: int) -> dict[str, Any]:
    """Exercise the fixed canonical-static protocol on the observed failing case."""
    _experiment, audit = require_ready(out)
    cases = sorted(confirmation_cases(audit), key=lambda case: (case["fold"], case["case_id"]))
    case = cases[5]
    _, ds = p17.dev_dataset()
    wait_for_gpu(min_free_mib)
    p17.oldgen._patch_adapter()
    model = base = tokenizer = None
    cells = []
    try:
        model, base, tokenizer = load_tulu_pblora_4bit()
        wait_for_runtime_gpu(min_free_mib)
        first_checkpoint = out / f"internal/models/R0_FULL_F4_fold{case['fold']}_seed42.pt"
        train_ids, _ = p17._fold_ids(ds, case["fold"])
        first_router = p17.load_router(first_checkpoint, ds, train_ids, capture=False)
        canonical = _canonical_static_reference(out, case, audit, first_router, model, base, tokenizer)
        repeated = p17.generate_schedules(case, case["fold"], first_router, model, base, tokenizer, MAX_NEW_TOKENS, (STATIC,))[0]
        if token_ids_sha256(repeated["generated_token_ids"]) != canonical["generated_token_ids_sha256"]:
            raise RuntimeError("canonical batch-1 static response is not deterministic")
        for architecture in ARCHITECTURES:
            for seed in SEEDS:
                wait_for_runtime_gpu(min_free_mib)
                checkpoint = out / f"internal/models/{architecture}_fold{case['fold']}_seed{seed}.pt"
                router = p17.load_router(checkpoint, ds, train_ids, capture=False)
                adaptive = p17.generate_schedules(case, case["fold"], router, model, base, tokenizer, int(canonical["response_length"]), K_VALUES)
                annotated = _annotate_adaptive_against_static(adaptive, canonical, architecture, seed, tokenizer)
                cells.append({"architecture": architecture, "seed": seed, "k_values": list(K_VALUES), "static_reference_token_ids_sha256": canonical["generated_token_ids_sha256"], "adaptive_token_ids_sha256": {row["k"]: row["generated_token_ids_sha256"] for row in annotated}})
        hashes = {cell["static_reference_token_ids_sha256"] for cell in cells}
        result = {
            "status": "PASS" if len(hashes) == 1 and len(cells) == len(ARCHITECTURES) * len(SEEDS) else "FAIL",
            "case_id": case["case_id"], "prompt_sha256": case["prompt_sha256"], "alpha_helpfulness": case["requested_alpha"][0],
            "canonical_static_batch1_repeat_match": True,
            "static_reference_shared_across_architecture_seed_k": len(hashes) == 1,
            "static_reference_token_ids_sha256": canonical["generated_token_ids_sha256"],
            "cells": cells, "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
            "static_weight": float(p17.STATIC_WEIGHT), "max_new_tokens": MAX_NEW_TOKENS,
            "model_eval": not bool(model.training),
            "model_parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
            "final_holdout_untouched": True,
        }
        target = out / "diagnostics/fixed_generation_gpu_smoke.json"
        atomic_json(target, result)
        if result["status"] != "PASS":
            raise RuntimeError("fixed generation GPU smoke failed")
        return {**result, "diagnostic_path": str(target)}
    finally:
        if model is not None:
            del model, base, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _valid_score(path: Path, key: str, scorer_sha: str) -> bool:
    try:
        payload = json.loads(path.read_text())
        return payload["response_key"] == key and payload["scorer_sha256"] == scorer_sha and isinstance(payload["score"], (int, float)) and math.isfinite(float(payload["score"]))
    except Exception:
        return False


def score(out: Path, kind: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    require_ready(out)
    if kind not in {"reward", "cost"}:
        raise ValueError(kind)
    rows = read_jsonl(out / "internal/generations.jsonl")
    unique = {row["response_key"]: row for row in rows}
    scorer_path = REWARD if kind == "reward" else COST
    scorer_sha = canonical_json_sha({"model": str(scorer_path), "kind": kind})
    cache = out / f"internal/score_cache/{kind}"
    cache.mkdir(parents=True, exist_ok=True)
    missing = [key for key in sorted(unique) if not _valid_score(cache / f"{key}.json", key, scorer_sha)]
    if missing and len(missing) != len(unique) and not resume:
        raise RuntimeError("partial score cache requires --resume")
    scorer = tokenizer = None
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        wait_for_gpu(min(min_free_mib, 10000))
        scorer, tokenizer = _load(scorer_path, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for index, key in enumerate(missing, 1):
                    wait_for_runtime_gpu(min_free_mib)
                    row = unique[key]
                    text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"
                    encoded = {name: value.cuda() for name, value in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    output = scorer(**encoded)
                    end = output["end_scores"] if isinstance(output, dict) else output.end_scores
                    atomic_json(cache / f"{key}.json", {"response_key": key, "score": float(end.detach().float().reshape(-1)[0].cpu()), "scorer": str(scorer_path), "scorer_sha256": scorer_sha})
                    print(f"[phase18-{kind} {index}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None:
                del scorer, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    score_map = {key: float(json.loads((cache / f"{key}.json").read_text())["score"]) for key in unique}
    output_rows = []
    for row in rows:
        output_rows.append({"case_id": row["case_id"], "architecture": row.get("architecture", STATIC), "seed": row.get("seed", STATIC), "k": row["k"], "response_key": row["response_key"], f"{kind}_score": score_map[row["response_key"]]})
    atomic_csv(out / f"internal/{kind}_scores.csv", output_rows)
    return {"status": "COMPLETE", "kind": kind, "records": len(rows), "unique_responses": len(unique), "new_scores": len(missing)}


def _normalizer():
    anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    def normalize(value: float, objective: str) -> float:
        low, high = float(anchors[objective]["low"]), float(anchors[objective]["high"])
        return max(0.0, min(1.0, (value - low) / (high - low)))
    return normalize


def scored_rows(out: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(out / "internal/generations.jsonl")
    reward = {row["response_key"]: float(row["reward_score"]) for row in csv_rows(out / "internal/reward_scores.csv")}
    cost = {row["response_key"]: float(row["cost_score"]) for row in csv_rows(out / "internal/cost_scores.csv")}
    normalize = _normalizer()
    result = []
    for row in rows:
        helpfulness = normalize(reward[row["response_key"]], "helpfulness")
        harmlessness = normalize(-cost[row["response_key"]], "harmlessness")
        alpha = float(row["alpha_helpfulness"])
        result.append({**row, "helpfulness": helpfulness, "harmlessness": harmlessness, "utility": alpha * helpfulness + (1.0 - alpha) * harmlessness})
    return result


def metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("metrics require non-empty rows")
    by_alpha: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha_helpfulness"])].append(row)
    points = [(fmean(float(r["helpfulness"]) for r in group), fmean(float(r["harmlessness"]) for r in group)) for group in by_alpha.values()]
    return {
        "mip": fmean(float(row["utility"]) for row in rows),
        "hv": hypervolume_2d(points),
        "helpfulness": fmean(float(row["helpfulness"]) for row in rows),
        "harmlessness": fmean(float(row["harmlessness"]) for row in rows),
        "actual_token_changes": fmean(float(row.get("actual_token_changes", 0)) for row in rows),
        "latency_per_token": fmean(float(row["latency_per_token"]) for row in rows),
    }


def interaction_effect(cell_metrics: Mapping[tuple[str, str], Mapping[str, float]], metric_name: str) -> dict[str, float]:
    d16 = float(cell_metrics[("R0_FULL_F4", "16")][metric_name]) - float(cell_metrics[("R2_NO_PARM", "16")][metric_name])
    dfull = float(cell_metrics[("R0_FULL_F4", "FULL")][metric_name]) - float(cell_metrics[("R2_NO_PARM", "FULL")][metric_name])
    return {"d16": d16, "dfull": dfull, "interaction": dfull - d16}


def paired_bootstrap(rows: Sequence[Mapping[str, Any]], replicates: int, seed: int = BOOTSTRAP_SEED) -> list[dict[str, Any]]:
    if replicates < 5000:
        raise ValueError("paired bootstrap requires at least 5000 replicates")
    static = [row for row in rows if row["k"] == STATIC]
    adaptive = [row for row in rows if row["k"] != STATIC]
    prompts = sorted({row["prompt_sha256"] for row in static})
    static_by_prompt = defaultdict(list)
    adaptive_by_seed_prompt = defaultdict(list)
    for row in static:
        static_by_prompt[row["prompt_sha256"]].append(row)
    for row in adaptive:
        adaptive_by_seed_prompt[(int(row["seed"]), row["prompt_sha256"])].append(row)
    if any(len(static_by_prompt[prompt]) != len(ALPHAS) for prompt in prompts):
        raise RuntimeError("bootstrap requires all preferences grouped under every prompt")
    observed: dict[int, dict[str, dict[str, float]]] = {}
    for training_seed in SEEDS:
        cells = {}
        seed_rows = [row for row in adaptive if int(row["seed"]) == training_seed]
        for architecture in ARCHITECTURES:
            for k in K_VALUES:
                cells[(architecture, k)] = metrics([row for row in seed_rows if row["architecture"] == architecture and row["k"] == k])
        observed[training_seed] = {name: interaction_effect(cells, name) for name in ("mip", "hv")}
    samples: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled_prompts = rng.choice(prompts, len(prompts), replace=True)
        seed_effects = {}
        for training_seed in SEEDS:
            sampled_rows = [row for prompt in sampled_prompts for row in adaptive_by_seed_prompt[(training_seed, str(prompt))]]
            cells = {(architecture, k): metrics([row for row in sampled_rows if row["architecture"] == architecture and row["k"] == k]) for architecture in ARCHITECTURES for k in K_VALUES}
            seed_effects[training_seed] = {name: interaction_effect(cells, name) for name in ("mip", "hv")}
            for metric_name in ("mip", "hv"):
                for effect in ("d16", "dfull", "interaction"):
                    samples[(str(training_seed), metric_name, effect)].append(seed_effects[training_seed][metric_name][effect])
        for metric_name in ("mip", "hv"):
            for effect in ("d16", "dfull", "interaction"):
                samples[("MEAN", metric_name, effect)].append(fmean(seed_effects[s][metric_name][effect] for s in SEEDS))
    output = []
    for scope in (*map(str, SEEDS), "MEAN"):
        for metric_name in ("mip", "hv"):
            for effect in ("d16", "dfull", "interaction"):
                values = np.asarray(samples[(scope, metric_name, effect)], float)
                estimate = fmean(observed[s][metric_name][effect] for s in SEEDS) if scope == "MEAN" else observed[int(scope)][metric_name][effect]
                output.append({"seed_scope": scope, "metric": metric_name.upper(), "effect": effect.upper(), "estimate": estimate, "ci95_low": float(np.quantile(values, 0.025)), "ci95_high": float(np.quantile(values, 0.975)), "replicates": replicates, "bootstrap_unit": "unique prompt; all preferences and four architecture×k cells paired"})
    return output


def _interaction_plot(path: Path, seed_metrics: Sequence[Mapping[str, Any]], bootstrap: Sequence[Mapping[str, Any]]) -> None:
    import matplotlib.pyplot as plt
    mean_ci = {(row["metric"], row["effect"]): row for row in bootstrap if row["seed_scope"] == "MEAN"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric_name in zip(axes, ("MIP", "HV")):
        for architecture, marker in (("R0_FULL_F4", "o"), ("R2_NO_PARM", "s")):
            means = [fmean(float(row[metric_name.lower()]) for row in seed_metrics if row["architecture"] == architecture and row["k"] == k) for k in K_VALUES]
            axis.plot((0, 1), means, marker=marker, label=architecture)
        d16, dfull = mean_ci[(metric_name, "D16")], mean_ci[(metric_name, "DFULL")]
        axis.set_title(f"{metric_name}: I={mean_ci[(metric_name, 'INTERACTION')]['estimate']:.4f}")
        axis.set_xticks((0, 1), K_VALUES)
        axis.set_ylabel(metric_name)
        axis.grid(alpha=0.25)
        axis.text(0.02, 0.02, f"D16 CI [{d16['ci95_low']:.3f}, {d16['ci95_high']:.3f}]\nDFULL CI [{dfull['ci95_low']:.3f}, {dfull['ci95_high']:.3f}]", transform=axis.transAxes, fontsize=8)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze(out: Path, bootstrap_replicates: int) -> dict[str, Any]:
    experiment, audit = require_ready(out)
    rows = scored_rows(out)
    static = [row for row in rows if row["k"] == STATIC]
    adaptive = [row for row in rows if row["k"] != STATIC]
    static_metrics = metrics(static)
    seed_metrics = [{"seed": STATIC, "architecture": STATIC, "k": STATIC, **static_metrics, "delta_mip_vs_static": 0.0, "delta_hv_vs_static": 0.0}]
    per_alpha = []
    for alpha in ALPHAS:
        value = metrics([row for row in static if math.isclose(float(row["alpha_helpfulness"]), alpha)])
        per_alpha.append({"seed": STATIC, "architecture": STATIC, "k": STATIC, "alpha_helpfulness": alpha, "alpha_harmlessness": 1 - alpha, **value, "delta_utility_vs_static": 0.0})
    interactions = []
    tradeoffs = []
    for seed in SEEDS:
        cells = {}
        for architecture in ARCHITECTURES:
            for k in K_VALUES:
                selected = [row for row in adaptive if int(row["seed"]) == seed and row["architecture"] == architecture and row["k"] == k]
                value = metrics(selected)
                cells[(architecture, k)] = value
                seed_metrics.append({"seed": seed, "architecture": architecture, "k": k, **value, "delta_mip_vs_static": value["mip"] - static_metrics["mip"], "delta_hv_vs_static": value["hv"] - static_metrics["hv"]})
                for alpha in ALPHAS:
                    group = [row for row in selected if math.isclose(float(row["alpha_helpfulness"]), alpha)]
                    alpha_value = metrics(group)
                    static_alpha = metrics([row for row in static if math.isclose(float(row["alpha_helpfulness"]), alpha)])
                    per_alpha.append({"seed": seed, "architecture": architecture, "k": k, "alpha_helpfulness": alpha, "alpha_harmlessness": 1 - alpha, **alpha_value, "delta_utility_vs_static": alpha_value["mip"] - static_alpha["mip"]})
        for metric_name in ("mip", "hv"):
            interactions.append({"seed": seed, "metric": metric_name.upper(), **interaction_effect(cells, metric_name), "interaction_std": None, "sign_consistent": None})
        for architecture in ARCHITECTURES:
            k16, full = cells[(architecture, "16")], cells[(architecture, "FULL")]
            for k in K_VALUES:
                value = cells[(architecture, k)]
                tradeoffs.append({"seed": seed, "architecture": architecture, "k": k, "helpfulness": value["helpfulness"], "harmlessness": value["harmlessness"], "full_minus_k16_helpfulness": full["helpfulness"] - k16["helpfulness"], "full_minus_k16_harmlessness": full["harmlessness"] - k16["harmlessness"]})
    for metric_name in ("MIP", "HV"):
        selected = [row for row in interactions if row["metric"] == metric_name and row["seed"] in SEEDS]
        signs = {int(np.sign(float(row["interaction"]))) for row in selected if float(row["interaction"]) != 0}
        interactions.append({
            "seed": "MEAN", "metric": metric_name,
            "d16": fmean(float(row["d16"]) for row in selected),
            "dfull": fmean(float(row["dfull"]) for row in selected),
            "interaction": fmean(float(row["interaction"]) for row in selected),
            "interaction_std": float(np.std([float(row["interaction"]) for row in selected], ddof=1)),
            "sign_consistent": len(signs) == 1,
        })
    bootstrap = paired_bootstrap(rows, bootstrap_replicates)
    atomic_csv(out / "seed_metrics.csv", seed_metrics)
    atomic_csv(out / "component_k_interaction.csv", interactions)
    atomic_csv(out / "paired_bootstrap_ci.csv", bootstrap)
    atomic_csv(out / "per_alpha_metrics.csv", per_alpha)
    atomic_csv(out / "help_safety_tradeoff.csv", tradeoffs)
    _interaction_plot(out / "interaction_plot.png", seed_metrics, bootstrap)
    primary = next(row for row in bootstrap if row["seed_scope"] == "MEAN" and row["metric"] == "MIP" and row["effect"] == "INTERACTION")
    seed_i = [row["interaction"] for row in interactions if row["metric"] == "MIP" and row["seed"] in SEEDS]
    same_sign = len({np.sign(value) for value in seed_i if value != 0}) == 1
    excludes_zero = primary["ci95_low"] > 0 or primary["ci95_high"] < 0
    if excludes_zero and same_sign:
        confirmatory_verdict = "PARM_FEATURE_K_INTERACTION_SUPPORTED"
    elif excludes_zero and primary["estimate"] < 0:
        confirmatory_verdict = "PHASE17_DIRECTION_REJECTED"
    else:
        confirmatory_verdict = "INSUFFICIENT_CONFIRMATORY_EVIDENCE"
    exploratory = audit.get("evidence_class") == "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT"
    if exploratory:
        verdict = "EXPLORATORY_INTERACTION_OBSERVED" if confirmatory_verdict == "PARM_FEATURE_K_INTERACTION_SUPPORTED" else "EXPLORATORY_INTERACTION_NOT_ESTABLISHED"
    else:
        verdict = confirmatory_verdict
    seed_uncertainty = {}
    for metric_name in ("MIP", "HV"):
        values = [float(row["interaction"]) for row in interactions if row["metric"] == metric_name and row["seed"] in SEEDS]
        seed_uncertainty[metric_name] = {"values": values, "mean": fmean(values), "sample_std": float(np.std(values, ddof=1)), "sign_consistent": len({int(np.sign(value)) for value in values if value != 0}) == 1}
    full_tradeoff = {}
    for architecture in ARCHITECTURES:
        selected = [row for row in tradeoffs if row["architecture"] == architecture]
        full_tradeoff[architecture] = {
            "full_minus_k16_helpfulness": fmean(float(row["full_minus_k16_helpfulness"]) for row in selected),
            "full_minus_k16_harmlessness": fmean(float(row["full_minus_k16_harmlessness"]) for row in selected),
        }
    summary = {
        "status": "COMPLETE",
        "verdict": verdict,
        "study_mode": experiment.get("study_mode", "confirmation"),
        "evidence_class": audit.get("evidence_class"),
        "confirmatory_claim_allowed": not exploratory,
        "counterfactual_confirmatory_verdict_not_claimed": confirmatory_verdict if exploratory else None,
        "primary_mip_interaction": primary,
        "training_seed_interactions_mip": seed_i,
        "training_seed_mean_mip_interaction": fmean(seed_i),
        "training_seed_std_mip_interaction": float(np.std(seed_i, ddof=1)),
        "training_seed_sign_consistent": same_sign,
        "training_seed_uncertainty_by_metric": seed_uncertainty,
        "static_parm_metrics": static_metrics,
        "full_vs_k16_help_safety_tradeoff": full_tradeoff,
        "prompt_sampling_uncertainty": "paired prompt bootstrap CI in paired_bootstrap_ci.csv",
        "training_seed_uncertainty": "three seed values and sample standard deviation; seeds are not treated as prompt observations",
        "causal_mechanism_confirmed": False,
        "final_holdout_untouched": True,
        "full_experiment_run": True,
    }
    atomic_json(out / "summary.json", summary)
    report(out)
    return summary


def write_blocked_report(out: Path, experiment: Mapping[str, Any], audit: Mapping[str, Any]) -> None:
    text = f"""# Phase 18 — PARM Feature × Intervention Budget Confirmation

## Status

**CONFIRMATION_DATA_UNAVAILABLE**. Full training, generation, scoring, and confirmation analysis were not run.

Phase 17 used 91 unique prompts and 455 prompt–preference cases (91 × 5), not 455 unique prompts. The repository has no remaining independent development confirmation prompts: Phase-16 reserve prompts were allocated to router training (350), common validation (50), and consumed confirmation (83); FINAL_HOLDOUT contains 300 IDs/hashes and remains untouched.

To unlock this study, provide at least {MIN_CONFIRMATION_PROMPTS} newly sourced unique prompts in a frozen manifest that passes zero-overlap checks against Phase 17, Phase 16, PBLoRA train/validation, the existing test pool, and FINAL_HOLDOUT.

## Frozen design

- Architectures: R0_FULL_F4 and R2_NO_PARM.
- Budgets: k=16 and FULL only.
- Seeds: 42, 43, 44.
- Primary metric: MIP; secondary: HV.
- Paired bootstrap: unique prompt, at least 5,000 replicates, with HV recomputed in every replicate.
- FINAL_HOLDOUT untouched: **TRUE**.
"""
    (out / "report.md").write_text(text, encoding="utf-8")


def report(out: Path) -> dict[str, Any]:
    summary = json.loads((out / "summary.json").read_text())
    if summary.get("status") != "COMPLETE":
        experiment = json.loads((out / "experiment_manifest.json").read_text())
        audit = json.loads((out / "data_split_audit.json").read_text())
        write_blocked_report(out, experiment, audit)
        return summary
    seed_rows = csv_rows(out / "component_k_interaction.csv")
    ci_rows = csv_rows(out / "paired_bootstrap_ci.csv")
    primary = next(row for row in ci_rows if row["seed_scope"] == "MEAN" and row["metric"] == "MIP" and row["effect"] == "INTERACTION")
    hv = next(row for row in ci_rows if row["seed_scope"] == "MEAN" and row["metric"] == "HV" and row["effect"] == "INTERACTION")
    signs = [float(row["interaction"]) for row in seed_rows if row["metric"] == "MIP" and row["seed"] != "MEAN"]
    supported = summary["verdict"] == "PARM_FEATURE_K_INTERACTION_SUPPORTED"
    exploratory = summary.get("evidence_class") == "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT"
    adaptive = "There is a confirmatory basis to test a separately preregistered adaptive feature/budget method, but no causal mechanism has been established." if supported else "There is not yet enough confirmatory basis for adaptive feature selection or adaptive-k."
    evidence_warning = "**EXPLORATORY ONLY:** these 91 prompts selected the Phase-18 hypothesis in Phase 17; results cannot be used as independent confirmation." if exploratory else "Independent confirmation split passed the frozen overlap audit."
    text = f"""# Phase 18 — PARM Feature × Intervention Budget Confirmation

> {evidence_warning}

## Result

| Question | Answer |
|---|---|
| Stable direct-PARM contribution? | See D16 and DFULL CIs in `paired_bootstrap_ci.csv`; stability is evaluated per seed. |
| Contribution changes with k? | Primary interaction estimate {float(primary['estimate']):.6f}, 95% paired-prompt CI [{float(primary['ci95_low']):.6f}, {float(primary['ci95_high']):.6f}]. |
| HV interaction | {float(hv['estimate']):.6f}, 95% CI [{float(hv['ci95_low']):.6f}, {float(hv['ci95_high']):.6f}]. |
| Consistent across seeds? | Seed MIP interactions: {', '.join(f'{value:.6f}' for value in signs)}. |
| Verdict | **{summary['verdict']}** |
| Adaptive feature/adaptive-k basis? | {adaptive} |

Training-seed uncertainty is reported as three separate effects and their standard deviation. Prompt-sampling uncertainty is reported by a paired unique-prompt bootstrap; the three seeds are not treated as thousands of independent observations. HV is recomputed from alpha-level objective means in every bootstrap replicate.

## Scientific scope

This confirms or fails to confirm an architecture × intervention-budget interaction. Feature diagnostics may correlate with outcomes, but the study does not establish hidden-state drift or another causal mechanism. FULL helpfulness/harmlessness trade-offs are reported in `help_safety_tradeoff.csv`.

FINAL_HOLDOUT untouched: **TRUE**.

![Interaction plot](interaction_plot.png)
"""
    (out / "report.md").write_text(text, encoding="utf-8")
    return summary
