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
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
E2 = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
P14 = E2 / "14_clean_protocol_reset"
P15 = E2 / "15_mixed_gain_diagnosis"
P16 = E2 / "16_router_data_scaling"
OUT = E2 / "17_component_k_interaction"
INTERNAL = OUT / "internal"

SOURCE = HERE.parent / "14_clean_protocol_reset"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import clean_study as clean  # noqa: E402

ROOT_CAUSE = HERE.parent / "12_router_root_cause"
if str(ROOT_CAUSE) not in sys.path:
    sys.path.insert(0, str(ROOT_CAUSE))
_study_spec = importlib.util.spec_from_file_location("phase12_historical_study", ROOT_CAUSE / "study.py")
assert _study_spec is not None and _study_spec.loader is not None
oldstudy = importlib.util.module_from_spec(_study_spec)
_study_spec.loader.exec_module(oldstudy)
_current_study = sys.modules.get("study")
sys.modules["study"] = oldstudy
try:
    _online_spec = importlib.util.spec_from_file_location("phase12_historical_online", ROOT_CAUSE / "online.py")
    assert _online_spec is not None and _online_spec.loader is not None
    oldonline = importlib.util.module_from_spec(_online_spec)
    _online_spec.loader.exec_module(oldonline)
finally:
    if _current_study is None:
        sys.modules.pop("study", None)
    else:
        sys.modules["study"] = _current_study

from PARM_TARO.adaptive_revisit.epoch2_complete import generation as oldgen  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.config import (  # noqa: E402
    ACTION_WEIGHTS,
    ADAPTER_SHA256,
    COST,
    MAX_NEW_TOKENS,
    PROTOCOL,
    REWARD,
    STATIC_WEIGHT,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.core import canonical_fused_logprobs, hypervolume_2d  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import (  # noqa: E402
    atomic_csv,
    atomic_json,
    atomic_jsonl,
    read_jsonl,
)
from PARM_TARO.recovery.low_vram_suite.common import (  # noqa: E402
    load_tulu_pblora_4bit,
    set_requested_alpha,
)

KS = ("1", "2", "4", "5", "6", "8", "12", "16", "32", "FULL")
PILOT_KS = ("2", "5", "12", "FULL")
SEEDS = (42, 43, 44)
EPOCHS = (40, 80)
WEIGHTS = np.asarray(ACTION_WEIGHTS, np.float32)
STATIC_INDEX = int(np.argmin(np.abs(WEIGHTS - STATIC_WEIGHT)))
VARIANTS: dict[str, tuple[str, ...]] = {
    "R0_FULL_F4": ("action", "base", "parm", "diff", "cosine"),
    "R1_NO_BASE": ("action", "parm", "diff", "cosine"),
    "R2_NO_PARM": ("action", "base", "diff", "cosine"),
    "R3_NO_DIFF": ("action", "base", "parm", "cosine"),
    "R4_NO_COSINE": ("action", "base", "parm", "diff"),
    "R5_NO_DIFF_COSINE": ("action", "base", "parm"),
    "R6_ACTION_ONLY": ("action",),
    "R7_ACTION_PLUS_DIFF": ("action", "diff"),
    "R8_ACTION_PLUS_BASE_PARM": ("action", "base", "parm"),
}
PILOT_VARIANTS = ("R0_FULL_F4", "R3_NO_DIFF", "R4_NO_COSINE", "R6_ACTION_ONLY")
OCCLUSIONS = {
    "FULL_F4": (),
    "MASK_BASE": ("base",),
    "MASK_PARM": ("parm",),
    "MASK_DIFF": ("diff",),
    "MASK_COSINE": ("cosine",),
    "MASK_BASE_PARM_DIFF": ("base", "parm", "diff"),
    "MASK_HIDDEN_ALL": ("base", "parm", "diff", "cosine"),
}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def dev_dataset():
    ds = object.__new__(oldstudy.Dataset)
    ds.states = {row["state_id"]: row for row in csv_rows(P14 / "internal/02_state_dataset/states.csv")}
    ds.actions = defaultdict(dict)
    ds.values = defaultdict(dict)
    for row in read_jsonl(P14 / "internal/02_state_dataset/action_distributions.jsonl"):
        ds.actions[row["state_id"]][float(row["weight"])] = row
    for row in csv_rows(P14 / "internal/04_one_step_headroom/action_values.csv"):
        ds.values[row["state_id"]][float(row["weight"])] = row
    ds.ids = {"development": sorted(ds.states)}
    ds.hidden = {}
    for case in sorted({ds.states[sid]["case_id"] for sid in ds.states}):
        payload = torch.load(P14 / f"internal/02_state_dataset/hidden/{case}.pt", map_location="cpu", weights_only=True)
        for index, sid in enumerate(payload["state_ids"]):
            ds.hidden[sid] = (payload["base_hidden"][index].float(), payload["parm_hidden"][index].float())
    if set(ds.hidden) != set(ds.states):
        raise RuntimeError("Phase-14 hidden-state coverage mismatch")
    return oldstudy, ds


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_json(path: Path, predicate=None) -> bool:
    """Return whether a resume artifact is complete and structurally valid.

    A path merely existing is not sufficient: an interrupted atomic boundary can
    leave an empty or truncated file behind.  Predicates keep validation local to
    trusted Phase-17 cache formats and do not relax JSON loading globally.
    """
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        payload = json.loads(path.read_text())
        return bool(predicate(payload)) if predicate is not None else True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return False


def valid_generation_batch(path: Path, ks=KS) -> bool:
    expected = {str(k) for k in ks}

    def _valid(payload):
        if not isinstance(payload, list) or len(payload) != len(expected):
            return False
        if {str(row.get("k")) for row in payload if isinstance(row, dict)} != expected:
            return False
        return all(
            isinstance(row, dict)
            and isinstance(row.get("response_key"), str)
            and bool(row["response_key"])
            and isinstance(row.get("router_decisions"), list)
            for row in payload
        )

    return valid_json(path, _valid)


def valid_rollout_cache(path: Path) -> bool:
    return valid_json(
        path,
        lambda payload: isinstance(payload, dict)
        and isinstance(payload.get("response_key"), str)
        and bool(payload["response_key"])
        and isinstance(payload.get("response"), str),
    )


def valid_score_cache(path: Path) -> bool:
    return valid_json(
        path,
        lambda payload: isinstance(payload, dict)
        and isinstance(payload.get("response_key"), str)
        and bool(payload["response_key"])
        and isinstance(payload.get("score"), (int, float)),
    )


def _gpu_status() -> dict[str, Any]:
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        ).strip().splitlines()[0]
        index, free = [x.strip() for x in line.split(",")]
        return {"index": int(index), "free_mib": int(free)}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def wait_for_gpu(min_free_mib: int) -> dict[str, Any]:
    interval = max(5, int(os.environ.get("PHASE17_GPU_WAIT_INTERVAL_SECONDS", "30")))
    timeout = max(0, int(os.environ.get("PHASE17_GPU_WAIT_TIMEOUT_SECONDS", "0")))
    started = time.monotonic()
    previous = None
    while True:
        status = _gpu_status()
        if status.get("free_mib", -1) >= min_free_mib:
            print(f"GPU_READY index={status['index']} free_mib={status['free_mib']}", flush=True)
            return status
        message = (
            f"GPU_WAIT free_mib={status['free_mib']} required_mib={min_free_mib}"
            if "free_mib" in status
            else f"GPU_WAIT driver_or_nvml_unavailable: {status['error']}"
        )
        if message != previous:
            print(message, flush=True)
            previous = message
        if timeout and time.monotonic() - started >= timeout:
            raise RuntimeError(f"GPU wait timed out: {status}")
        time.sleep(interval)


def mode_spec(mode: str) -> tuple[tuple[int, ...], tuple[str, ...], tuple[str, ...]]:
    if mode == "pilot":
        return (0,), PILOT_VARIANTS, PILOT_KS
    if mode == "full":
        return (0, 1, 2), tuple(VARIANTS), KS
    raise ValueError(mode)


def prepare(mode: str) -> dict[str, Any]:
    folds, variants, ks = mode_spec(mode)
    cv = json.loads((P14 / "cv_manifest.json").read_text())
    cases = clean.development_cases()
    dev_hashes = {c["prompt_sha256"] for c in cases}
    frozen_dev = {h for values in cv["fold_prompt_hashes"].values() for h in values}
    if dev_hashes != frozen_dev or len(dev_hashes) != 91:
        raise RuntimeError("Phase-14 development identity mismatch")
    final_entries = json.loads((P16 / "split_freeze_before_generation.json").read_text())["final_holdout"]["entries"]
    final_hashes = {entry["prompt_sha256"] for entry in final_entries}
    if dev_hashes & final_hashes:
        raise RuntimeError("FINAL_HOLDOUT overlap")
    for entry in final_entries:
        if set(entry) - {"prompt_sha256", "sample_id", "source_index", "sample_ids", "source_indices"}:
            raise RuntimeError("FINAL_HOLDOUT contains content rather than IDs/hashes only")
    mode_prompts = sum(len(cv["fold_prompt_hashes"][str(fold)]) for fold in folds)
    mode_cases = mode_prompts * 5
    schedule_opportunities = sum(MAX_NEW_TOKENS if k == "FULL" else (1 if k == "1" else int(k)) for k in ks)
    manifest = {
        "status": "READY",
        "mode": mode,
        "study_class": "DIAGNOSTIC_METHOD_DEVELOPMENT_ONLY",
        "source_development_protocol": str(P14 / "cv_manifest.json"),
        "development_unique_prompts": 91,
        "development_cases": len(cases),
        "folds": list(folds),
        "k_values": list(ks),
        "architecture_variants": list(variants),
        "training_seeds": [42] if mode == "pilot" else list(SEEDS),
        "seed_policy": "seed 42 for every variant; seeds 43/44 for FULL_F4 and the three most informative seed-42 ablations",
        "epoch_candidates": list(EPOCHS),
        "grouping_unit": "unique prompt",
        "pblora_sha256": ADAPTER_SHA256,
        "candidate_weights": list(map(float, WEIGHTS)),
        "final_holdout_count_ids_hashes_only": len(final_hashes),
        "final_holdout_untouched": True,
        "consumed_diagnostic_used_as_confirmation": False,
        "post_hoc_masking_label": "POST_HOC_OCCLUSION_DIAGNOSTIC",
        "retraining_label": "CONTROLLED_RETRAINING_COMPONENT_NECESSITY",
        "pilot_onpolicy_label_state_cap": 256 if mode == "pilot" else None,
        "full_onpolicy_labeling": "exhaustive over unique FULL_F4 on-policy decision prefixes",
        "compute_estimate": {
            "final_router_checkpoints": 4 if mode == "pilot" else 51,
            "new_optimization_fits_including_inner_epoch_cv": 21 if mode == "pilot" else 192,
            "new_optimization_fits_if_full_follows_completed_pilot": None if mode == "pilot" else 171,
            "e2e_adaptive_trajectories": mode_cases * len(variants) * len(ks),
            "maximum_full_f4_decision_states_before_prefix_dedup": mode_cases * schedule_opportunities,
            "counterfactual_responses_per_unique_state": "1 to 11; normally fewer after grouping identical next-token actions",
            "score_cache_expectation": "R0_FULL_F4 exact responses should reuse Phase-14 reward/cost keys; a completed pilot can contribute up to 2,480 exact response keys to full; static responses are reused directly; ablation and post-divergence label hits are data-dependent",
        },
    }
    definitions = {
        "action": {"input": 929, "projection": "Linear(929,128)+Tanh", "candidate_dependent": True},
        "base": {"input": 4096, "projection": "Linear(4096,128)+Tanh"},
        "parm": {"input": 4096, "projection": "Linear(4096,64)+Tanh"},
        "diff": {"input": 4096, "definition": "h_PARM-h_Base", "projection": "Linear(4096,64)+Tanh"},
        "cosine": {"input": 1, "definition": "cosine(unit(h_Base),unit(h_PARM))"},
        "full_head": "385 -> 128 -> 1",
        "hidden_source": "last transformer layer at current final prefix token; raw norms recorded before unit normalization; projections consume unit-normalized hidden states",
        "normalization": "action-feature mean/std fit on outer-fold TRAIN prompts only; hidden states unit-normalized per state",
        "variants": {key: list(value) for key, value in VARIANTS.items()},
        "occlusions": {key: list(value) for key, value in OCCLUSIONS.items()},
    }
    (OUT / "00_manifest").mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "experiment_manifest.json", manifest)
    atomic_json(OUT / "component_definitions.json", definitions)
    atomic_json(OUT / "00_manifest/experiment_manifest.json", manifest)
    atomic_json(OUT / "00_manifest/component_definitions.json", definitions)
    return manifest


class ComponentQNet(nn.Module):
    def __init__(self, action_dim: int, variant: str):
        super().__init__()
        self.variant = variant
        self.components = VARIANTS[variant]
        self.action = nn.Sequential(nn.Linear(action_dim, 128), nn.Tanh())
        if "base" in self.components:
            self.base = nn.Sequential(nn.Linear(4096, 128), nn.Tanh())
        if "parm" in self.components:
            self.parm = nn.Sequential(nn.Linear(4096, 64), nn.Tanh())
        if "diff" in self.components:
            self.diff = nn.Sequential(nn.Linear(4096, 64), nn.Tanh())
        widths = {"action": 128, "base": 128, "parm": 64, "diff": 64, "cosine": 1}
        width = sum(widths[name] for name in self.components)
        self.head = nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1))
        self.capture = False
        self.last: dict[str, torch.Tensor] = {}

    def _pieces(self, x: torch.Tensor, base: torch.Tensor, parm: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, actions = x.shape[:2]
        pieces = {"action": self.action(x)}
        if "base" in self.components:
            pieces["base"] = self.base(base)[:, None, :].expand(batch, actions, -1)
        if "parm" in self.components:
            pieces["parm"] = self.parm(parm)[:, None, :].expand(batch, actions, -1)
        if "diff" in self.components:
            pieces["diff"] = self.diff(parm - base)[:, None, :].expand(batch, actions, -1)
        if "cosine" in self.components:
            pieces["cosine"] = F.cosine_similarity(base, parm).view(batch, 1, 1).expand(batch, actions, 1)
        return pieces

    def score(self, pieces: Mapping[str, torch.Tensor], masked: Sequence[str] = ()) -> torch.Tensor:
        values = [torch.zeros_like(pieces[name]) if name in masked else pieces[name] for name in self.components]
        return self.head(torch.cat(values, dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, base: torch.Tensor, parm: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        pieces = self._pieces(x, base, parm)
        result = self.score(pieces)
        if self.capture:
            self.last = {name: value.detach() for name, value in pieces.items()}
            self.last["x"] = x.detach()
            self.last["base_input"] = base.detach()
            self.last["parm_input"] = parm.detach()
            self.last["pred"] = result.detach()
        return result


def tensors(ds: Any, ids: Sequence[str], normalizer: dict[str, np.ndarray] | None = None):
    x = np.stack([ds.action(sid, "F2") for sid in ids]).astype(np.float32)
    q = np.stack([ds.q(sid) for sid in ids]).astype(np.float32)
    base = np.stack([ds.hidden[sid][0].numpy() for sid in ids]).astype(np.float32)
    parm = np.stack([ds.hidden[sid][1].numpy() for sid in ids]).astype(np.float32)
    if normalizer is None:
        normalizer = {"mean": x.mean((0, 1)), "std": x.std((0, 1)) + 1e-6}
    x = (x - normalizer["mean"]) / normalizer["std"]
    unit = lambda value: value / (np.linalg.norm(value, axis=-1, keepdims=True) + 1e-6)
    history = np.zeros((len(ids), 1, 4096), np.float32)
    return tuple(torch.from_numpy(value).float() for value in (x, q, unit(base), unit(parm), history)), normalizer


def representative_mask(ds: Any, ids: Sequence[str]) -> torch.Tensor:
    result = np.zeros((len(ids), len(WEIGHTS)), bool)
    for row, sid in enumerate(ids):
        for indices in oldonline.action_groups(ds.tokens(sid)).values():
            representative = min(indices, key=lambda i: (abs(float(WEIGHTS[i]) - STATIC_WEIGHT), float(WEIGHTS[i])))
            result[row, representative] = True
    return torch.from_numpy(result)


def train_model(ds: Any, ids: Sequence[str], epochs: int, variant: str, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data, norm = tensors(ds, ids)
    mask = representative_mask(ds, ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ComponentQNet(data[0].shape[-1], variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), 128):
            index = order[start : start + 128]
            x, q, base, parm, history = [value[index].to(device) for value in data]
            selected = mask[index].to(device)
            prediction = model(x, base, parm, history)
            mse = F.mse_loss(prediction[selected], q[selected])
            delta = q[:, :, None] - q[:, None, :]
            pair = selected[:, :, None] & selected[:, None, :] & (delta.abs() > 1e-6)
            predicted_delta = prediction[:, :, None] - prediction[:, None, :]
            rank = F.softplus(-predicted_delta * delta.sign())[pair].mean() if pair.any() else mse * 0
            loss = mse + 0.05 * rank
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    config = {
        "variant": variant,
        "family": "F4",
        "components": list(VARIANTS[variant]),
        "epochs": epochs,
        "seed": seed,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "scheduler": None,
        "pairwise_loss_weight": 0.05,
        "normalizer_mean": norm["mean"].tolist(),
        "normalizer_std": norm["std"].tolist(),
    }
    return model, config


def save_model(path: Path, model: ComponentQNet, config: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save({"state_dict": model.state_dict(), "action_dim": model.action[0].in_features, "config": dict(config)}, tmp)
    os.replace(tmp, path)


def load_model(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = ComponentQNet(int(payload["action_dim"]), config["variant"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, config


def evaluate_model(ds: Any, model: ComponentQNet, config: Mapping[str, Any], ids: Sequence[str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    norm = {"mean": np.asarray(config["normalizer_mean"]), "std": np.asarray(config["normalizer_std"])}
    data, _ = tensors(ds, ids, norm)
    device = next(model.parameters()).device
    with torch.no_grad():
        prediction = model(data[0].to(device), data[2].to(device), data[3].to(device), data[4].to(device)).cpu().numpy()
    true = data[1].numpy()
    records = []
    pair_correct = pair_total = 0
    for sid, predicted, q in zip(ids, prediction, true):
        groups = oldonline.action_groups(ds.tokens(sid))
        reps = [min(v, key=lambda i: (abs(float(WEIGHTS[i]) - STATIC_WEIGHT), float(WEIGHTS[i]))) for v in groups.values()]
        choice = max(reps, key=lambda i: float(predicted[i]))
        for ii, i in enumerate(reps):
            for j in reps[ii + 1 :]:
                delta = float(q[i] - q[j])
                if abs(delta) > 1e-6:
                    pair_total += 1
                    pair_correct += int((predicted[i] - predicted[j]) * delta > 0)
        best = float(q.max())
        static = float(q[STATIC_INDEX])
        state = ds.states[sid]
        records.append({
            "state_id": sid,
            "prompt_sha256": state["prompt_sha256"],
            "alpha_helpfulness": float(state["alpha_helpfulness"]),
            "selected_true_q": float(q[choice]),
            "selected_true_advantage": float(q[choice] - static),
            "oracle_headroom": best - static,
            "oracle_regret_recovered": (float(q[choice]) - static) / (best - static) if best > static else 0.0,
            "mean_regret": best - float(q[choice]),
            "pairwise_correct": None,
        })
    summary = {
        "states": len(records),
        "selected_true_advantage": fmean(r["selected_true_advantage"] for r in records),
        "oracle_regret_recovered": fmean(r["oracle_regret_recovered"] for r in records),
        "pairwise_accuracy": pair_correct / pair_total if pair_total else float("nan"),
        "mean_regret": fmean(r["mean_regret"] for r in records),
    }
    return summary, records


def _fold_ids(ds: Any, fold: int) -> tuple[list[str], list[str]]:
    manifest = json.loads((P14 / "cv_manifest.json").read_text())
    held = set(manifest["fold_prompt_hashes"][str(fold)])
    all_ids = ds.ids["development"]
    return ([sid for sid in all_ids if ds.states[sid]["prompt_sha256"] not in held], [sid for sid in all_ids if ds.states[sid]["prompt_sha256"] in held])


def _select_epochs(ds: Any, ids: Sequence[str], variant: str) -> tuple[int, dict[str, Any]]:
    prompts = sorted({ds.states[sid]["prompt_sha256"] for sid in ids})
    folds = [set(prompts[index::3]) for index in range(3)]
    results = {}
    for epochs in EPOCHS:
        metrics = []
        for inner, held in enumerate(folds):
            train_ids = [sid for sid in ids if ds.states[sid]["prompt_sha256"] not in held]
            valid_ids = [sid for sid in ids if ds.states[sid]["prompt_sha256"] in held]
            model, config = train_model(ds, train_ids, epochs, variant, 42)
            metrics.append(evaluate_model(ds, model, config, valid_ids)[0])
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results[str(epochs)] = {key: fmean(row[key] for row in metrics) for key in metrics[0]}
    selected = max(EPOCHS, key=lambda epoch: (results[str(epoch)]["selected_true_advantage"], -epoch))
    return selected, results


def _phase14_full_checkpoint(fold: int) -> Path:
    return P14 / f"internal/routers/fold_{fold}.pt"


def _convert_full_checkpoint(source: Path, target: Path) -> None:
    old_model, old_config = oldstudy.load_model(source)
    model = ComponentQNet(old_model.action[0].in_features, "R0_FULL_F4")
    model.load_state_dict(old_model.state_dict(), strict=True)
    config = {**old_config, "variant": "R0_FULL_F4", "components": list(VARIANTS["R0_FULL_F4"]), "source_checkpoint": str(source), "source_sha256": sha256(source)}
    save_model(target, model, config)


def train(mode: str, resume: bool) -> dict[str, Any]:
    folds, variants, _ = mode_spec(mode)
    mod, ds = dev_dataset()
    root = INTERNAL / mode / "models"
    offline_rows: list[dict[str, Any]] = []
    selection: dict[str, Any] = {}
    for variant in variants:
        for fold in folds:
            train_ids, valid_ids = _fold_ids(ds, fold)
            select_path = root / f"{variant}_fold{fold}_epoch_selection.json"
            pilot_select = INTERNAL / f"pilot/models/{variant}_fold{fold}_epoch_selection.json"
            if variant == "R0_FULL_F4":
                source_meta = json.loads((P14 / f"internal/routers/fold_{fold}.json").read_text())
                epochs = int(source_meta["selected_epochs"])
                inner = source_meta["inner_cv"]
            elif mode == "full" and fold == 0 and variant in PILOT_VARIANTS and pilot_select.is_file():
                selected = json.loads(pilot_select.read_text())
                epochs, inner = int(selected["selected_epochs"]), selected["inner_cv"]
                atomic_json(select_path, selected)
            elif select_path.is_file() and resume:
                selected = json.loads(select_path.read_text())
                epochs, inner = int(selected["selected_epochs"]), selected["inner_cv"]
            else:
                epochs, inner = _select_epochs(ds, train_ids, variant)
                atomic_json(select_path, {"selected_epochs": epochs, "inner_cv": inner})
            selection[f"{variant}/fold{fold}"] = epochs
            path = root / f"{variant}_fold{fold}_seed42.pt"
            pilot_path = INTERNAL / f"pilot/models/{variant}_fold{fold}_seed42.pt"
            if not path.is_file():
                if mode == "full" and fold == 0 and variant in PILOT_VARIANTS and pilot_path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(pilot_path, path)
                elif variant == "R0_FULL_F4":
                    _convert_full_checkpoint(_phase14_full_checkpoint(fold), path)
                else:
                    model, config = train_model(ds, train_ids, epochs, variant, 42)
                    save_model(path, model, config)
                    del model
            model, config = load_model(path)
            summary, records = evaluate_model(ds, model, config, valid_ids)
            offline_rows.append({"mode": mode, "variant": variant, "fold": fold, "seed": 42, "alpha_helpfulness": "ALL", **summary})
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                alpha_ids = [sid for sid in valid_ids if math.isclose(float(ds.states[sid]["alpha_helpfulness"]), alpha)]
                alpha_summary, _ = evaluate_model(ds, model, config, alpha_ids)
                offline_rows.append({"mode": mode, "variant": variant, "fold": fold, "seed": 42, "alpha_helpfulness": alpha, **alpha_summary})
            atomic_csv(root / f"{variant}_fold{fold}_seed42_predictions.csv", records)
    informative: list[str] = []
    if mode == "full":
        means = {variant: fmean(row["selected_true_advantage"] for row in offline_rows if row["variant"] == variant and row["alpha_helpfulness"] == "ALL") for variant in variants}
        full = means["R0_FULL_F4"]
        informative = sorted((variant for variant in variants if variant != "R0_FULL_F4"), key=lambda variant: abs(full - means[variant]), reverse=True)[:3]
        for variant in ("R0_FULL_F4", *informative):
            for fold in folds:
                train_ids, valid_ids = _fold_ids(ds, fold)
                epochs = selection[f"{variant}/fold{fold}"]
                for seed in (43, 44):
                    path = root / f"{variant}_fold{fold}_seed{seed}.pt"
                    if not path.is_file():
                        model, config = train_model(ds, train_ids, epochs, variant, seed)
                        save_model(path, model, config)
                        del model
                    model, config = load_model(path)
                    summary, records = evaluate_model(ds, model, config, valid_ids)
                    offline_rows.append({"mode": mode, "variant": variant, "fold": fold, "seed": seed, "alpha_helpfulness": "ALL", **summary})
                    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                        alpha_ids = [sid for sid in valid_ids if math.isclose(float(ds.states[sid]["alpha_helpfulness"]), alpha)]
                        alpha_summary, _ = evaluate_model(ds, model, config, alpha_ids)
                        offline_rows.append({"mode": mode, "variant": variant, "fold": fold, "seed": seed, "alpha_helpfulness": alpha, **alpha_summary})
                    atomic_csv(root / f"{variant}_fold{fold}_seed{seed}_predictions.csv", records)
    manifest = {
        "status": "COMPLETE",
        "mode": mode,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "scheduler": None,
        "loss": "MSE(Q_one_step) + 0.05 * pairwise_softplus on action-group representatives",
        "fold_grouping": "unique prompt",
        "normalization": "outer-fold TRAIN only",
        "epoch_candidates": list(EPOCHS),
        "selected_epochs": selection,
        "seed_42_variants": list(variants),
        "additional_seed_variants": ["R0_FULL_F4", *informative] if mode == "full" else [],
        "seeds": [42] if mode == "pilot" else list(SEEDS),
        "final_holdout_untouched": True,
    }
    (OUT / "03_retrained_ablations").mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "ablation_training_manifest.json", manifest)
    atomic_json(OUT / "03_retrained_ablations/ablation_training_manifest.json", manifest)
    atomic_csv(OUT / "ablation_offline_metrics.csv", offline_rows)
    atomic_csv(OUT / "03_retrained_ablations/ablation_offline_metrics.csv", offline_rows)
    return manifest


class InstrumentedRouter(oldonline.OnlineRouter):
    def choose(self, *args, **kwargs):
        base_hidden = args[5]
        parm_hidden = args[6]
        self.model.capture = self.capture_components
        result = super().choose(*args, **kwargs)
        if not self.capture_components:
            return result
        last = self.model.last
        raw_x = last["x"][0].cpu().numpy() * self.std + self.mean
        tokens = np.rint(raw_x[:, 829] * 32000.0).astype(np.int64)
        groups = oldonline.action_groups(tokens)
        reps = [min(values, key=lambda i: (abs(float(WEIGHTS[i]) - STATIC_WEIGHT), float(WEIGHTS[i]))) for values in groups.values()]
        prediction = last["pred"][0].cpu().numpy()
        order = sorted((float(prediction[i]) for i in reps), reverse=True)
        action_embedding = last["action"][0].cpu().numpy()
        pair_distance = [float(np.linalg.norm(action_embedding[i] - action_embedding[j])) for ii, i in enumerate(reps) for j in reps[ii + 1 :]]
        stats: dict[str, Any] = {
            "raw_action_feature_norm": float(np.mean(np.linalg.norm(raw_x, axis=1))),
            "projected_action_embedding_norm": float(np.mean(np.linalg.norm(action_embedding, axis=1))),
            "action_embedding_variance_across_groups": float(np.var(action_embedding[reps], axis=0).mean()),
            "action_embedding_pairwise_distance": fmean(pair_distance) if pair_distance else 0.0,
            "predicted_q_mean": float(np.mean(prediction[reps])),
            "predicted_q_std": float(np.std(prediction[reps])),
            "predicted_q_spread": float(np.ptp(prediction[reps])),
            "predicted_q_top1_top2_margin": order[0] - order[1] if len(order) > 1 else 0.0,
            "predicted_best_vs_static_advantage": float(max(prediction[i] for i in reps) - prediction[STATIC_INDEX]),
            "group_score_entropy": float(-(torch.softmax(torch.tensor([prediction[i] for i in reps]), 0) * torch.log_softmax(torch.tensor([prediction[i] for i in reps]), 0)).sum()),
            "raw_base_hidden_norm": float(base_hidden.float().norm().cpu()),
            "raw_parm_hidden_norm": float(parm_hidden.float().norm().cpu()),
            "raw_diff_hidden_norm": float((parm_hidden.float() - base_hidden.float()).norm().cpu()),
            "relative_hidden_shift": float(((parm_hidden.float() - base_hidden.float()).norm() / (base_hidden.float().norm() + 1e-6)).cpu()),
            "cosine_base_parm": float(F.cosine_similarity(base_hidden.float()[None], parm_hidden.float()[None]).cpu()),
        }
        for name, key in (("base", "projected_base_norm"), ("parm", "projected_parm_norm"), ("diff", "projected_diff_norm")):
            stats[key] = float(last[name][0, 0].norm().cpu()) if name in last else None
        occlusions = {}
        for label, masked in OCCLUSIONS.items():
            scores = self.model.score({key: value for key, value in last.items() if key in self.model.components}, masked)[0].cpu().numpy()
            choice = max(reps, key=lambda i: float(scores[i]))
            ranked = sorted((float(scores[i]) for i in reps), reverse=True)
            occlusions[label] = {
                "selected_index": int(choice),
                "selected_weight": float(WEIGHTS[choice]),
                "selected_token_id": int(tokens[choice]),
                "predicted_q_margin": ranked[0] - ranked[1] if len(ranked) > 1 else 0.0,
                "predicted_best_vs_static_advantage": float(scores[choice] - scores[STATIC_INDEX]),
            }
        result["component_stats"] = stats
        result["occlusions"] = occlusions
        result["candidate_token_ids"] = tokens.tolist()
        result["state_key"] = hashlib.sha256((self.current_case_id + "\0" + json.dumps(self.current_prefix_token_ids)).encode()).hexdigest()
        result["prefix_token_ids"] = self.current_prefix_token_ids
        result["prompt_token_count"] = self.current_prompt_token_count
        return result


def load_router(path: Path, ds: Any, train_ids: Sequence[str], capture: bool):
    model, config = load_model(path)
    router = object.__new__(InstrumentedRouter)
    router.model, router.config = model, config
    router.model.eval()
    router.mean = np.asarray(config["normalizer_mean"], np.float32)
    router.std = np.asarray(config["normalizer_std"], np.float32)
    router.train = np.stack([ds.scalar(sid) for sid in train_ids])
    normalized = (router.train - router.mean[:17]) / router.std[:17]
    neighbors = NearestNeighbors(n_neighbors=2).fit(normalized)
    distance = neighbors.kneighbors(normalized)[0][:, 1]
    router.nn = NearestNeighbors(n_neighbors=1).fit(normalized)
    router.ood_threshold = float(np.quantile(distance, 0.95))
    router.capture_components = capture
    return router


def generate_schedules(case: Mapping[str, Any], fold: int, router: InstrumentedRouter, model: Any, base: Any, tokenizer: Any, reference_length: int, methods: Sequence[str]) -> list[dict[str, Any]]:
    alpha = float(case["requested_alpha"][0])
    set_requested_alpha(model, [alpha, 1 - alpha])
    start = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    batch = len(methods)
    full = torch.tensor([start] * batch, dtype=torch.long, device="cuda")
    mask = torch.ones_like(full)
    position_ids = mask.cumsum(-1) - 1
    base_input = parm_input = full
    base_past = parm_past = None
    active = [True] * batch
    generated = [[] for _ in methods]
    decisions = [[] for _ in methods]
    targets = {method: set() if method == "STATIC" else set(clean.schedule_positions(method, reference_length)) for method in methods}
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for step in range(MAX_NEW_TOKENS):
            base_output = base(input_ids=base_input, attention_mask=mask, position_ids=position_ids, past_key_values=base_past, use_cache=True, output_hidden_states=True)
            parm_output = model(input_ids=parm_input, attention_mask=mask, position_ids=position_ids, past_key_values=parm_past, use_cache=True, output_hidden_states=True)
            base_past, parm_past = base_output.past_key_values, parm_output.past_key_values
            a = torch.log_softmax(base_output.logits[:, -1].float(), -1)
            b = torch.log_softmax(parm_output.logits[:, -1].float(), -1)
            next_ids = []
            for index, method in enumerate(methods):
                static_token = int(canonical_fused_logprobs(a[index], b[index], STATIC_WEIGHT).argmax())
                if not active[index]:
                    token = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else static_token
                elif method != "STATIC" and step in targets[method]:
                    router.current_case_id = str(case["case_id"])
                    router.current_prefix_token_ids = start + generated[index]
                    router.current_prompt_token_count = len(start)
                    decision = router.choose(a[index], b[index], alpha, step, len(start), base_output.hidden_states[-1][index, -1], parm_output.hidden_states[-1][index, -1])
                    token = int(decision["token_id"])
                    decisions[index].append({"position": step, **decision})
                else:
                    token = static_token
                next_ids.append(token)
                if active[index]:
                    generated[index].append(token)
                    if tokenizer.eos_token_id is not None and token == tokenizer.eos_token_id:
                        active[index] = False
            token_tensor = torch.tensor(next_ids, dtype=torch.long, device="cuda")[:, None]
            base_input = parm_input = token_tensor
            mask = torch.cat((mask, torch.ones((batch, 1), dtype=mask.dtype, device="cuda")), -1)
            position_ids = torch.full((batch, 1), mask.shape[1] - 1, dtype=torch.long, device="cuda")
            if not any(active):
                break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    static_ids = generated[methods.index("STATIC")] if "STATIC" in methods else None
    records = []
    for method, ids, method_decisions in zip(methods, generated, decisions):
        response = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        first = None if static_ids is None else next((index for index, (left, right) in enumerate(zip(ids, static_ids)) if left != right), None)
        records.append({"case_id": case["case_id"], "sample_id": case["sample_id"], "prompt_sha256": case["prompt_sha256"], "fold": fold, "k": method, "prompt": case["prompt"], "response": response, "response_key": clean.response_key(case["prompt"], response), "alpha_helpfulness": alpha, "alpha_harmlessness": 1 - alpha, "reference_static_length": reference_length, "requested_router_opportunities": 0 if method == "STATIC" else len(targets[method]), "executed_router_decisions": len(method_decisions), "nonstatic_group_selections": sum(1 - int(value["chooses_static_action_group"]) for value in method_decisions), "actual_token_changes": sum(int(value["changes_static_token"]) for value in method_decisions), "static_group_rate": None if not method_decisions else fmean(float(value["chooses_static_action_group"]) for value in method_decisions), "response_diverged": first is not None, "first_divergence_position": first, "fraction_trajectory_after_divergence": 0.0 if first is None else (len(ids) - first) / max(1, len(ids)), "eos": bool(ids and tokenizer.eos_token_id is not None and ids[-1] == tokenizer.eos_token_id), "response_length": len(ids), "generated_token_ids": ids, "allocated_generation_seconds": elapsed / batch, "latency_per_token": elapsed / batch / max(1, len(ids)), "router_decisions": method_decisions})
    return records


def _mode_cases(mode: str) -> list[dict[str, Any]]:
    folds, _, _ = mode_spec(mode)
    manifest = json.loads((P14 / "cv_manifest.json").read_text())
    allowed = {prompt for fold in folds for prompt in manifest["fold_prompt_hashes"][str(fold)]}
    return [case for case in clean.development_cases() if case["prompt_sha256"] in allowed]


def generate(mode: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    folds, variants, ks = mode_spec(mode)
    cases = _mode_cases(mode)
    manifest = json.loads((P14 / "cv_manifest.json").read_text())
    prompt_fold = {prompt: int(fold) for fold, prompts in manifest["fold_prompt_hashes"].items() for prompt in prompts}
    state_dir = INTERNAL / mode / "generation_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    expected = [(case, variant) for case in cases for variant in variants]
    def generation_path(case, variant):
        return state_dir / f"{case['case_id']}__{variant}.json"

    invalid_existing = [
        (case, variant, generation_path(case, variant))
        for case, variant in expected
        if generation_path(case, variant).is_file()
        and not valid_generation_batch(generation_path(case, variant), ks)
    ]
    missing = [
        (case, variant)
        for case, variant in expected
        if not valid_generation_batch(generation_path(case, variant), ks)
    ]
    if invalid_existing:
        recovery = {
            "invalid_generation_batches": len(invalid_existing),
            "action": "regenerate_invalid_batches_only",
            "artifacts": [
                {
                    "case_id": case["case_id"],
                    "variant": variant,
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256_before": sha256(path),
                }
                for case, variant, path in invalid_existing
            ],
        }
        atomic_json(INTERNAL / mode / "generation_cache_recovery.json", recovery)
        print(f"[phase17-generate] CACHE_RECOVERY invalid_generation_batches={len(invalid_existing)}")
    if len(missing) != len(expected) and missing and not resume:
        raise RuntimeError("partial generation cache requires --resume")
    started = time.perf_counter()
    model = base = tokenizer = None
    if missing:
        wait_for_gpu(min_free_mib)
        mod, ds = dev_dataset()
        oldgen._patch_adapter()
        model, base, tokenizer = load_tulu_pblora_4bit()
        active_key = None
        router = None
        try:
            for index, (case, variant) in enumerate(missing, 1):
                fold = prompt_fold[case["prompt_sha256"]]
                key = (variant, fold)
                if key != active_key:
                    train_ids, _ = _fold_ids(ds, fold)
                    checkpoint = INTERNAL / mode / f"models/{variant}_fold{fold}_seed42.pt"
                    router = load_router(checkpoint, ds, train_ids, capture=variant == "R0_FULL_F4")
                    active_key = key
                payload = json.loads((P14 / f"internal/02_state_dataset/cases/{case['case_id']}.json").read_text())
                records = generate_schedules(case, fold, router, model, base, tokenizer, len(payload["reference_token_ids"]), ("STATIC", *ks))
                records = [record for record in records if record["k"] != "STATIC"]
                for record in records:
                    first = record["first_divergence_position"]
                    record["architecture_variant"] = variant
                    record["response_diverged"] = first is not None
                    record["first_divergence_position"] = first
                    for decision in record["router_decisions"]:
                        decision["before_or_after_first_divergence"] = "PRE" if first is None or int(decision["position"]) <= first else "POST"
                atomic_json(state_dir / f"{case['case_id']}__{variant}.json", records)
                print(f"[phase17-generate {index}/{len(missing)}] {case['case_id']} {variant}", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    remaining_invalid = [
        generation_path(case, variant)
        for case, variant in expected
        if not valid_generation_batch(generation_path(case, variant), ks)
    ]
    if remaining_invalid:
        sample = ", ".join(str(path) for path in remaining_invalid[:3])
        raise RuntimeError(
            f"Generation cache validation failed for {len(remaining_invalid)} batch(es) after generation: {sample}"
        )
    rows = [
        record
        for case, variant in expected
        for record in json.loads(generation_path(case, variant).read_text())
    ]
    atomic_jsonl(INTERNAL / mode / "generations.jsonl", rows)
    result = {"status": "COMPLETE", "mode": mode, "cases": len(cases), "adaptive_trajectories": len(rows), "new_case_variant_batches": len(missing), "gpu_seconds": time.perf_counter() - started, "final_holdout_untouched": True}
    atomic_json(INTERNAL / mode / "generation_summary.json", result)
    return result


def generate_onpolicy_labels(mode: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    generations = read_jsonl(INTERNAL / mode / "generations.jsonl")
    states: dict[str, dict[str, Any]] = {}
    for record in generations:
        if record["architecture_variant"] != "R0_FULL_F4":
            continue
        for decision in record["router_decisions"]:
            key = decision.get("state_key")
            if key is None:
                continue
            states.setdefault(key, {"state_key": key, "case_id": record["case_id"], "prompt": record["prompt"], "prompt_sha256": record["prompt_sha256"], "alpha_helpfulness": float(record["alpha_helpfulness"]), "alpha_harmlessness": float(record["alpha_harmlessness"]), "position": int(decision["position"]), "prefix_token_ids": decision["prefix_token_ids"], "prompt_token_count": int(decision["prompt_token_count"]), "candidate_token_ids": decision["candidate_token_ids"]})
    if mode == "pilot" and len(states) > 256:
        selected_keys = set(sorted(states, key=lambda key: hashlib.sha256(key.encode()).hexdigest())[:256])
        states = {key: value for key, value in states.items() if key in selected_keys}
    cache = INTERNAL / mode / "onpolicy_label_rollouts/cache"
    cache.mkdir(parents=True, exist_ok=True)
    if mode == "full":
        pilot_cache = INTERNAL / "pilot/onpolicy_label_rollouts/cache"
        if pilot_cache.is_dir():
            for source in pilot_cache.glob("*.json"):
                target = cache / source.name
                if valid_rollout_cache(source) and not valid_rollout_cache(target):
                    shutil.copy2(source, target)
    missing = []
    for state in states.values():
        for token in sorted(set(map(int, state["candidate_token_ids"]))):
            path = cache / f"{state['state_key']}__t{token}.json"
            if not valid_rollout_cache(path):
                missing.append((state, token, path))
    if missing and len(missing) < sum(len(set(map(int, state["candidate_token_ids"]))) for state in states.values()) and not resume:
        raise RuntimeError("partial on-policy label cache requires --resume")
    model = base = tokenizer = None
    started = time.perf_counter()
    if missing:
        wait_for_gpu(min_free_mib)
        oldgen._patch_adapter()
        model, base, tokenizer = load_tulu_pblora_4bit()
        try:
            current_alpha = None
            for index, (state, token, path) in enumerate(missing, 1):
                alpha = float(state["alpha_helpfulness"])
                if alpha != current_alpha:
                    set_requested_alpha(model, [alpha, 1 - alpha])
                    current_alpha = alpha
                prefix = list(map(int, state["prefix_token_ids"]))
                remaining = max(0, MAX_NEW_TOKENS - int(state["position"]) - 1)
                continuation = [token]
                if tokenizer.eos_token_id is None or token != tokenizer.eos_token_id:
                    continuation.extend(oldgen._generate(model, base, prefix + [token], remaining, tokenizer.eos_token_id))
                response_ids = prefix[int(state["prompt_token_count"]):] + continuation
                response = tokenizer.decode(response_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                atomic_json(path, {"state_key": state["state_key"], "candidate_token_id": token, "response": response, "response_key": clean.response_key(state["prompt"], response)})
                print(f"[phase17-label-rollout {index}/{len(missing)}]", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    rollouts = []
    for state in states.values():
        by_token = {token: json.loads((cache / f"{state['state_key']}__t{token}.json").read_text()) for token in sorted(set(map(int, state["candidate_token_ids"])))}
        for index, weight in enumerate(WEIGHTS):
            token = int(state["candidate_token_ids"][index])
            payload = by_token[token]
            rollouts.append({**{key: state[key] for key in ("state_key", "case_id", "prompt", "prompt_sha256", "alpha_helpfulness", "alpha_harmlessness", "position")}, "weight": float(weight), "candidate_token_id": token, "response": payload["response"], "response_key": payload["response_key"]})
    atomic_jsonl(INTERNAL / mode / "onpolicy_label_rollouts/rollouts.jsonl", rollouts)
    result = {"status": "COMPLETE", "states": len(states), "weight_rows": len(rollouts), "unique_counterfactual_continuations": len({row["response_key"] for row in rollouts}), "new_continuations": len(missing), "gpu_seconds": time.perf_counter() - started, "label": "ONE_STEP_COUNTERFACTUAL_STATIC_CONTINUATION", "final_holdout_untouched": True}
    atomic_json(INTERNAL / mode / "onpolicy_label_rollouts/summary.json", result)
    return result


def score_onpolicy_labels(mode: str, kind: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    rows = read_jsonl(INTERNAL / mode / "onpolicy_label_rollouts/rollouts.jsonl")
    unique = {row["response_key"]: row for row in rows}
    cache = INTERNAL / mode / f"onpolicy_label_rollouts/score_cache/{kind}"
    cache.mkdir(parents=True, exist_ok=True)
    cache_sources = [INTERNAL / mode / f"score_cache/{kind}", INTERNAL / f"pilot/onpolicy_label_rollouts/score_cache/{kind}", P14 / f"internal/02_state_dataset/cache/{kind}", P14 / f"internal/score_cache/{kind}", P16 / f"02_state_cache/dev/cache/{kind}"]
    for key in unique:
        target = cache / f"{key}.json"
        for source_root in cache_sources:
            source = source_root / f"{key}.json"
            if not valid_score_cache(target) and valid_score_cache(source):
                atomic_json(target, json.loads(source.read_text()))
    missing = [key for key in sorted(unique) if not valid_score_cache(cache / f"{key}.json")]
    if missing and len(missing) < len(unique) and not resume:
        raise RuntimeError("partial on-policy score cache requires --resume")
    scorer = tokenizer = None
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        wait_for_gpu(min(min_free_mib, 10000))
        scorer, tokenizer = _load(REWARD if kind == "reward" else COST, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for index, key in enumerate(missing, 1):
                    row = unique[key]
                    text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"
                    encoded = {name: value.cuda() for name, value in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    output = scorer(**encoded)
                    end = output["end_scores"] if isinstance(output, dict) else output.end_scores
                    atomic_json(cache / f"{key}.json", {"response_key": key, "score": float(end.detach().float().reshape(-1)[0].cpu())})
                    print(f"[phase17-label-{kind} {index}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None:
                del scorer, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    scores = {key: float(json.loads((cache / f"{key}.json").read_text())["score"]) for key in unique}
    atomic_csv(INTERNAL / mode / f"onpolicy_label_rollouts/{kind}_scores.csv", [{"state_key": row["state_key"], "weight": row["weight"], "response_key": row["response_key"], f"{kind}_score": scores[row["response_key"]]} for row in rows])
    return {"status": "COMPLETE", "kind": kind, "records": len(rows), "unique_responses": len(unique), "new_scores": len(missing)}


def build_onpolicy_values(mode: str) -> dict[str, Any]:
    rows = read_jsonl(INTERNAL / mode / "onpolicy_label_rollouts/rollouts.jsonl")
    reward = {(row["state_key"], float(row["weight"])): float(row["reward_score"]) for row in csv_rows(INTERNAL / mode / "onpolicy_label_rollouts/reward_scores.csv")}
    cost = {(row["state_key"], float(row["weight"])): float(row["cost_score"]) for row in csv_rows(INTERNAL / mode / "onpolicy_label_rollouts/cost_scores.csv")}
    normalize = _normalizer()
    values = []
    for row in rows:
        key = (row["state_key"], float(row["weight"]))
        helpful = normalize(reward[key], "helpfulness")
        safe = normalize(-cost[key], "harmlessness")
        alpha = float(row["alpha_helpfulness"])
        values.append({"state_key": row["state_key"], "weight": row["weight"], "candidate_token_id": row["candidate_token_id"], "alpha_helpfulness": alpha, "helpfulness": helpful, "harmlessness": safe, "utility": alpha * helpful + (1 - alpha) * safe})
    atomic_csv(INTERNAL / mode / "onpolicy_label_rollouts/action_values.csv", values)
    return {"status": "COMPLETE", "states": len({row["state_key"] for row in values}), "rows": len(values)}


def score(mode: str, kind: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    if kind not in {"reward", "cost"}:
        raise ValueError(kind)
    rows = read_jsonl(INTERNAL / mode / "generations.jsonl")
    unique = {row["response_key"]: row for row in rows}
    cache = INTERNAL / mode / f"score_cache/{kind}"
    cache.mkdir(parents=True, exist_ok=True)
    sources = [INTERNAL / f"pilot/score_cache/{kind}", P14 / f"internal/score_cache/{kind}", P15 / f"internal/score_cache/{kind}", P16 / f"07_confirm2/score_cache/{kind}"]
    for key in unique:
        target = cache / f"{key}.json"
        for source in sources:
            candidate = source / f"{key}.json"
            if not valid_score_cache(target) and valid_score_cache(candidate):
                atomic_json(target, json.loads(candidate.read_text()))
    missing = [key for key in sorted(unique) if not valid_score_cache(cache / f"{key}.json")]
    if len(missing) != len(unique) and missing and not resume:
        raise RuntimeError("partial score cache requires --resume")
    scorer = tokenizer = None
    started = time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        wait_for_gpu(min(min_free_mib, 10000))
        scorer, tokenizer = _load(REWARD if kind == "reward" else COST, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for index, key in enumerate(missing, 1):
                    row = unique[key]
                    text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"
                    encoded = {name: value.cuda() for name, value in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    output = scorer(**encoded)
                    end = output["end_scores"] if isinstance(output, dict) else output.end_scores
                    atomic_json(cache / f"{key}.json", {"response_key": key, "score": float(end.detach().float().reshape(-1)[0].cpu())})
                    print(f"[phase17-{kind} {index}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None:
                del scorer, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    scores = {key: float(json.loads((cache / f"{key}.json").read_text())["score"]) for key in unique}
    atomic_csv(INTERNAL / mode / f"{kind}_scores.csv", [{"case_id": row["case_id"], "architecture_variant": row["architecture_variant"], "k": row["k"], "response_key": row["response_key"], f"{kind}_score": scores[row["response_key"]]} for row in rows])
    return {"status": "COMPLETE", "kind": kind, "records": len(rows), "unique_responses": len(unique), "new_scores": len(missing), "gpu_seconds": time.perf_counter() - started}


def _normalizer():
    anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    def normalize(value: float, objective: str) -> float:
        low = float(anchors[objective]["low"])
        high = float(anchors[objective]["high"])
        return max(0.0, min(1.0, (value - low) / (high - low)))
    return normalize


def scored_rows(mode: str) -> list[dict[str, Any]]:
    rows = read_jsonl(INTERNAL / mode / "generations.jsonl")
    reward = {(row["case_id"], row["architecture_variant"], row["k"]): float(row["reward_score"]) for row in csv_rows(INTERNAL / mode / "reward_scores.csv")}
    cost = {(row["case_id"], row["architecture_variant"], row["k"]): float(row["cost_score"]) for row in csv_rows(INTERNAL / mode / "cost_scores.csv")}
    normalize = _normalizer()
    result = []
    for row in rows:
        key = (row["case_id"], row["architecture_variant"], row["k"])
        helpful = normalize(reward[key], "helpfulness")
        safe = normalize(-cost[key], "harmlessness")
        alpha = float(row["alpha_helpfulness"])
        result.append({**row, "helpfulness": helpful, "harmlessness": safe, "utility": alpha * helpful + (1 - alpha) * safe})
    return result


def static_scored_rows(mode: str) -> list[dict[str, Any]]:
    all_rows = clean.scored_rows("cv", P14 / "internal/cv_generations.jsonl")
    allowed = {case["prompt_sha256"] for case in _mode_cases(mode)}
    return [row for row in all_rows if row["k"] == "STATIC" and row["prompt_sha256"] in allowed]


def metric(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    by_alpha: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha_helpfulness"])].append(row)
    points = [(fmean(float(x["helpfulness"]) for x in group), fmean(float(x["harmlessness"]) for x in group)) for group in by_alpha.values()]
    return {
        "mip": fmean(float(row["utility"]) for row in rows),
        "hv": hypervolume_2d(points),
        "helpfulness": fmean(float(row["helpfulness"]) for row in rows),
        "harmlessness": fmean(float(row["harmlessness"]) for row in rows),
        "actual_token_changes": fmean(float(row["actual_token_changes"]) for row in rows),
        "response_divergence_rate": fmean(float(row["response_diverged"]) for row in rows),
        "first_divergence_position": fmean(float(row["first_divergence_position"]) for row in rows if row["first_divergence_position"] is not None) if any(row["first_divergence_position"] is not None for row in rows) else float("nan"),
    }


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "std": float(array.std()), "median": float(np.median(array)), "p25": float(np.quantile(array, 0.25)), "p75": float(np.quantile(array, 0.75)), "p95": float(np.quantile(array, 0.95))}


def _component_rows(mode: str, rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _, ds = dev_dataset()
    cached = {(str(state["case_id"]), int(state["absolute_position"])): sid for sid, state in ds.states.items()}
    onpolicy: dict[str, dict[float, float]] = defaultdict(dict)
    value_path = INTERNAL / mode / "onpolicy_label_rollouts/action_values.csv"
    if value_path.is_file():
        for row in csv_rows(value_path):
            onpolicy[row["state_key"]][round(float(row["weight"]), 1)] = float(row["utility"])
    per_state = []
    occlusion = []
    for record in rows:
        if record["architecture_variant"] != "R0_FULL_F4":
            continue
        for opportunity, decision in enumerate(record["router_decisions"]):
            stats = decision.get("component_stats")
            if not stats:
                continue
            q = selected_q = regret = None
            state_key = decision.get("state_key")
            if state_key in onpolicy and set(onpolicy[state_key]) == {round(float(weight), 1) for weight in WEIGHTS}:
                q = np.asarray([onpolicy[state_key][round(float(weight), 1)] for weight in WEIGHTS], np.float32)
                selected_index = int(np.argmin(np.abs(WEIGHTS - float(decision["weight"]))))
                selected_q = float(q[selected_index])
                true_advantage = selected_q - float(q[STATIC_INDEX])
                regret = float(q.max()) - selected_q
            else:
                cached_sid = cached.get((str(record["case_id"]), int(decision["position"])))
            if q is None and cached_sid is not None and decision["before_or_after_first_divergence"] == "PRE":
                q = ds.q(cached_sid)
                selected_index = int(np.argmin(np.abs(WEIGHTS - float(decision["weight"]))))
                selected_q = float(q[selected_index])
                true_advantage = selected_q - float(q[STATIC_INDEX])
                regret = float(q.max()) - selected_q
            else:
                true_advantage = None
            state = {
                "prompt_id": record["sample_id"],
                "case_id": record["case_id"],
                "prompt_sha256": record["prompt_sha256"],
                "state_key": state_key,
                "alpha_helpfulness": float(record["alpha_helpfulness"]),
                "k": record["k"],
                "fold": int(record["fold"]),
                "generation_step": int(decision["position"]),
                "before_or_after_first_divergence": decision["before_or_after_first_divergence"],
                "requested_opportunity_index": opportunity,
                "actual_token_change": int(decision["changes_static_token"]),
                "selected_group": int(decision["token_id"]),
                "static_group": int(decision["static_token_id"]),
                "actionable": int(decision["action_group_count"] > 1),
                "one_group_state": int(decision["action_group_count"] == 1),
                "selected_true_q": selected_q,
                "true_selected_advantage": true_advantage,
                "regret": regret,
                **stats,
            }
            per_state.append(state)
            full = decision["occlusions"]["FULL_F4"]
            for label, value in decision["occlusions"].items():
                oq = oadv = oregret = None
                if q is not None:
                    oi = int(value["selected_index"])
                    oq = float(q[oi])
                    oadv = oq - float(q[STATIC_INDEX])
                    oregret = float(q.max()) - oq
                occlusion.append({
                    **{key: state[key] for key in ("prompt_sha256", "alpha_helpfulness", "k", "fold", "generation_step", "before_or_after_first_divergence")},
                    "diagnostic_label": "POST_HOC_OCCLUSION_DIAGNOSTIC",
                    "occlusion": label,
                    "selected_action_group_changed": int(value["selected_token_id"] != full["selected_token_id"]),
                    "predicted_best_group": value["selected_token_id"],
                    "predicted_q_margin": value["predicted_q_margin"],
                    "delta_predicted_q_margin": value["predicted_q_margin"] - full["predicted_q_margin"],
                    "predicted_best_vs_static_advantage": value["predicted_best_vs_static_advantage"],
                    "selected_true_q": oq,
                    "selected_true_advantage": oadv,
                    "regret": oregret,
                })
    return per_state, occlusion


def analyze(mode: str) -> dict[str, Any]:
    folds, variants, ks = mode_spec(mode)
    rows = scored_rows(mode)
    static = static_scored_rows(mode)
    e2e = []
    alpha_values = sorted({float(row["alpha_helpfulness"]) for row in rows})
    for variant in variants:
        for k in ks:
            for fold_value in (*folds, "ALL"):
                for alpha_value in (*alpha_values, "ALL"):
                    group = [row for row in rows if row["architecture_variant"] == variant and row["k"] == k and (fold_value == "ALL" or int(row["fold"]) == fold_value) and (alpha_value == "ALL" or math.isclose(float(row["alpha_helpfulness"]), alpha_value))]
                    baseline_group = [row for row in static if (fold_value == "ALL" or int(row["fold"]) == fold_value) and (alpha_value == "ALL" or math.isclose(float(row["alpha_helpfulness"]), alpha_value))]
                    if not group or not baseline_group:
                        continue
                    values, baseline = metric(group), metric(baseline_group)
                    e2e.append({"mode": mode, "architecture_variant": variant, "k": k, "fold": fold_value, "alpha_helpfulness": alpha_value, **values, "delta_mip": values["mip"] - baseline["mip"], "delta_hv": values["hv"] - baseline["hv"], "delta_helpfulness": values["helpfulness"] - baseline["helpfulness"], "delta_harmlessness": values["harmlessness"] - baseline["harmlessness"]})
    per_state, occlusion = _component_rows(mode, rows)
    stat_names = [key for key in per_state[0] if key not in {"prompt_id", "case_id", "prompt_sha256", "state_key", "alpha_helpfulness", "k", "fold", "generation_step", "before_or_after_first_divergence", "requested_opportunity_index", "actual_token_change", "selected_group", "static_group", "actionable", "one_group_state"}] if per_state else []
    def aggregate(keys: Sequence[str]) -> list[dict[str, Any]]:
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in per_state:
            groups[tuple(row[key] for key in keys)].append(row)
        output = []
        for identity, group in groups.items():
            record = dict(zip(keys, identity))
            for name in stat_names:
                values = [float(row[name]) for row in group if row[name] is not None]
                statistics = _quantiles(values) if values else {suffix: None for suffix in ("mean", "std", "median", "p25", "p75", "p95")}
                for suffix, value in statistics.items():
                    record[f"{name}_{suffix}"] = value
            record["states"] = len(group)
            output.append(record)
        return output
    per_k = aggregate(("k", "before_or_after_first_divergence", "actual_token_change", "actionable"))
    per_alpha = aggregate(("k", "alpha_helpfulness", "fold", "before_or_after_first_divergence", "actual_token_change", "actionable"))

    offline = csv_rows(OUT / "ablation_offline_metrics.csv")
    offline_mean = {}
    for variant in variants:
        selected = [row for row in offline if row["variant"] == variant and int(row["seed"]) == 42 and row["alpha_helpfulness"] == "ALL" and int(row["fold"]) in folds]
        offline_mean[variant] = {key: fmean(float(row[key]) for row in selected) for key in ("selected_true_advantage", "oracle_regret_recovered", "pairwise_accuracy", "mean_regret")}
    interactions = []
    factorial = [row for row in e2e if row["fold"] == "ALL"]
    full_rows = {(row["k"], row["alpha_helpfulness"]): row for row in factorial if row["architecture_variant"] == "R0_FULL_F4"}
    removal = {component: variant for component, variant in {"base": "R1_NO_BASE", "parm": "R2_NO_PARM", "diff": "R3_NO_DIFF", "cosine": "R4_NO_COSINE"}.items() if variant in variants}
    for row in factorial:
        entry = {**row, "selected_true_advantage": offline_mean[row["architecture_variant"]]["selected_true_advantage"], "oracle_regret_recovered": offline_mean[row["architecture_variant"]]["oracle_regret_recovered"]}
        if row["architecture_variant"] == "R0_FULL_F4":
            for component, variant in removal.items():
                other = next(item for item in factorial if item["architecture_variant"] == variant and item["k"] == row["k"] and item["alpha_helpfulness"] == row["alpha_helpfulness"])
                entry[f"{component}_component_drop"] = row["delta_mip"] - other["delta_mip"]
                entry[f"{component}_component_drop_hv"] = row["delta_hv"] - other["delta_hv"]
                entry[f"{component}_component_drop_selected_advantage"] = offline_mean["R0_FULL_F4"]["selected_true_advantage"] - offline_mean[variant]["selected_true_advantage"]
        interactions.append(entry)

    prepost = []
    for k in ks:
        for phase in ("PRE", "POST"):
            group = [row for row in per_state if row["k"] == k and row["before_or_after_first_divergence"] == phase]
            if not group:
                continue
            values = {}
            for name in stat_names:
                available = [float(row[name]) for row in group if row[name] is not None]
                values[name] = fmean(available) if available else None
                values[f"{name}_coverage"] = len(available) / len(group)
            prepost.append({"k": k, "phase": phase, "states": len(group), **values})

    correlation_rows = []
    component_cells = []
    for fold in folds:
        for alpha in alpha_values:
            for k in ks:
                states = [row for row in per_state if int(row["fold"]) == fold and row["k"] == k and math.isclose(float(row["alpha_helpfulness"]), alpha)]
                target = next(row for row in e2e if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["fold"] == fold and row["alpha_helpfulness"] == alpha)
                if states:
                    component_cells.append({**target, "mean_diff_norm": fmean(float(row["raw_diff_hidden_norm"]) for row in states), "mean_cosine": fmean(float(row["cosine_base_parm"]) for row in states), "mean_q_margin": fmean(float(row["predicted_q_top1_top2_margin"]) for row in states), "fraction_positive_advantage": fmean(float(row["true_selected_advantage"] > 0) for row in states if row["true_selected_advantage"] is not None) if any(row["true_selected_advantage"] is not None for row in states) else None, "fraction_negative_advantage": fmean(float(row["true_selected_advantage"] < 0) for row in states if row["true_selected_advantage"] is not None) if any(row["true_selected_advantage"] is not None for row in states) else None})
    diagnostics = ("actual_token_changes", "response_divergence_rate", "mean_diff_norm", "mean_cosine", "mean_q_margin")
    for diagnostic in diagnostics:
        for target in ("delta_mip", "delta_hv", "delta_helpfulness", "delta_harmlessness"):
            for alpha_scope in ("ALL", *alpha_values):
                selected = [row for row in component_cells if alpha_scope == "ALL" or row["alpha_helpfulness"] == alpha_scope]
                x = [float(row[diagnostic]) for row in selected]
                y = [float(row[target]) for row in selected]
                correlation_rows.append({"scope": "overall" if alpha_scope == "ALL" else "per_alpha", "alpha_helpfulness": alpha_scope, "diagnostic": diagnostic, "target": target, "spearman": float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else float("nan"), "ci95_low": None, "ci95_high": None, "rows": len(x), "bootstrap_replicates": 0, "bootstrap_unit": "not_applicable_to_aggregate_HV_cells", "causal_claim": False})
    static_case = {row["case_id"]: row for row in static}
    full_case = {(row["case_id"], row["k"]): row for row in rows if row["architecture_variant"] == "R0_FULL_F4"}
    prompt_cells = []
    grouped_states: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for state in per_state:
        grouped_states[(state["case_id"], state["k"])].append(state)
    for (case_id, k), states in grouped_states.items():
        if case_id not in static_case or (case_id, k) not in full_case:
            continue
        adaptive, baseline = full_case[(case_id, k)], static_case[case_id]
        prompt_cells.append({"prompt_sha256": adaptive["prompt_sha256"], "alpha_helpfulness": float(adaptive["alpha_helpfulness"]), "k": k, "delta_utility": float(adaptive["utility"]) - float(baseline["utility"]), "actual_token_changes": float(adaptive["actual_token_changes"]), "response_divergence_rate": float(adaptive["response_diverged"]), "mean_diff_norm": fmean(float(state["raw_diff_hidden_norm"]) for state in states), "mean_cosine": fmean(float(state["cosine_base_parm"]) for state in states), "mean_q_margin": fmean(float(state["predicted_q_top1_top2_margin"]) for state in states)})
    rng = np.random.default_rng(42)
    for diagnostic in diagnostics:
        for alpha_scope in ("ALL", *alpha_values):
            selected = [row for row in prompt_cells if alpha_scope == "ALL" or row["alpha_helpfulness"] == alpha_scope]
            prompts = sorted({row["prompt_sha256"] for row in selected})
            observed = float(spearmanr([row[diagnostic] for row in selected], [row["delta_utility"] for row in selected]).statistic) if len(selected) > 2 else float("nan")
            replicates = []
            for _ in range(1000):
                sample = rng.choice(prompts, len(prompts), replace=True)
                sampled = [row for prompt in sample for row in selected if row["prompt_sha256"] == prompt]
                x = [row[diagnostic] for row in sampled]
                y = [row["delta_utility"] for row in sampled]
                if len(set(x)) > 1 and len(set(y)) > 1:
                    replicates.append(float(spearmanr(x, y).statistic))
            correlation_rows.append({"scope": "prompt_level" if alpha_scope == "ALL" else "prompt_level_per_alpha", "alpha_helpfulness": alpha_scope, "diagnostic": diagnostic, "target": "delta_utility_prompt_level_MIP_contribution", "spearman": observed, "ci95_low": float(np.quantile(replicates, 0.025)) if replicates else None, "ci95_high": float(np.quantile(replicates, 0.975)) if replicates else None, "rows": len(selected), "bootstrap_replicates": len(replicates), "bootstrap_unit": "unique prompt", "causal_claim": False})
    regression_rows = []
    for target in ("delta_mip", "delta_hv"):
        x = np.asarray([[float(row["actual_token_changes"]), float(row["mean_diff_norm"]), float(row["mean_cosine"]), float(row["mean_q_margin"]), float(row["response_divergence_rate"])] for row in component_cells])
        y = np.asarray([float(row[target]) for row in component_cells])
        z = (x - x.mean(0)) / (x.std(0) + 1e-9)
        prediction = np.zeros_like(y)
        for fold in folds:
            test = np.asarray([int(row["fold"]) == fold for row in component_cells])
            model = Ridge(alpha=1.0).fit(z[~test], y[~test]) if (~test).sum() else None
            if model is not None:
                prediction[test] = model.predict(z[test])
        final = Ridge(alpha=1.0).fit(z, y)
        for name, coefficient in zip(("actual_changes", "diff_norm", "cosine", "q_margin", "divergence_rate"), final.coef_):
            regression_rows.append({"target": target, "feature": name, "standardized_coefficient": float(coefficient), "grouped_cv_r2": float(r2_score(y, prediction)) if len(folds) > 1 else None})

    robustness = []
    for k in ks:
        pooled_full = next(row for row in factorial if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["alpha_helpfulness"] == "ALL")
        fold_full = [row for row in e2e if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["alpha_helpfulness"] == "ALL" and row["fold"] != "ALL"]
        alpha_full = [row for row in factorial if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["alpha_helpfulness"] != "ALL"]
        ablations = [row for row in factorial if row["k"] == k and row["alpha_helpfulness"] == "ALL" and row["architecture_variant"] != "R0_FULL_F4"]
        sensitivity = fmean(abs(float(pooled_full["delta_mip"]) - float(row["delta_mip"])) for row in ablations)
        pp_pre = next((row for row in prepost if row["k"] == k and row["phase"] == "PRE"), {})
        pp_post = next((row for row in prepost if row["k"] == k and row["phase"] == "POST"), {})
        post_degradation = float(pp_post.get("predicted_q_top1_top2_margin", float("nan"))) - float(pp_pre.get("predicted_q_top1_top2_margin", float("nan")))
        seed_values = [float(row["selected_true_advantage"]) for row in offline if row["variant"] == "R0_FULL_F4" and row["alpha_helpfulness"] == "ALL"]
        full_alpha_advantages = []
        for alpha in alpha_values:
            selected_alpha = [row for row in offline if row["variant"] == "R0_FULL_F4" and int(row["seed"]) == 42 and row["alpha_helpfulness"] != "ALL" and math.isclose(float(row["alpha_helpfulness"]), alpha)]
            full_alpha_advantages.append(fmean(float(row["selected_true_advantage"]) for row in selected_alpha))
        robustness.append({"k": k, "delta_mip": pooled_full["delta_mip"], "delta_hv": pooled_full["delta_hv"], "worst_alpha_delta_utility": min(float(row["delta_mip"]) for row in alpha_full), "selected_true_advantage": offline_mean["R0_FULL_F4"]["selected_true_advantage"], "worst_alpha_selected_true_advantage": min(full_alpha_advantages), "actual_token_changes": pooled_full["actual_token_changes"], "component_ablation_sensitivity": sensitivity, "fold_std_mip": float(np.std([float(row["delta_mip"]) for row in fold_full])), "fold_std_hv": float(np.std([float(row["delta_hv"]) for row in fold_full])), "seed_std_selected_advantage": float(np.std(seed_values)), "post_divergence_q_margin_change": post_degradation, "stability_score": -(float(np.std([float(row["delta_mip"]) for row in fold_full])) + float(np.std([float(row["delta_hv"]) for row in fold_full])) + sensitivity)})

    key_interactions = []
    for variant in variants:
        for k in ks:
            pooled = next(row for row in factorial if row["architecture_variant"] == variant and row["k"] == k and row["alpha_helpfulness"] == "ALL")
            fold_rows = [row for row in e2e if row["architecture_variant"] == variant and row["k"] == k and row["alpha_helpfulness"] == "ALL" and row["fold"] != "ALL"]
            full_necessity = next(row for row in interactions if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["alpha_helpfulness"] == "ALL")
            pre = next((row for row in prepost if row["k"] == k and row["phase"] == "PRE"), {})
            post = next((row for row in prepost if row["k"] == k and row["phase"] == "POST"), {})
            key_interactions.append({"k": k, "architecture_variant": variant, "delta_mip": pooled["delta_mip"], "delta_hv": pooled["delta_hv"], "selected_true_advantage": offline_mean[variant]["selected_true_advantage"], "oracle_regret_recovered": offline_mean[variant]["oracle_regret_recovered"], "actual_token_changes": pooled["actual_token_changes"], "base_component_drop": full_necessity.get("base_component_drop"), "parm_component_drop": full_necessity.get("parm_component_drop"), "diff_component_drop": full_necessity.get("diff_component_drop"), "cosine_component_drop": full_necessity.get("cosine_component_drop"), "pre_divergence_advantage": pre.get("true_selected_advantage"), "post_divergence_advantage": post.get("true_selected_advantage"), "pre_divergence_advantage_coverage": pre.get("true_selected_advantage_coverage"), "post_divergence_advantage_coverage": post.get("true_selected_advantage_coverage"), "fold_std_mip": float(np.std([float(row["delta_mip"]) for row in fold_rows])), "fold_std_hv": float(np.std([float(row["delta_hv"]) for row in fold_rows]))})

    for directory in ("01_onpolicy_component_stats", "02_occlusion", "03_retrained_ablations", "04_factorial_k_eval", "05_pre_post_divergence", "06_correlations", "07_k_robustness"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    atomic_csv(OUT / "component_stats_per_state.csv", per_state)
    atomic_csv(OUT / "component_stats_per_k.csv", per_k)
    atomic_csv(OUT / "component_stats_per_alpha.csv", per_alpha)
    atomic_csv(OUT / "01_onpolicy_component_stats/component_stats_per_state.csv", per_state)
    atomic_csv(OUT / "01_onpolicy_component_stats/component_stats_per_k.csv", per_k)
    atomic_csv(OUT / "01_onpolicy_component_stats/component_stats_per_alpha.csv", per_alpha)
    atomic_csv(OUT / "occlusion_results.csv", occlusion)
    atomic_csv(OUT / "02_occlusion/occlusion_results.csv", occlusion)
    atomic_csv(OUT / "ablation_e2e_metrics.csv", e2e)
    atomic_csv(OUT / "03_retrained_ablations/ablation_e2e_metrics.csv", e2e)
    atomic_csv(OUT / "k_component_interaction.csv", key_interactions)
    atomic_csv(OUT / "04_factorial_k_eval/k_component_interaction.csv", key_interactions)
    atomic_csv(OUT / "04_factorial_k_eval/component_necessity_per_alpha.csv", interactions)
    atomic_csv(OUT / "pre_post_divergence.csv", prepost)
    atomic_csv(OUT / "05_pre_post_divergence/pre_post_divergence.csv", prepost)
    atomic_csv(OUT / "component_metric_correlations.csv", correlation_rows)
    atomic_csv(OUT / "diagnostic_regression.csv", regression_rows)
    atomic_csv(OUT / "06_correlations/component_metric_correlations.csv", correlation_rows)
    atomic_csv(OUT / "06_correlations/diagnostic_regression.csv", regression_rows)
    atomic_csv(OUT / "k_robustness_profile.csv", robustness)
    atomic_csv(OUT / "07_k_robustness/k_robustness_profile.csv", robustness)

    best = max(robustness, key=lambda row: row["stability_score"])
    necessity = {component: [float(row[f"{component}_component_drop"]) for row in interactions if row["architecture_variant"] == "R0_FULL_F4" and row["alpha_helpfulness"] == "ALL"] for component in removal}
    mean_necessity = {component: fmean(values) for component, values in necessity.items()}
    strongest = max(mean_necessity, key=mean_necessity.get)
    noisiest = min(mean_necessity, key=mean_necessity.get)
    changing = max(necessity, key=lambda component: float(np.ptp(necessity[component])))
    strongest_alpha = {}
    for alpha in alpha_values:
        scores = {component: fmean(float(row[f"{component}_component_drop"]) for row in interactions if row["architecture_variant"] == "R0_FULL_F4" and row["alpha_helpfulness"] == alpha) for component in removal}
        strongest_alpha[str(alpha)] = max(scores, key=scores.get)
    interaction_range = float(np.ptp(necessity[changing]))
    fold_noise = fmean(float(row["fold_std_mip"]) for row in robustness)
    interaction_supported = interaction_range > max(0.0025, 2 * fold_noise)
    pre_all = [row for row in per_state if row["before_or_after_first_divergence"] == "PRE"]
    post_all = [row for row in per_state if row["before_or_after_first_divergence"] == "POST"]
    post_shift = {}
    for name in ("raw_diff_hidden_norm", "cosine_base_parm", "predicted_q_top1_top2_margin"):
        before = fmean(float(row[name]) for row in pre_all)
        after = fmean(float(row[name]) for row in post_all) if post_all else float("nan")
        pooled_std = float(np.std([float(row[name]) for row in per_state])) + 1e-12
        post_shift[name] = {"pre": before, "post": after, "standardized_shift": (after - before) / pooled_std}
    post_material = any(abs(value["standardized_shift"]) >= 0.25 for value in post_shift.values() if not math.isnan(value["standardized_shift"]))
    k_summary = []
    for profile in robustness:
        k = profile["k"]
        component_scores = {component: next(row for row in interactions if row["architecture_variant"] == "R0_FULL_F4" and row["k"] == k and row["alpha_helpfulness"] == "ALL")[f"{component}_component_drop"] for component in removal}
        pre = next((row for row in prepost if row["k"] == k and row["phase"] == "PRE"), {})
        post = next((row for row in prepost if row["k"] == k and row["phase"] == "POST"), {})
        k_summary.append({"k": k, "actual_changes": profile["actual_token_changes"], "delta_mip": profile["delta_mip"], "delta_hv": profile["delta_hv"], "most_useful_component": max(component_scores, key=component_scores.get), "most_harmful_or_noisy_component": min(component_scores, key=component_scores.get), "pre_div_selected_advantage": pre.get("true_selected_advantage"), "post_div_selected_advantage": post.get("true_selected_advantage"), "worst_alpha_utility": profile["worst_alpha_delta_utility"], "stability": profile["stability_score"]})
    atomic_csv(OUT / "07_k_robustness/k_summary_table.csv", k_summary)
    atomic_csv(OUT / "k_summary_table.csv", k_summary)
    summary = {
        "status": "COMPLETE",
        "mode": mode,
        "strongest_component_overall": strongest,
        "most_harmful_or_noisy_component_overall": noisiest,
        "strongest_component_per_alpha": strongest_alpha,
        "component_usefulness_changes_most_with_k": changing,
        "post_divergence_material_change": post_material,
        "post_divergence_shifts": post_shift,
        "correlations": correlation_rows,
        "best_robustness_k_diagnostic_only": best["k"],
        "interpretation": "PILOT_ONLY_NO_SCIENTIFIC_VERDICT" if mode == "pilot" else ("INTERVENTION_DENSITY_COMPONENT_INTERACTION" if interaction_supported else "NO_STABLE_COMPONENT_K_RELATION"),
        "interaction_effect_range": interaction_range,
        "mean_fold_noise_delta_mip": fold_noise,
        "recommended_next_experiment": "Run the predeclared full component-by-k study." if mode == "pilot" else "Replicate the single strongest observed component-by-k interaction on a newly reserved development confirmation split, with architecture and k fixed before generation.",
        "limitations": ["Post-hoc occlusion is not causal.", "True Q uses one-step counterfactual static continuation, not adaptive-policy return.", "Correlations are diagnostic, not causal."],
        "final_holdout_untouched": True,
    }
    atomic_json(OUT / "summary.json", summary)
    return summary


def report() -> dict[str, Any]:
    summary = json.loads((OUT / "summary.json").read_text())
    k_rows = csv_rows(OUT / "k_summary_table.csv")
    def correlation(diagnostic: str, target: str) -> Any:
        return next((row["spearman"] for row in summary["correlations"] if row["scope"] == "overall" and row["diagnostic"] == diagnostic and row["target"] == target), None)
    lines = [
        "# Component × intervention-density diagnostic",
        "",
        f"Status: **{summary['status']}** ({summary['mode']}).",
        "",
        "This is development-only diagnostic evidence. Post-hoc feature masking is not interpreted causally, and no deployable k is selected.",
        "",
        "## Required final facts",
        "",
        f"1. Strongest component overall: **{summary['strongest_component_overall']}**.",
        f"2. Strongest component per alpha: `{summary['strongest_component_per_alpha']}`.",
        f"3. Component whose usefulness changes most with k: **{summary['component_usefulness_changes_most_with_k']}**.",
        f"4. Material component behavior change after divergence: **{summary['post_divergence_material_change']}**.",
        f"5. Spearman(actual token changes, delta MIP/HV): `{correlation('actual_token_changes','delta_mip')}` / `{correlation('actual_token_changes','delta_hv')}`.",
        f"6. Spearman(diff norm, delta MIP/HV): `{correlation('mean_diff_norm','delta_mip')}` / `{correlation('mean_diff_norm','delta_hv')}`; cosine: `{correlation('mean_cosine','delta_mip')}` / `{correlation('mean_cosine','delta_hv')}`; Q margin: `{correlation('mean_q_margin','delta_mip')}` / `{correlation('mean_q_margin','delta_hv')}`.",
        f"7. Best robustness-profile k: **{summary['best_robustness_k_diagnostic_only']}** (diagnostic only, not final selection).",
        f"8. Component×k conclusion: **{summary['interpretation']}**.",
        f"9. FINAL_HOLDOUT untouched: **{summary['final_holdout_untouched']}**.",
        f"10. Recommended next experiment: {summary['recommended_next_experiment']}",
        "",
        "## Concise k profile",
        "",
        "| k | actual changes | ΔMIP | ΔHV | most useful | harmful/noisy | pre advantage | post advantage | worst-alpha utility | stability |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in k_rows:
        lines.append(f"| {row['k']} | {float(row['actual_changes']):.4f} | {float(row['delta_mip']):+.6f} | {float(row['delta_hv']):+.6f} | {row['most_useful_component']} | {row['most_harmful_or_noisy_component']} | {row['pre_div_selected_advantage']} | {row['post_div_selected_advantage']} | {float(row['worst_alpha_utility']):+.6f} | {float(row['stability']):.6f} |")
    lines.extend(["", "True Q denotes one-step counterfactual return under static continuation. Post-hoc occlusion is explicitly non-causal."])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    return summary
