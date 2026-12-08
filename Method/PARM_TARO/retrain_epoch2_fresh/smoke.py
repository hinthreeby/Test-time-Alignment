"""One-batch PBLoRA preflight; never creates or steps an optimizer."""
from __future__ import annotations

import gc
import hashlib
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import torch

from .config import OUT, PARM_PEFT, PARM_TRAINING, ROOT


class SmokeComplete(RuntimeError):
    pass


def is_adapter_owned_parameter(name: str) -> bool:
    # pref_vec is mutable PBLoRA conditioning state, not a base-model weight.
    return "pblora_" in name or "pref_vec" in name


def _raw_bytes(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _type_name(value: torch.Tensor) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _samples(value: torch.Tensor) -> list[float | int | bool]:
    flat = value.detach().reshape(-1)
    if not flat.numel():
        return []
    idx = sorted({0, flat.numel() // 2, flat.numel() - 1})
    selected = flat[idx].cpu()
    if selected.dtype == torch.bool:
        return [bool(x) for x in selected.tolist()]
    if selected.is_floating_point():
        return [float(x) for x in selected.float().tolist()]
    return [int(x) for x in selected.tolist()]


def frozen_base_snapshot(model: Any) -> dict[str, dict[str, Any]]:
    """Exact logical bytes of named frozen base parameters only."""
    result: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        if is_adapter_owned_parameter(name):
            continue
        raw = _raw_bytes(parameter)
        result[name] = {
            "type": _type_name(parameter),
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "device": str(parameter.device),
            "requires_grad": bool(parameter.requires_grad),
            "numel": parameter.numel(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sample_values": _samples(parameter),
        }
    return result


def aggregate_snapshot_sha256(snapshot: dict[str, dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for name in sorted(snapshot):
        item = snapshot[name]
        digest.update(name.encode())
        for key in ("type", "shape", "dtype", "requires_grad", "numel", "sha256"):
            digest.update(repr(item[key]).encode())
    return digest.hexdigest()


def changed_snapshot_objects(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name in sorted(set(before) | set(after)):
        left, right = before.get(name), after.get(name)
        if left == right:
            continue
        max_diff: float | None = None
        if left is not None and right is not None and len(left["sample_values"]) == len(right["sample_values"]):
            max_diff = max((abs(float(a) - float(b)) for a, b in zip(left["sample_values"], right["sample_values"])), default=0.0)
        result.append({
            "name": name,
            "before_sha256": left and left["sha256"],
            "after_sha256": right and right["sha256"],
            "max_abs_difference_in_three_sampled_values": max_diff,
        })
    return result


def legacy_sampled_snapshot(model: Any) -> dict[str, dict[str, Any]]:
    """Objects selected by the old checker, retained to diagnose its failure."""
    result: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        if "pblora_" in name:
            continue
        values = _samples(parameter)
        result[name] = {
            "type": _type_name(parameter),
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "device": str(parameter.device),
            "requires_grad": bool(parameter.requires_grad),
            "classification": "adapter_runtime_conditioning" if "pref_vec" in name else "frozen_base_parameter",
            "sha256": hashlib.sha256(torch.tensor(values, dtype=torch.float32).numpy().tobytes()).hexdigest(),
            "sample_values": values,
        }
    return result


def exact_adapter_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if "pblora_" not in name:
            continue
        digest.update(name.encode())
        digest.update(str(tuple(parameter.shape)).encode())
        digest.update(str(parameter.dtype).encode())
        digest.update(_raw_bytes(parameter))
    return digest.hexdigest()


def _transition(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]) -> dict[str, Any]:
    changed = changed_snapshot_objects(left, right)
    return {"changed_count": len(changed), "changed_objects": changed}


def run_smoke(trainer_args: list[str]) -> dict[str, Any]:
    training_work = OUT / "preflight_work/training"
    data_work = OUT / "preflight_work/data"
    training_work.mkdir(parents=True, exist_ok=True)
    data_work.mkdir(parents=True, exist_ok=True)
    for name, target in (("train.json", ROOT / "dataset/parm_taro/train.json"), ("dev.json", ROOT / "dataset/parm_taro/validation.json")):
        link = data_work / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)

    for entry in (str(PARM_PEFT), str(PARM_TRAINING)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from transformers import Trainer

    original_train = Trainer.train
    result: dict[str, Any] = {}

    def smoke_train(self: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        model = self.model
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        unexpected = [n for n, _ in trainable if "pblora_" not in n]
        base_parameters = [(n, p) for n, p in model.named_parameters() if not is_adapter_owned_parameter(n)]
        base_trainable = [n for n, p in base_parameters if p.requires_grad]
        batch = self._prepare_inputs(next(iter(self.get_train_dataloader())))
        model.train()

        # A: constructed/prepared. B/C: first and second no-grad forwards.
        legacy_a, base_a = legacy_sampled_snapshot(model), frozen_base_snapshot(model)
        with torch.no_grad():
            warmup_1 = self.compute_loss(model, batch)
        legacy_b, base_b = legacy_sampled_snapshot(model), frozen_base_snapshot(model)
        with torch.no_grad():
            warmup_2 = self.compute_loss(model, batch)
        legacy_c, base_c = legacy_sampled_snapshot(model), frozen_base_snapshot(model)

        adapter_before = exact_adapter_digest(model)
        model.zero_grad(set_to_none=True)
        loss = self.compute_loss(model, batch)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Smoke loss is non-finite")
        loss.backward()
        legacy_d, base_d = legacy_sampled_snapshot(model), frozen_base_snapshot(model)
        adapter_after = exact_adapter_digest(model)

        gradient_norms = [float(torch.linalg.vector_norm(p.grad.detach().float()).cpu()) for _, p in trainable if p.grad is not None]
        base_with_grad = [n for n, p in base_parameters if p.grad is not None]
        base_transitions = {"A_to_B": _transition(base_a, base_b), "B_to_C": _transition(base_b, base_c), "C_to_D": _transition(base_c, base_d)}
        legacy_transitions = {"A_to_B": _transition(legacy_a, legacy_b), "B_to_C": _transition(legacy_b, legacy_c), "C_to_D": _transition(legacy_c, legacy_d)}
        base_stable = base_transitions["B_to_C"]["changed_count"] == 0 and base_transitions["C_to_D"]["changed_count"] == 0
        adapter_stable = adapter_before == adapter_after
        adapter_nonzero = sum(value > 0 for value in gradient_norms)
        status = base_stable and adapter_stable and not base_trainable and not base_with_grad and adapter_nonzero > 0 and not unexpected
        result.update({
            "status": "PASS" if status else "FAIL",
            "loss": float(loss.detach().cpu()),
            "warmup_losses": [float(warmup_1.cpu()), float(warmup_2.cpu())],
            "fingerprint_scope": {
                "old_checker": "named_parameters; three sampled values; excluded pblora_ names only",
                "old_included_buffers": False,
                "old_included_state_dict": False,
                "old_included_quantization_metadata": False,
                "old_included_gradients": False,
                "old_misclassified_pref_vec_as_base": True,
                "fixed_checker": "exact logical bytes of named frozen base parameters after warm-up; excludes PBLoRA weights and pref_vec",
            },
            "lazy_runtime_state_changed_during_first_forward": base_transitions["A_to_B"]["changed_count"] > 0,
            "base_weights_unchanged_after_warmup": base_stable,
            "adapter_weights_unchanged": adapter_stable,
            "base_trainable_parameter_count": sum(p.numel() for _, p in base_parameters if p.requires_grad),
            "base_trainable_tensor_count": len(base_trainable),
            "base_trainable_parameter_names": base_trainable,
            "base_parameters_with_grad": len(base_with_grad),
            "base_parameter_names_with_grad": base_with_grad,
            "adapter_nonzero_gradient_tensors": adapter_nonzero,
            "optimizer_created": False,
            "optimizer_step_performed": False,
            "adapter_sha256_before": adapter_before,
            "adapter_sha256_after": adapter_after,
            "base_sha256_A_constructed": aggregate_snapshot_sha256(base_a),
            "base_sha256_B_after_first_no_grad": aggregate_snapshot_sha256(base_b),
            "base_sha256_C_after_second_no_grad": aggregate_snapshot_sha256(base_c),
            "base_sha256_D_after_backward": aggregate_snapshot_sha256(base_d),
            "base_parameter_transitions": base_transitions,
            "legacy_sampled_transitions": legacy_transitions,
            "old_fingerprint_change_explained_only_by_adapter_conditioning": all(
                legacy_a[item["name"]]["classification"] == "adapter_runtime_conditioning"
                for transition in legacy_transitions.values() for item in transition["changed_objects"]
            ),
            "sampled_object_snapshots": {"A": legacy_a, "B": legacy_b, "C": legacy_c, "D": legacy_d},
            "trainable_parameter_count": sum(p.numel() for _, p in trainable),
            "trainable_tensor_count": len(trainable),
            "unexpected_trainable_parameters": unexpected,
            "nonzero_gradient_tensors": adapter_nonzero,
            "max_gradient_norm": max(gradient_norms, default=0.0),
        })
        model.zero_grad(set_to_none=True)
        raise SmokeComplete

    Trainer.train = smoke_train
    old_argv, old_cwd = sys.argv, Path.cwd()
    try:
        os.chdir(training_work)
        sys.argv = [str(PARM_TRAINING / "train_pref_arm.py"), *trainer_args]
        try:
            runpy.run_path(str(PARM_TRAINING / "train_pref_arm.py"), run_name="__main__")
        except SmokeComplete:
            pass
    finally:
        Trainer.train = original_train
        sys.argv = old_argv
        os.chdir(old_cwd)
        gc.collect()
        torch.cuda.empty_cache()
    if not result:
        raise RuntimeError("Smoke did not reach intercepted Trainer.train")
    return result
