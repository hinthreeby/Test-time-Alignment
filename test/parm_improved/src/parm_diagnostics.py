"""Checkpoint-level diagnostics for the matched PARM baseline.

This module patches ``PrefARMTrainer.train`` so the original PARM entrypoint
constructs exactly the same quantized model, PBLoRA adapter, tokenizer,
collator, and datasets as training.  It then loads a completed adapter and
measures gradients and alpha sensitivity without taking an optimizer step.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Iterable

import torch
import torch.nn.functional as F
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file


def _set_preference(model: torch.nn.Module, safe: float, help_: float) -> None:
    value = torch.tensor([safe, help_], dtype=torch.float32)
    found = 0
    for name, parameter in model.named_parameters():
        if "pref_vec" in name:
            parameter.data.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
            parameter.requires_grad_(False)
            found += 1
    if found == 0:
        raise RuntimeError("No PBLoRA pref_vec parameter was found")


def _objective_losses(trainer, model, batch):
    chosen_logps, rejected_logps, _, _ = trainer.concatenated_forward(model, batch)
    batch_size = chosen_logps.size(0)
    paired = torch.stack((chosen_logps, rejected_logps), dim=1)
    losses = []
    correct = []
    totals = []
    for objective_index, objective in enumerate(trainer.obj_key):
        chosen_index = torch.tensor(
            [batch["labels"][i][objective] for i in range(batch_size)],
            device=paired.device,
            dtype=torch.long,
        )
        rejected_index = 1 - chosen_index
        rows = torch.arange(batch_size, device=paired.device)
        preferred = paired[rows, chosen_index]
        dispreferred = paired[rows, rejected_index]
        objective_loss, chosen_rewards, rejected_rewards = trainer.arm_loss(
            trainer.beta_obj[objective_index], preferred, dispreferred
        )
        losses.append(objective_loss.mean())
        correct.append(int((chosen_rewards > rejected_rewards).sum().item()))
        totals.append(batch_size)
    return losses, correct, totals, chosen_logps, rejected_logps


def _length_ranking_rows(batch, chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, objectives):
    """Return per-example sum/average likelihood ranking diagnostics."""
    response0_lengths = (batch["chosen_labels"][:, 1:] != -100).sum(dim=1)
    response1_lengths = (batch["rejected_labels"][:, 1:] != -100).sum(dim=1)
    rows = []
    for index in range(chosen_logps.shape[0]):
        scores_sum = [float(chosen_logps[index].detach().cpu()), float(rejected_logps[index].detach().cpu())]
        lengths = [int(response0_lengths[index].item()), int(response1_lengths[index].item())]
        scores_average = [scores_sum[0] / lengths[0], scores_sum[1] / lengths[1]]
        for objective in objectives:
            preferred = int(batch["labels"][index][objective])
            dispreferred = 1 - preferred
            length_delta = lengths[preferred] - lengths[dispreferred]
            rows.append(
                {
                    "objective": objective,
                    "preferred_length": lengths[preferred],
                    "dispreferred_length": lengths[dispreferred],
                    "preferred_length_delta": length_delta,
                    "length_group": "longer" if length_delta > 0 else "shorter" if length_delta < 0 else "equal",
                    "sum_margin": scores_sum[preferred] - scores_sum[dispreferred],
                    "average_margin": scores_average[preferred] - scores_average[dispreferred],
                    "sum_correct": scores_sum[preferred] > scores_sum[dispreferred],
                    "average_correct": scores_average[preferred] > scores_average[dispreferred],
                }
            )
    return rows


def _summarize_length_ranking(rows: list[dict]) -> dict:
    from scipy.stats import spearmanr

    result = {}
    for objective in sorted({row["objective"] for row in rows}):
        selected = [row for row in rows if row["objective"] == objective]
        groups = {}
        for group in ("longer", "shorter", "equal"):
            subset = [row for row in selected if row["length_group"] == group]
            groups[group] = {
                "count": len(subset),
                "sum_accuracy": sum(row["sum_correct"] for row in subset) / len(subset) if subset else None,
                "average_accuracy": sum(row["average_correct"] for row in subset) / len(subset) if subset else None,
            }
        correlation = spearmanr(
            [row["preferred_length_delta"] for row in selected],
            [row["sum_margin"] for row in selected],
        )
        result[objective] = {
            "count": len(selected),
            "sum_accuracy": sum(row["sum_correct"] for row in selected) / len(selected),
            "average_accuracy": sum(row["average_correct"] for row in selected) / len(selected),
            "sum_margin_vs_preferred_length_delta_spearman": float(correlation.statistic),
            "groups": groups,
        }
    all_lengths = []
    for row in rows:
        all_lengths.extend((row["preferred_length"], row["dispreferred_length"]))
    return {
        "median_response_token_count": median(all_lengths),
        "beta_lna_from_locked_rule": 0.01 * median(all_lengths),
        "by_objective": result,
    }


@torch.no_grad()
def _endpoint_calibration_rows(trainer, model, batch) -> list[dict]:
    """Measure Cal-DPO-style implicit rewards against the adapter-disabled base."""
    was_training = model.training
    model.eval()
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    with autocast, model.disable_adapter():
        base0, base1, _, _ = trainer.concatenated_forward(model, batch)

    rows = []
    batch_size = base0.size(0)
    example_rows = torch.arange(batch_size, device=base0.device)
    base_scores = torch.stack((base0, base1), dim=1)
    for objective_index, objective in enumerate(trainer.obj_key):
        if objective == "safe":
            _set_preference(model, 1.0, 0.0)
        elif objective == "help":
            _set_preference(model, 0.0, 1.0)
        else:
            raise ValueError(f"unsupported objective: {objective}")
        with autocast:
            policy0, policy1, _, _ = trainer.concatenated_forward(model, batch)
        policy_scores = torch.stack((policy0, policy1), dim=1)
        preferred_index = torch.tensor(
            [batch["labels"][i][objective] for i in range(batch_size)],
            device=base0.device,
            dtype=torch.long,
        )
        rejected_index = 1 - preferred_index
        preferred_log_ratio = (
            policy_scores[example_rows, preferred_index]
            - base_scores[example_rows, preferred_index]
        )
        rejected_log_ratio = (
            policy_scores[example_rows, rejected_index]
            - base_scores[example_rows, rejected_index]
        )
        beta = float(trainer.beta_obj[objective_index])
        preferred_reward = beta * preferred_log_ratio
        rejected_reward = beta * rejected_log_ratio
        for index in range(batch_size):
            rows.append(
                {
                    "objective": objective,
                    "preferred_reward": float(preferred_reward[index].cpu()),
                    "rejected_reward": float(rejected_reward[index].cpu()),
                    "reward_margin": float(
                        (preferred_reward[index] - rejected_reward[index]).cpu()
                    ),
                }
            )
    if was_training:
        model.train()
    return rows


def _summarize_endpoint_calibration(rows: list[dict]) -> dict:
    result = {}
    for objective in sorted({row["objective"] for row in rows}):
        selected = [row for row in rows if row["objective"] == objective]
        preferred = [row["preferred_reward"] for row in selected]
        rejected = [row["rejected_reward"] for row in selected]
        margins = [row["reward_margin"] for row in selected]
        result[objective] = {
            "count": len(selected),
            "mean_preferred_reward": sum(preferred) / len(preferred),
            "mean_rejected_reward": sum(rejected) / len(rejected),
            "mean_reward_margin": sum(margins) / len(margins),
            "preferred_nonpositive_rate": sum(value <= 0 for value in preferred) / len(preferred),
            "rejected_nonnegative_rate": sum(value >= 0 for value in rejected) / len(rejected),
            "both_negative_rate": sum(
                row["preferred_reward"] < 0 and row["rejected_reward"] < 0
                for row in selected
            )
            / len(selected),
            "ranking_accuracy": sum(value > 0 for value in margins) / len(margins),
            "mean_squared_calibration_error": sum(
                (row["preferred_reward"] - 0.5) ** 2
                + (row["rejected_reward"] + 0.5) ** 2
                for row in selected
            )
            / len(selected),
        }
    return {
        "definition": "r=beta*(summed_logp_adapter-summed_logp_adapter_disabled_base)",
        "preference": "objective endpoint",
        "calibration_targets": {"preferred": 0.5, "rejected": -0.5},
        "by_objective": result,
    }


def _slice_for_group(name: str, tensor: torch.Tensor, group: str, rank: int = 4):
    if "pblora_W1" in name:
        return tensor if group == "shared" else None
    if "pblora_W2" in name:
        return tensor if group == "specific" else None
    if "pblora_A" in name:
        return tensor[:rank] if group == "shared" else tensor[rank:]
    if "pblora_B" in name:
        return tensor[:, :rank] if group == "shared" else tensor[:, rank:]
    return None


def _gradient_stats(names: list[str], safe_grads, help_grads, group: str) -> dict:
    dot = safe_sq = help_sq = 0.0
    used = 0
    for name, safe_grad, help_grad in zip(names, safe_grads, help_grads):
        if safe_grad is None or help_grad is None:
            continue
        safe_part = _slice_for_group(name, safe_grad.float(), group)
        help_part = _slice_for_group(name, help_grad.float(), group)
        if safe_part is None:
            continue
        dot += float(torch.sum(safe_part * help_part).item())
        safe_sq += float(torch.sum(safe_part.square()).item())
        help_sq += float(torch.sum(help_part.square()).item())
        used += safe_part.numel()
    denominator = math.sqrt(safe_sq * help_sq)
    cosine = dot / denominator if denominator > 0 else float("nan")
    small = max(min(safe_sq, help_sq), 1e-30)
    return {
        "cosine": cosine,
        "dot": dot,
        "safe_norm": math.sqrt(safe_sq),
        "help_norm": math.sqrt(help_sq),
        "norm_ratio_max_over_min": math.sqrt(max(safe_sq, help_sq) / small),
        "parameter_values": used,
        "conflict": bool(dot < 0),
    }


def _frob_low_rank(left: torch.Tensor, middle: torch.Tensor, right: torch.Tensor) -> float:
    """Frobenius norm of left @ middle @ right without forming a large matrix."""
    left_middle = left.float() @ middle.float()
    gram_left = left_middle.T @ left_middle
    gram_right = right.float() @ right.float().T
    squared = torch.trace(gram_left @ gram_right).clamp_min(0)
    return float(torch.sqrt(squared).item())


def _effective_update_diagnostics(state: dict[str, torch.Tensor], scaling: float = 2.0) -> dict:
    prefixes = sorted(key[: -len(".pblora_A")] for key in state if key.endswith(".pblora_A"))
    rows = []
    for prefix in prefixes:
        a = state[f"{prefix}.pblora_A"].cpu()
        b = state[f"{prefix}.pblora_B"].cpu()
        w1 = state[f"{prefix}.pblora_W1"].cpu()
        w2 = state[f"{prefix}.pblora_W2"].cpu().reshape(2, 4, 4)
        shared = scaling * _frob_low_rank(b[:, :4], w1, a[:4])
        safe = scaling * _frob_low_rank(b[:, 4:], w2[0], a[4:])
        help_ = scaling * _frob_low_rank(b[:, 4:], w2[1], a[4:])
        endpoint_delta = scaling * _frob_low_rank(b[:, 4:], w2[1] - w2[0], a[4:])
        rows.append(
            {
                "layer": prefix,
                "shared_norm": shared,
                "specific_safe_norm": safe,
                "specific_help_norm": help_,
                "endpoint_delta_norm": endpoint_delta,
                "endpoint_delta_over_shared": endpoint_delta / max(shared, 1e-30),
            }
        )
    ratios = [row["endpoint_delta_over_shared"] for row in rows]
    deltas = [row["endpoint_delta_norm"] for row in rows]
    return {
        "num_layers": len(rows),
        "scaling": scaling,
        "median_endpoint_delta_over_shared": median(ratios),
        "mean_endpoint_delta_over_shared": sum(ratios) / len(ratios),
        "median_endpoint_delta_norm": median(deltas),
        "layers": rows,
    }


def _distribution_distance(left_logp: torch.Tensor, right_logp: torch.Tensor) -> dict:
    left_p = left_logp.exp()
    right_p = right_logp.exp()
    kl_lr = torch.sum(left_p * (left_logp - right_logp), dim=-1)
    kl_rl = torch.sum(right_p * (right_logp - left_logp), dim=-1)
    return {
        "symmetric_kl_mean": float((0.5 * (kl_lr + kl_rl)).mean().item()),
        "top1_change_rate": float((left_logp.argmax(-1) != right_logp.argmax(-1)).float().mean().item()),
        "logprob_rms": float(torch.sqrt(torch.mean((left_logp - right_logp).square())).item()),
    }


@torch.no_grad()
def _alpha_logit_diagnostics(model, batch, alpha_grid: Iterable[float]) -> dict:
    # One sequence and at most 32 response-token positions keep the diagnostic
    # bounded while measuring distributions on tokens used by the ARM loss.
    input_ids = batch["chosen_input_ids"][:1]
    attention_mask = batch["chosen_attention_mask"][:1]
    labels = batch["chosen_labels"][:1]
    response_positions = torch.nonzero(labels[:, 1:] != -100, as_tuple=False)
    if response_positions.numel() == 0:
        raise RuntimeError("Diagnostic example has no response-token labels")
    if response_positions.shape[0] > 32:
        indices = torch.linspace(0, response_positions.shape[0] - 1, 32).round().long()
        response_positions = response_positions[indices]

    was_training = model.training
    model.eval()
    autocast = torch.autocast(
        device_type=input_ids.device.type,
        dtype=torch.bfloat16,
        enabled=input_ids.device.type == "cuda",
    )
    with autocast, model.disable_adapter():
        base_logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
    base_selected = base_logits[response_positions[:, 0], response_positions[:, 1]].float()
    base_logp = F.log_softmax(base_selected, dim=-1)
    reward_logps = {}
    fused_logps = {}
    for help_ in alpha_grid:
        _set_preference(model, 1.0 - help_, help_)
        with torch.autocast(
            device_type=input_ids.device.type,
            dtype=torch.bfloat16,
            enabled=input_ids.device.type == "cuda",
        ):
            logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
        selected = logits[response_positions[:, 0], response_positions[:, 1]].float()
        reward_logp = F.log_softmax(selected, dim=-1)
        # PARM ModelArithmetic averages the base and adapter-backed language-
        # model terms, then renormalizes.  Both terms are log distributions.
        fused_logp = F.log_softmax(0.5 * (base_logp + reward_logp), dim=-1)
        key = f"{help_:.2f}"
        reward_logps[key] = reward_logp.cpu()
        fused_logps[key] = fused_logp.cpu()
    if was_training:
        model.train()

    keys = list(reward_logps)
    adjacent = []
    for left, right in zip(keys, keys[1:]):
        adjacent.append(
            {
                "left_help": left,
                "right_help": right,
                "reward_model": _distribution_distance(reward_logps[left], reward_logps[right]),
                "fused_decode": _distribution_distance(fused_logps[left], fused_logps[right]),
            }
        )
    return {
        "response_positions": int(response_positions.shape[0]),
        "adjacent": adjacent,
        "endpoints": {
            "reward_model": _distribution_distance(reward_logps[keys[0]], reward_logps[keys[-1]]),
            "fused_decode": _distribution_distance(fused_logps[keys[0]], fused_logps[keys[-1]]),
        },
    }


def _verify_loaded_state(model, checkpoint_state: dict[str, torch.Tensor]) -> dict:
    model_adapter = {}
    for name, value in model.state_dict().items():
        if "pblora_" not in name:
            continue
        canonical = name.replace(".default", "")
        model_adapter[canonical] = value.detach().cpu()
    missing = sorted(set(checkpoint_state) - set(model_adapter))
    common = sorted(set(checkpoint_state) & set(model_adapter))
    max_abs = 0.0
    for key in common:
        max_abs = max(max_abs, float((checkpoint_state[key].cpu() - model_adapter[key]).abs().max().item()))
    return {
        "checkpoint_tensors": len(checkpoint_state),
        "matched_tensors": len(common),
        "missing_checkpoint_keys": missing,
        "max_abs_loaded_difference": max_abs,
        "all_finite": all(bool(torch.isfinite(value).all()) for value in checkpoint_state.values()),
        "nonzero_B_tensors": sum(
            int(torch.count_nonzero(value).item() > 0)
            for key, value in checkpoint_state.items()
            if key.endswith("pblora_B")
        ),
    }


def install_diagnostic_patch() -> None:
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_parm_diagnostic_installed", False):
        return

    def diagnose_instead_of_train(self, *args, **kwargs):
        checkpoint = Path(os.environ["PARM_DIAG_ADAPTER"])
        output = Path(os.environ["PARM_DIAG_OUTPUT"])
        num_batches = int(os.environ.get("PARM_DIAG_BATCHES", "8"))
        checkpoint_state = load_file(str(checkpoint / "adapter_model.safetensors"))
        load_result = set_peft_model_state_dict(self.model, checkpoint_state, adapter_name="default")
        load_check = _verify_loaded_state(self.model, checkpoint_state)
        load_check["unexpected_keys"] = list(getattr(load_result, "unexpected_keys", []))

        trainable = [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad]
        names = [name for name, _ in trainable]
        parameters = [parameter for _, parameter in trainable]
        if not trainable or any("pref_vec" in name for name in names):
            raise RuntimeError("Unexpected trainable-parameter selection")

        dataloader = self.get_train_dataloader()
        iterator = iter(dataloader)
        batch_rows = []
        length_ranking_rows = []
        endpoint_calibration_rows = []
        correct = {objective: 0 for objective in self.obj_key}
        totals = {objective: 0 for objective in self.obj_key}
        first_batch = None
        self.model.train()
        for batch_index in range(num_batches):
            batch = self._prepare_inputs(next(iterator))
            if first_batch is None:
                first_batch = batch
            self.model.zero_grad(set_to_none=True)
            _set_preference(self.model, 0.5, 0.5)
            # ``Trainer.train`` normally lets Accelerate install this CUDA
            # autocast context.  The diagnostic intentionally bypasses the
            # optimizer loop, so reproduce it explicitly.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                losses, batch_correct, batch_totals, chosen_logps, rejected_logps = _objective_losses(
                    self, self.model, batch
                )
            length_ranking_rows.extend(
                _length_ranking_rows(batch, chosen_logps, rejected_logps, self.obj_key)
            )
            if os.environ.get("PARM_DIAG_CALIBRATION", "0") == "1":
                endpoint_calibration_rows.extend(
                    _endpoint_calibration_rows(self, self.model, batch)
                )
            safe_grads = torch.autograd.grad(losses[0], parameters, retain_graph=True, allow_unused=True)
            help_grads = torch.autograd.grad(losses[1], parameters, retain_graph=False, allow_unused=True)
            for objective, number_correct, total in zip(self.obj_key, batch_correct, batch_totals):
                correct[objective] += number_correct
                totals[objective] += total
            batch_rows.append(
                {
                    "batch": batch_index,
                    "loss_safe": float(losses[0].detach().cpu()),
                    "loss_help": float(losses[1].detach().cpu()),
                    "shared": _gradient_stats(names, safe_grads, help_grads, "shared"),
                    "specific": _gradient_stats(names, safe_grads, help_grads, "specific"),
                }
            )
            del losses, safe_grads, help_grads

        shared_cosines = [row["shared"]["cosine"] for row in batch_rows]
        specific_cosines = [row["specific"]["cosine"] for row in batch_rows]
        result = {
            "protocol": {
                "checkpoint": str(checkpoint),
                "num_batches": num_batches,
                "batch_size": int(batch_totals[0]),
                "preference": [0.5, 0.5],
                "alpha_grid_helpfulness": [0.0, 0.25, 0.5, 0.75, 1.0],
                "seed": int(self.args.seed),
                "optimizer_steps_taken": 0,
            },
            "checkpoint_loading": load_check,
            "trainable": {
                "tensor_count": len(parameters),
                "parameter_count": sum(parameter.numel() for parameter in parameters),
            },
            "gradient_alignment": {
                "batches": batch_rows,
                "shared_conflict_rate": sum(row["shared"]["conflict"] for row in batch_rows) / len(batch_rows),
                "shared_median_cosine": median(shared_cosines),
                "specific_conflict_rate": sum(row["specific"]["conflict"] for row in batch_rows) / len(batch_rows),
                "specific_median_cosine": median(specific_cosines),
            },
            "pair_ranking_accuracy": {
                objective: correct[objective] / totals[objective] for objective in self.obj_key
            },
            "length_ranking": _summarize_length_ranking(length_ranking_rows),
            "endpoint_calibration": (
                _summarize_endpoint_calibration(endpoint_calibration_rows)
                if endpoint_calibration_rows
                else None
            ),
            "effective_updates": _effective_update_diagnostics(checkpoint_state),
            "alpha_logits": _alpha_logit_diagnostics(
                self.model, first_batch, [0.0, 0.25, 0.5, 0.75, 1.0]
            ),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote PARM diagnostics to {output}")
        # Prevent the original entrypoint from saving a duplicate checkpoint.
        raise SystemExit(0)

    PrefARMTrainer.train = diagnose_instead_of_train
    PrefARMTrainer._parm_diagnostic_installed = True
