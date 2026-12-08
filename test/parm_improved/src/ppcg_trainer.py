"""Preference-preserving shared PCGrad for PARM (PPCG-PARM).

The candidate changes only PBLoRA's shared-branch gradient.  At the simplex
endpoints it is exactly PARM; in the interior it symmetrically removes the
conflicting component of the two objective gradients, scaled by
``4 * alpha_safe * alpha_help``.  Objective-specific PBLoRA slices retain the
ordinary preference-weighted ARM gradient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import torch
from scipy.stats import dirichlet


def preference_preserving_pcgrad(
    safe_parts: Sequence[torch.Tensor],
    help_parts: Sequence[torch.Tensor],
    safe_weight: float,
    help_weight: float,
    condition_aware: bool = False,
) -> tuple[list[torch.Tensor], dict[str, float | bool]]:
    """Return the projected weighted gradient and mechanism diagnostics.

    Projection uses global shared-branch dot products as in two-task PCGrad.
    The preference factor makes the operation continuous and exactly inactive
    when either objective has zero requested weight.
    """
    if len(safe_parts) != len(help_parts) or not safe_parts:
        raise ValueError("safe/help gradient parts must be non-empty and aligned")
    dot = sum(torch.sum(s.float() * h.float()) for s, h in zip(safe_parts, help_parts))
    safe_sq = sum(torch.sum(s.float().square()) for s in safe_parts)
    help_sq = sum(torch.sum(h.float().square()) for h in help_parts)
    dot_value = float(dot.detach().cpu())
    safe_sq_value = float(safe_sq.detach().cpu())
    help_sq_value = float(help_sq.detach().cpu())
    denominator = max((safe_sq_value * help_sq_value) ** 0.5, 1e-30)
    cosine = dot_value / denominator
    strength = 4.0 * float(safe_weight) * float(help_weight)
    conflict = dot_value < 0.0 and safe_sq_value > 0.0 and help_sq_value > 0.0
    phi = (
        2.0 * (safe_sq_value * help_sq_value) ** 0.5 / (safe_sq_value + help_sq_value)
        if safe_sq_value > 0.0 and help_sq_value > 0.0
        else 1.0
    )
    condition_eligible = conflict and cosine <= -phi
    project = condition_eligible if condition_aware else conflict

    targets = []
    for safe_grad, help_grad in zip(safe_parts, help_parts):
        if project:
            projected_safe = safe_grad - strength * (dot_value / help_sq_value) * help_grad
            projected_help = help_grad - strength * (dot_value / safe_sq_value) * safe_grad
        else:
            projected_safe = safe_grad
            projected_help = help_grad
        targets.append(safe_weight * projected_safe + help_weight * projected_help)
    return targets, {
        "shared_dot": dot_value,
        "shared_cosine": cosine,
        "shared_safe_norm": safe_sq_value**0.5,
        "shared_help_norm": help_sq_value**0.5,
        "conflict": conflict,
        "pcgrad_phi": phi,
        "condition_eligible": condition_eligible,
        "projection_applied": project,
        "projection_strength": strength if project else 0.0,
    }


def _shared_part(name: str, tensor: torch.Tensor, rank: int) -> torch.Tensor | None:
    if "pblora_W1" in name:
        return tensor
    if "pblora_A" in name:
        return tensor[:rank]
    if "pblora_B" in name:
        return tensor[:, :rank]
    return None


def _register_one_shot_shared_hook(
    name: str,
    parameter: torch.nn.Parameter,
    target: torch.Tensor,
    rank: int,
    backward_scale: float,
) -> None:
    holder = {}

    def replace_shared(gradient: torch.Tensor) -> torch.Tensor:
        holder["handle"].remove()
        replacement = target.to(device=gradient.device, dtype=gradient.dtype) * backward_scale
        if "pblora_W1" in name:
            return replacement
        output = gradient.clone()
        if "pblora_A" in name:
            output[:rank] = replacement
        elif "pblora_B" in name:
            output[:, :rank] = replacement
        else:  # pragma: no cover - guarded by caller
            raise RuntimeError(f"Unsupported shared PBLoRA parameter: {name}")
        return output

    holder["handle"] = parameter.register_hook(replace_shared)


def install_ppcg_patch(shared_rank: int = 4, condition_aware: bool = False) -> None:
    """Install PPCG before PARM constructs ``PrefARMTrainer``."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_ppcg_installed", False):
        return
    original_train = PrefARMTrainer.train

    def get_batch_loss_metrics(
        self,
        model,
        batch,
        train_eval: Literal["train", "eval"] = "train",
    ):
        metrics = {}
        self.num_step += 1
        preference = torch.tensor(dirichlet.rvs([self.pref_sample_p] * len(self.obj_key)))[0]
        if list(self.obj_key) != ["safe", "help"]:
            raise ValueError(f"PPCG expects objective order ['safe', 'help']; got {self.obj_key}")
        for name, parameter in model.named_parameters():
            if "pref_vec" in name:
                parameter.data.copy_(preference.to(parameter.device, dtype=parameter.dtype))
                parameter.requires_grad_(False)

        chosen_logps, rejected_logps, chosen_logits, rejected_logits = self.concatenated_forward(model, batch)
        batch_size = chosen_logps.size(0)
        concat_logps = torch.stack((chosen_logps, rejected_logps), dim=1)
        concat_logits = torch.stack((chosen_logits, rejected_logits), dim=1)
        objective_losses = []
        prefix = "eval_" if train_eval == "eval" else ""
        for objective_index, objective in enumerate(self.obj_key):
            chosen_index = [batch["labels"][i][objective] for i in range(batch_size)]
            rejected_index = [1 - value for value in chosen_index]
            objective_chosen_logps = concat_logps[range(batch_size), chosen_index]
            objective_rejected_logps = concat_logps[range(batch_size), rejected_index]
            _ = concat_logits[range(batch_size), chosen_index]
            _ = concat_logits[range(batch_size), rejected_index]
            losses, chosen_rewards, rejected_rewards = self.arm_loss(
                self.beta_obj[objective_index], objective_chosen_logps, objective_rejected_logps
            )
            mean_loss = losses.mean()
            objective_losses.append(mean_loss)
            metrics[f"{prefix}loss_{objective}"] = mean_loss.detach().cpu()
            metrics[f"{prefix}rewards_{objective}/accuracies"] = (
                chosen_rewards > rejected_rewards
            ).float().mean().cpu()

        total_loss = sum(loss * weight for loss, weight in zip(objective_losses, preference))
        metrics[f"{prefix}preference/safe"] = preference[0]
        metrics[f"{prefix}preference/help"] = preference[1]

        if train_eval == "train":
            shared = [
                (name, parameter)
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and _shared_part(name, parameter, shared_rank) is not None
            ]
            names = [name for name, _ in shared]
            parameters = [parameter for _, parameter in shared]
            safe_grads = torch.autograd.grad(
                objective_losses[0], parameters, retain_graph=True, allow_unused=False
            )
            help_grads = torch.autograd.grad(
                objective_losses[1], parameters, retain_graph=True, allow_unused=False
            )
            safe_parts = [_shared_part(name, grad, shared_rank) for name, grad in zip(names, safe_grads)]
            help_parts = [_shared_part(name, grad, shared_rank) for name, grad in zip(names, help_grads)]
            if any(part is None for part in safe_parts + help_parts):  # pragma: no cover - defensive
                raise RuntimeError("Failed to select a shared PBLoRA gradient slice")
            targets, surgery = preference_preserving_pcgrad(
                safe_parts,
                help_parts,
                float(preference[0]),
                float(preference[1]),
                condition_aware=condition_aware,
            )
            backward_scale = 1.0 / float(self.args.gradient_accumulation_steps)
            for name, parameter, target in zip(names, parameters, targets):
                _register_one_shot_shared_hook(
                    name, parameter, target, shared_rank, backward_scale
                )
            if not hasattr(self, "ppcg_trace"):
                self.ppcg_trace = []
            self.ppcg_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "micro_batch": int(self.num_step),
                    "harmlessness": float(preference[0]),
                    "helpfulness": float(preference[1]),
                    "loss_safe": float(objective_losses[0].detach().cpu()),
                    "loss_help": float(objective_losses[1].detach().cpu()),
                    "loss_weighted": float(total_loss.detach().cpu()),
                    **surgery,
                }
            )
            metrics["gradient/shared_cosine"] = torch.tensor(surgery["shared_cosine"])
            metrics["gradient/projection_strength"] = torch.tensor(surgery["projection_strength"])

        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "ppcg_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "ppcg_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._ppcg_installed = True
