"""PARM-anchored projected-gradient correction using STCH as an auxiliary direction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, Sequence

import torch
from scipy.stats import dirichlet



def smooth_tchebycheff(
    losses: Sequence[torch.Tensor],
    preference: torch.Tensor,
    mu: float = 0.1,
) -> torch.Tensor:
    """Stable STCH auxiliary objective with a zero ideal point."""
    if not losses:
        raise ValueError("losses must be non-empty")
    if len(losses) != int(preference.numel()):
        raise ValueError("losses and preference must have the same length")
    if mu <= 0:
        raise ValueError("mu must be positive")
    stacked = torch.stack(list(losses))
    weights = preference.to(device=stacked.device, dtype=stacked.dtype)
    return float(mu) * torch.logsumexp(weights * stacked / float(mu), dim=0)


def projected_correction(
    base_grads: Sequence[torch.Tensor | None],
    auxiliary_grads: Sequence[torch.Tensor | None],
    strength: float = 0.25,
    eps: float = 1e-12,
) -> tuple[list[torch.Tensor | None], dict[str, float]]:
    """Add an auxiliary-minus-base correction without opposing the base gradient."""
    if len(base_grads) != len(auxiliary_grads):
        raise ValueError("gradient lists must have equal length")
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError("strength must be finite and non-negative")
    pairs = [(g0, ga) for g0, ga in zip(base_grads, auxiliary_grads) if g0 is not None]
    if not pairs:
        raise ValueError("base gradient is empty")
    base_sq = sum(float(torch.sum(g0.detach().float() ** 2)) for g0, _ in pairs)
    correction_dot = 0.0
    correction_sq = 0.0
    for g0, ga in pairs:
        correction = (ga if ga is not None else torch.zeros_like(g0)) - g0
        correction_dot += float(torch.sum(g0.detach().float() * correction.detach().float()))
        correction_sq += float(torch.sum(correction.detach().float() ** 2))
    coefficient = min(correction_dot / max(base_sq, eps), 0.0)
    output: list[torch.Tensor | None] = []
    final_dot = 0.0
    for g0, ga in zip(base_grads, auxiliary_grads):
        if g0 is None:
            output.append(None)
            continue
        correction = (ga if ga is not None else torch.zeros_like(g0)) - g0
        projected = correction - coefficient * g0
        final = g0 + float(strength) * projected
        output.append(final)
        final_dot += float(torch.sum(g0.detach().float() * final.detach().float()))
    cosine = correction_dot / max((base_sq * correction_sq) ** 0.5, eps)
    return output, {
        "base_norm": base_sq**0.5,
        "correction_norm": correction_sq**0.5,
        "correction_dot_base": correction_dot,
        "correction_cosine_base": cosine,
        "projection_coefficient": coefficient,
        "conflict": float(correction_dot < 0.0),
        "final_dot_base": final_dot,
        "strength": float(strength),
    }


def install_pgc_patch(mu: float = 0.1, strength: float = 0.25) -> None:
    """Install the projected correction while retaining linear PARM as anchor."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_pgc_installed", False):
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
        preference = torch.tensor(
            dirichlet.rvs([self.pref_sample_p] * len(self.obj_key))[0],
            dtype=torch.float32,
        )
        for name, parameter in model.named_parameters():
            if "pref_vec" in name:
                parameter.data.copy_(preference.to(parameter.device, dtype=parameter.dtype))
                parameter.requires_grad_(False)

        chosen_logps, rejected_logps, chosen_logits, rejected_logits = self.concatenated_forward(model, batch)
        batch_size = chosen_logps.size(0)
        paired_logps = torch.stack((chosen_logps, rejected_logps), dim=1)
        paired_logits = torch.stack((chosen_logits, rejected_logits), dim=1)
        objective_losses = []
        prefix = "eval_" if train_eval == "eval" else ""
        for objective_index, objective in enumerate(self.obj_key):
            chosen_index = [batch["labels"][i][objective] for i in range(batch_size)]
            rejected_index = [1 - value for value in chosen_index]
            objective_chosen_logps = paired_logps[range(batch_size), chosen_index]
            objective_rejected_logps = paired_logps[range(batch_size), rejected_index]
            _ = paired_logits[range(batch_size), chosen_index]
            _ = paired_logits[range(batch_size), rejected_index]
            losses, chosen_rewards, rejected_rewards = self.arm_loss(
                self.beta_obj[objective_index], objective_chosen_logps, objective_rejected_logps
            )
            mean_loss = losses.mean()
            objective_losses.append(mean_loss)
            metrics[f"{prefix}loss_{objective}"] = mean_loss.detach().cpu()
            metrics[f"{prefix}rewards_{objective}/accuracies"] = (
                chosen_rewards > rejected_rewards
            ).float().mean().cpu()

        weights = preference.to(objective_losses[0].device, objective_losses[0].dtype)
        linear = sum(loss * weight for loss, weight in zip(objective_losses, weights))
        stch = smooth_tchebycheff(objective_losses, weights, mu=mu)
        metrics[f"{prefix}preference/safe"] = preference[0]
        metrics[f"{prefix}preference/help"] = preference[1]
        if train_eval == "train":
            self._pgc_linear = linear
            self._pgc_stch = stch
            self._pgc_preference = preference
        return linear, metrics

    def training_step(self, model, inputs):
        model.train()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        base_grads = torch.autograd.grad(
            self._pgc_linear, parameters, retain_graph=True, allow_unused=True
        )
        auxiliary_grads = torch.autograd.grad(
            self._pgc_stch, parameters, allow_unused=True
        )
        final_grads, diagnostic = projected_correction(
            base_grads, auxiliary_grads, strength=strength
        )
        divisor = float(self.args.gradient_accumulation_steps)
        for parameter, gradient in zip(parameters, final_grads):
            if gradient is None:
                continue
            contribution = gradient.detach() / divisor
            if parameter.grad is None:
                parameter.grad = contribution
            else:
                parameter.grad.add_(contribution)
        if not hasattr(self, "pgc_trace"):
            self.pgc_trace = []
        self.pgc_trace.append({
            "optimizer_step": int(self.state.global_step),
            "micro_batch": int(self.num_step),
            "harmlessness": float(self._pgc_preference[0]),
            "helpfulness": float(self._pgc_preference[1]),
            "loss_linear": float(self._pgc_linear.detach().cpu()),
            "loss_stch": float(self._pgc_stch.detach().cpu()),
            **diagnostic,
        })
        return loss.detach() / divisor

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "pgc_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "pgc_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.training_step = training_step
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._pgc_installed = True
