"""Smooth-Tchebycheff scalarization for preference-conditioned PARM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import torch
from scipy.stats import dirichlet


def smooth_tchebycheff(
    losses: Sequence[torch.Tensor],
    preference: torch.Tensor,
    mu: float = 0.1,
) -> torch.Tensor:
    """Stable STCH with the natural zero ideal point for nonnegative losses."""
    if not losses:
        raise ValueError("losses must be non-empty")
    if len(losses) != int(preference.numel()):
        raise ValueError("losses and preference must have the same length")
    if mu <= 0:
        raise ValueError("mu must be positive")
    stacked = torch.stack(list(losses))
    weights = preference.to(device=stacked.device, dtype=stacked.dtype)
    return float(mu) * torch.logsumexp(weights * stacked / float(mu), dim=0)


def install_stch_patch(mu: float = 0.1) -> None:
    """Replace only PARM's linear scalarization with ICML-2024 STCH."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_stch_installed", False):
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
                self.beta_obj[objective_index],
                objective_chosen_logps,
                objective_rejected_logps,
            )
            mean_loss = losses.mean()
            objective_losses.append(mean_loss)
            metrics[f"{prefix}loss_{objective}"] = mean_loss.detach().cpu()
            metrics[f"{prefix}rewards_{objective}/accuracies"] = (
                chosen_rewards > rejected_rewards
            ).float().mean().cpu()

        total_loss = smooth_tchebycheff(objective_losses, preference, mu=mu)
        metrics[f"{prefix}preference/safe"] = preference[0]
        metrics[f"{prefix}preference/help"] = preference[1]
        metrics[f"{prefix}stch/mu"] = torch.tensor(mu)

        if train_eval == "train":
            if not hasattr(self, "stch_trace"):
                self.stch_trace = []
            linear_loss = sum(
                loss * weight.to(loss.device)
                for loss, weight in zip(objective_losses, preference)
            )
            self.stch_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "micro_batch": int(self.num_step),
                    "harmlessness": float(preference[0]),
                    "helpfulness": float(preference[1]),
                    "loss_safe": float(objective_losses[0].detach().cpu()),
                    "loss_help": float(objective_losses[1].detach().cpu()),
                    "loss_linear": float(linear_loss.detach().cpu()),
                    "loss_stch": float(total_loss.detach().cpu()),
                    "mu": float(mu),
                }
            )
        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "stch_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "stch_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._stch_installed = True

