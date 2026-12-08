"""Deterministic annealed preference scheduling for PARM's ARM trainer.

The patch changes only how the per-step preference is selected.  PBLoRA,
the objective losses, and the preference-weighted loss aggregation remain
identical to PARM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch


@dataclass(frozen=True)
class AnnealedPreferenceSchedule:
    """Cycle fixed rays and anneal them from the simplex centre to the rays."""

    max_steps: int
    helpfulness_rays: tuple[float, ...] = (0.05, 0.275, 0.5, 0.725, 0.95)
    min_exponent: float = 0.05
    anneal_horizon: float = 1.0

    def __post_init__(self) -> None:
        if self.max_steps < 2:
            raise ValueError("max_steps must be at least 2")
        if not self.helpfulness_rays or any(not 0.0 < ray < 1.0 for ray in self.helpfulness_rays):
            raise ValueError("helpfulness rays must lie strictly inside (0, 1)")
        if not 0.0 < self.min_exponent <= 1.0:
            raise ValueError("min_exponent must be in (0, 1]")
        if self.anneal_horizon <= 0.0:
            raise ValueError("anneal_horizon must be positive")

    def at(self, optimizer_step: int) -> tuple[float, float, float, float]:
        """Return (harmlessness, helpfulness, exponent, base helpfulness)."""
        clipped_step = min(max(int(optimizer_step), 0), self.max_steps - 1)
        progress = clipped_step / (self.max_steps - 1)
        exponent = max(self.min_exponent, min(progress / self.anneal_horizon, 1.0))
        base_help = self.helpfulness_rays[clipped_step % len(self.helpfulness_rays)]
        help_weight = base_help**exponent
        safe_weight = (1.0 - base_help) ** exponent
        normalizer = help_weight + safe_weight
        helpfulness = help_weight / normalizer
        harmlessness = safe_weight / normalizer
        return harmlessness, helpfulness, exponent, base_help


def _write_training_artifacts(trainer, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))
    trace = getattr(trainer, "dap_preference_trace", [])
    with (output_dir / "preference_trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in trace:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def install_state_persistence() -> None:
    """Persist PARM learning curves without changing its optimization."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_parm_state_persistence_installed", False):
        return
    original_train = PrefARMTrainer.train

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        _write_training_artifacts(self, Path(self.args.output_dir))
        return result

    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._parm_state_persistence_installed = True


def install_dap_patch(schedule: AnnealedPreferenceSchedule) -> None:
    """Install DAP before PARM constructs ``PrefARMTrainer``."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_dap_installed", False):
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

        if train_eval == "train":
            safe, help_, exponent, base_help = schedule.at(self.state.global_step)
        else:
            safe, help_, exponent, base_help = 0.5, 0.5, 1.0, 0.5
        preference = torch.tensor([safe, help_], dtype=torch.float32)

        if len(self.obj_key) != 2 or list(self.obj_key) != ["safe", "help"]:
            raise ValueError(f"DAP expects PARM objective order ['safe', 'help']; got {self.obj_key}")
        for name, parameter in model.named_parameters():
            if "pref_vec" in name:
                parameter.data = preference.to(parameter.device)
                parameter.requires_grad = False

        chosen_logps, rejected_logps, chosen_logits, rejected_logits = self.concatenated_forward(model, batch)
        batch_size = chosen_logps.size(0)
        concat_logps = torch.cat([chosen_logps.unsqueeze(1), rejected_logps.unsqueeze(1)], dim=1)
        concat_logits = torch.cat([chosen_logits.unsqueeze(1), rejected_logits.unsqueeze(1)], dim=1)
        objective_losses = []
        prefix = "eval_" if train_eval == "eval" else ""
        for objective_index, objective in enumerate(self.obj_key):
            chosen_index = [batch["labels"][i][objective] for i in range(batch_size)]
            rejected_index = [1 - batch["labels"][i][objective] for i in range(batch_size)]
            objective_rejected_logps = concat_logps[range(batch_size), rejected_index]
            objective_chosen_logps = concat_logps[range(batch_size), chosen_index]
            # Preserve PARM's indexing and computation exactly; logits are retained
            # to make this correspondence explicit even though ARM does not use them.
            _ = concat_logits[range(batch_size), rejected_index]
            _ = concat_logits[range(batch_size), chosen_index]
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
        metrics[f"{prefix}schedule/exponent"] = torch.tensor(exponent)

        if train_eval == "train":
            if not hasattr(self, "dap_preference_trace"):
                self.dap_preference_trace = []
            self.dap_preference_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "micro_batch": int(self.num_step),
                    "harmlessness": safe,
                    "helpfulness": help_,
                    "base_helpfulness_ray": base_help,
                    "exponent": exponent,
                    "loss_safe": float(objective_losses[0].detach().cpu()),
                    "loss_help": float(objective_losses[1].detach().cpu()),
                    "loss_weighted": float(total_loss.detach().cpu()),
                }
            )
        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        _write_training_artifacts(self, Path(self.args.output_dir))
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._dap_installed = True

