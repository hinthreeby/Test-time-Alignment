"""Stratified multi-ray preference updates for PARM.

SMR-PARM uses the existing gradient-accumulation microbatches as evenly spaced
preference rays.  Every optimizer update therefore aggregates gradients from
the full two-objective simplex without adding model forwards, parameters, or
inference work.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch


@dataclass(frozen=True)
class StratifiedMultiRaySchedule:
    accumulation_steps: int

    def __post_init__(self) -> None:
        if self.accumulation_steps < 2:
            raise ValueError("SMR requires at least two gradient-accumulation microbatches")

    @property
    def helpfulness_rays(self) -> tuple[float, ...]:
        denominator = self.accumulation_steps - 1
        return tuple(index / denominator for index in range(self.accumulation_steps))

    def at_microbatch(self, train_microbatch: int) -> tuple[float, float, int]:
        index = int(train_microbatch) % self.accumulation_steps
        helpfulness = self.helpfulness_rays[index]
        return 1.0 - helpfulness, helpfulness, index


def install_smr_patch(schedule: StratifiedMultiRaySchedule) -> None:
    """Install the sampler-only patch before PARM constructs its trainer."""
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_smr_installed", False):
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
            train_microbatch = getattr(self, "smr_train_microbatch", 0)
            safe, help_, ray_index = schedule.at_microbatch(train_microbatch)
            self.smr_train_microbatch = train_microbatch + 1
        else:
            safe, help_, ray_index = 0.5, 0.5, -1
        preference = torch.tensor([safe, help_], dtype=torch.float32)

        if list(self.obj_key) != ["safe", "help"]:
            raise ValueError(f"SMR expects PARM objective order ['safe', 'help']; got {self.obj_key}")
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
        if train_eval == "train":
            if not hasattr(self, "smr_preference_trace"):
                self.smr_preference_trace = []
            self.smr_preference_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "train_microbatch": int(self.smr_train_microbatch - 1),
                    "ray_index": ray_index,
                    "harmlessness": safe,
                    "helpfulness": help_,
                    "loss_safe": float(objective_losses[0].detach().cpu()),
                    "loss_help": float(objective_losses[1].detach().cpu()),
                    "loss_weighted": float(total_loss.detach().cpu()),
                }
            )
        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "preference_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "smr_preference_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._smr_installed = True

