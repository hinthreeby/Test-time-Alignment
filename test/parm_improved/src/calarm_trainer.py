"""Calibrated implicit-reward training for PARM (Cal-ARM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from scipy.stats import dirichlet


def implicit_rewards(
    beta: float,
    policy_preferred: torch.Tensor,
    policy_rejected: torch.Tensor,
    base_preferred: torch.Tensor,
    base_rejected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached-reference, base-relative sequence rewards."""
    return (
        beta * (policy_preferred - base_preferred.detach()),
        beta * (policy_rejected - base_rejected.detach()),
    )


def calibration_loss(
    preferred_reward: torch.Tensor,
    rejected_reward: torch.Tensor,
    preferred_target: float = 0.5,
    rejected_target: float = -0.5,
) -> torch.Tensor:
    """Cal-DPO-style absolute reward anchoring, one value per pair."""
    return (preferred_reward - preferred_target).square() + (
        rejected_reward - rejected_target
    ).square()


def install_calarm_patch() -> None:
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_calarm_installed", False):
        return
    original_train = PrefARMTrainer.train

    def get_batch_loss_metrics(
        self,
        model,
        batch,
        train_eval: Literal["train", "eval"] = "train",
    ):
        if list(self.obj_key) != ["safe", "help"]:
            raise ValueError(f"Cal-ARM expects objective order ['safe', 'help']; got {self.obj_key}")
        self.num_step += 1
        preference = torch.tensor(dirichlet.rvs([self.pref_sample_p] * 2))[0]
        for name, parameter in model.named_parameters():
            if "pref_vec" in name:
                parameter.data.copy_(preference.to(parameter.device, dtype=parameter.dtype))
                parameter.requires_grad_(False)

        # Compute the detached reference first.  With gradient checkpointing,
        # changing adapter enablement after constructing the policy graph can
        # make backward recomputation observe different module state.
        with torch.no_grad(), model.disable_adapter():
            base0, base1, _, _ = self.concatenated_forward(model, batch)
        policy0, policy1, _, _ = self.concatenated_forward(model, batch)

        policy_scores = torch.stack((policy0, policy1), dim=1)
        base_scores = torch.stack((base0, base1), dim=1)
        batch_size = policy0.shape[0]
        rows = torch.arange(batch_size, device=policy0.device)
        objective_losses = []
        trace_objectives = {}
        metrics = {}
        prefix = "eval_" if train_eval == "eval" else ""
        for objective_index, objective in enumerate(self.obj_key):
            preferred_index = torch.tensor(
                [batch["labels"][i][objective] for i in range(batch_size)],
                device=policy0.device,
                dtype=torch.long,
            )
            rejected_index = 1 - preferred_index
            policy_preferred = policy_scores[rows, preferred_index]
            policy_rejected = policy_scores[rows, rejected_index]
            base_preferred = base_scores[rows, preferred_index]
            base_rejected = base_scores[rows, rejected_index]
            pair_losses, pair_preferred_reward, pair_rejected_reward = self.arm_loss(
                self.beta_obj[objective_index], policy_preferred, policy_rejected
            )
            calibrated_preferred, calibrated_rejected = implicit_rewards(
                float(self.beta_obj[objective_index]),
                policy_preferred,
                policy_rejected,
                base_preferred,
                base_rejected,
            )
            calibration = calibration_loss(calibrated_preferred, calibrated_rejected)
            pair_mean = pair_losses.mean()
            calibration_mean = calibration.mean()
            combined = pair_mean + calibration_mean
            objective_losses.append(combined)
            accuracy = (pair_preferred_reward > pair_rejected_reward).float().mean()
            metrics[f"{prefix}loss_{objective}"] = combined.detach().cpu()
            metrics[f"{prefix}pair_loss_{objective}"] = pair_mean.detach().cpu()
            metrics[f"{prefix}calibration_loss_{objective}"] = calibration_mean.detach().cpu()
            metrics[f"{prefix}rewards_{objective}/accuracies"] = accuracy.detach().cpu()
            trace_objectives[objective] = {
                "pair_loss": float(pair_mean.detach().cpu()),
                "calibration_loss": float(calibration_mean.detach().cpu()),
                "combined_loss": float(combined.detach().cpu()),
                "accuracy": float(accuracy.detach().cpu()),
                "preferred_reward": float(calibrated_preferred.detach().mean().cpu()),
                "rejected_reward": float(calibrated_rejected.detach().mean().cpu()),
            }

        total_loss = sum(loss * weight for loss, weight in zip(objective_losses, preference))
        metrics[f"{prefix}preference/safe"] = preference[0]
        metrics[f"{prefix}preference/help"] = preference[1]
        if train_eval == "train":
            if not hasattr(self, "calarm_trace"):
                self.calarm_trace = []
            self.calarm_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "micro_batch": int(self.num_step),
                    "harmlessness": float(preference[0]),
                    "helpfulness": float(preference[1]),
                    "loss_weighted": float(total_loss.detach().cpu()),
                    "safe": trace_objectives["safe"],
                    "help": trace_objectives["help"],
                }
            )
        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "calarm_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "calarm_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._calarm_installed = True
