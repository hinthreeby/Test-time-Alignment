"""Objective-specific length-normalized ARM training for PARM (OSLN-PARM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from scipy.stats import dirichlet


def objective_sequence_scores(
    response0_sum: torch.Tensor,
    response1_sum: torch.Tensor,
    response0_length: torch.Tensor,
    response1_length: torch.Tensor,
    objective: str,
) -> torch.Tensor:
    """Stack response scores, normalizing helpfulness only."""
    scores = torch.stack((response0_sum, response1_sum), dim=1)
    if objective == "safe":
        return scores
    if objective == "help":
        lengths = torch.stack((response0_length, response1_length), dim=1).to(scores.dtype)
        if torch.any(lengths <= 0):
            raise ValueError("response token lengths must be positive")
        return scores / lengths
    raise ValueError(f"unsupported objective: {objective}")


def install_osln_patch() -> None:
    from pref_arm_trainer import PrefARMTrainer

    if getattr(PrefARMTrainer, "_osln_installed", False):
        return
    original_train = PrefARMTrainer.train

    def forward_with_lengths(self, model, batch):
        concatenated = self.concatenated_inputs(
            batch,
            is_encoder_decoder=self.is_encoder_decoder,
            label_pad_token_id=self.label_pad_token_id,
            padding_value=self.padding_value,
            device=self.accelerator.device,
        )
        chosen_count = batch["chosen_labels"].shape[0]
        model_kwargs = (
            {
                "labels": concatenated["concatenated_labels"],
                "decoder_input_ids": concatenated.pop("concatenated_decoder_input_ids", None),
            }
            if self.is_encoder_decoder
            else {}
        )
        all_logits = model(
            concatenated["concatenated_input_ids"],
            attention_mask=concatenated["concatenated_attention_mask"],
            use_cache=False,
            **model_kwargs,
        ).logits
        all_logps, valid_lengths = self.get_batch_logps(
            all_logits,
            concatenated["concatenated_labels"],
            is_encoder_decoder=self.is_encoder_decoder,
            label_pad_token_id=self.label_pad_token_id,
        )
        return (
            all_logps[:chosen_count],
            all_logps[chosen_count:],
            valid_lengths[:chosen_count],
            valid_lengths[chosen_count:],
        )

    def get_batch_loss_metrics(
        self,
        model,
        batch,
        train_eval: Literal["train", "eval"] = "train",
    ):
        if list(self.obj_key) != ["safe", "help"]:
            raise ValueError(f"OSLN expects objective order ['safe', 'help']; got {self.obj_key}")
        self.num_step += 1
        preference = torch.tensor(dirichlet.rvs([self.pref_sample_p] * 2))[0]
        for name, parameter in model.named_parameters():
            if "pref_vec" in name:
                parameter.data.copy_(preference.to(parameter.device, dtype=parameter.dtype))
                parameter.requires_grad_(False)

        response0_sum, response1_sum, response0_length, response1_length = forward_with_lengths(
            self, model, batch
        )
        batch_size = response0_sum.shape[0]
        rows = torch.arange(batch_size, device=response0_sum.device)
        objective_losses = []
        metrics = {}
        prefix = "eval_" if train_eval == "eval" else ""
        accuracy = {}
        for objective_index, objective in enumerate(self.obj_key):
            scores = objective_sequence_scores(
                response0_sum,
                response1_sum,
                response0_length,
                response1_length,
                objective,
            )
            preferred_index = torch.tensor(
                [batch["labels"][i][objective] for i in range(batch_size)],
                device=scores.device,
                dtype=torch.long,
            )
            dispreferred_index = 1 - preferred_index
            preferred = scores[rows, preferred_index]
            dispreferred = scores[rows, dispreferred_index]
            losses, preferred_rewards, dispreferred_rewards = self.arm_loss(
                self.beta_obj[objective_index], preferred, dispreferred
            )
            mean_loss = losses.mean()
            objective_losses.append(mean_loss)
            accuracy[objective] = float((preferred_rewards > dispreferred_rewards).float().mean().cpu())
            metrics[f"{prefix}loss_{objective}"] = mean_loss.detach().cpu()
            metrics[f"{prefix}rewards_{objective}/accuracies"] = torch.tensor(accuracy[objective])

        total_loss = sum(loss * weight for loss, weight in zip(objective_losses, preference))
        metrics[f"{prefix}preference/safe"] = preference[0]
        metrics[f"{prefix}preference/help"] = preference[1]
        if train_eval == "train":
            if not hasattr(self, "osln_trace"):
                self.osln_trace = []
            self.osln_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "micro_batch": int(self.num_step),
                    "harmlessness": float(preference[0]),
                    "helpfulness": float(preference[1]),
                    "loss_safe": float(objective_losses[0].detach().cpu()),
                    "loss_help": float(objective_losses[1].detach().cpu()),
                    "loss_weighted": float(total_loss.detach().cpu()),
                    "accuracy_safe": accuracy["safe"],
                    "accuracy_help": accuracy["help"],
                    "mean_response0_tokens": float(response0_length.float().mean().cpu()),
                    "mean_response1_tokens": float(response1_length.float().mean().cpu()),
                }
            )
        return total_loss, metrics

    def train_and_persist(self, *args, **kwargs):
        result = original_train(self, *args, **kwargs)
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.state.save_to_json(str(output_dir / "trainer_state.json"))
        with (output_dir / "osln_trace.jsonl").open("w", encoding="utf-8") as handle:
            for row in getattr(self, "osln_trace", []):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    PrefARMTrainer.get_batch_loss_metrics = get_batch_loss_metrics
    PrefARMTrainer.train = train_and_persist
    PrefARMTrainer._osln_installed = True

