"""
TokenRouter — TARO-style gate for adaptive PARM guidance.

Predicts w_t ∈ {0, w_fixed} (binary) or w_t ∈ [0, 1] (continuous).
The ``taro_quality_v2`` schema observes both base and PARM distributions, as
required by the quality-routing interpretation of TARO.  Older base-only
schemas remain loadable for explicit legacy experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouterOutput:
    gate_prob: torch.Tensor    # (batch,) probability of w > 0
    w_t: torch.Tensor          # (batch,) selected weight
    uncertainty: torch.Tensor  # (batch,) uncertainty estimate


class TokenRouter(nn.Module):
    """
    Binary token-level intervention controller.

    Input features (same as ObjectiveTracker + objective deficits):
        - top_k log-probs        (top_k,)
        - entropy                (1,)
        - top-1/top-2 margin     (1,)
        - normalized position    (1,)
        - alpha_t                (K,)
        - objective_deficits     (K,)   how far each objective is behind
        - previous gate decision (1,)

    Output:
        - gate_prob: P(w_t > 0)
        - w_t: selected weight (binary: 0 or w_fixed; or continuous)
    """

    def __init__(
        self,
        num_objectives: int = 2,
        top_k: int = 32,
        hidden_dim: int = 64,
        w_fixed: float = 1.0,
        mode: str = "binary",   # "binary" | "continuous"
        dropout: float = 0.1,
        feature_schema: str = "taro_quality_v2",
        candidate_weights: Optional[list[float]] = None,
        decision_margin: float = 0.002,
    ):
        super().__init__()
        if num_objectives <= 0:
            raise ValueError("num_objectives must be positive")
        if top_k < 2:
            raise ValueError("top_k must be >= 2")
        if hidden_dim < 2:
            raise ValueError("hidden_dim must be >= 2")
        if not 0.0 <= w_fixed <= 1.0:
            raise ValueError("w_fixed must be in [0, 1]")
        if mode not in {"binary", "continuous", "utility_grid"}:
            raise ValueError("mode must be 'binary', 'continuous', or 'utility_grid'")
        if feature_schema not in {"full_v1", "compact_v1", "taro_quality_v2", "taro_quality_v3"}:
            raise ValueError(
                "feature_schema must be 'full_v1', 'compact_v1', "
                "'taro_quality_v2', or 'taro_quality_v3'"
            )
        self.num_objectives = num_objectives
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.w_fixed = w_fixed
        self.mode = mode
        self.dropout = dropout
        self.feature_schema = feature_schema
        self.candidate_weights = [float(value) for value in (
            candidate_weights or [0.0, 0.25, 0.5, 0.75, 1.0]
        )]
        if sorted(set(self.candidate_weights)) != self.candidate_weights:
            raise ValueError("candidate_weights must be unique and sorted")
        if not self.candidate_weights or any(
            value < 0.0 or value > 1.0 for value in self.candidate_weights
        ):
            raise ValueError("candidate_weights must be non-empty and in [0, 1]")
        if 1.0 not in self.candidate_weights:
            raise ValueError("candidate_weights must include the safe PARM fallback w=1")
        if decision_margin < 0:
            raise ValueError("decision_margin must be non-negative")
        self.decision_margin = float(decision_margin)

        # full_v1: top-k logprobs + entropy + logprob margin + position
        # compact_v1: entropy + top1 prob + probability margin + top-k mass + position
        if feature_schema == "full_v1":
            distribution_dim = top_k + 2
        elif feature_schema == "compact_v1":
            distribution_dim = 4
        elif feature_schema in {"taro_quality_v2", "taro_quality_v3"}:
            # base/parm: entropy, top1 probability, probability margin,
            # top-k mass; plus top1 disagreement, top-k overlap, JS, sym-KL.
            distribution_dim = 12
        # v3 deliberately removes objective deficits and previous-gate state:
        # the offline oracle observes fixed preference-conditioned states, so
        # manufacturing those unavailable features as zeros causes train/serve
        # skew. MATO's current preference already carries the objective state.
        controller_dim = 1 + num_objectives
        if feature_schema != "taro_quality_v3":
            controller_dim += num_objectives + 1
        input_dim = distribution_dim + controller_dim
        self.input_dim = input_dim
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_scale", torch.ones(input_dim))

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.gate_head = nn.Linear(hidden_dim // 2, 1)
        self.utility_head = nn.Linear(hidden_dim // 2, len(self.candidate_weights))
        self.uncertainty_head = nn.Linear(hidden_dim // 2, 1)

    def build_features(
        self,
        base_logits: torch.Tensor,    # (batch, vocab)
        parm_logits: Optional[torch.Tensor],  # required by taro_quality_v2
        alpha_t: torch.Tensor,        # (K,) or (batch, K)
        objective_deficits: torch.Tensor,  # (K,) or (batch, K)
        step_index: int,
        max_steps: int = 256,
        prev_gate: Optional[torch.Tensor] = None,  # (batch,) or None
    ) -> torch.Tensor:
        batch = base_logits.shape[0]

        # Divergence features are numerically fragile in fp16 (1e-12 rounds to
        # zero), so compute distribution statistics in float32.
        log_probs = F.log_softmax(base_logits.float(), dim=-1)
        top_k_lp, _ = log_probs.topk(self.top_k, dim=-1)  # (batch, top_k)

        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)

        top2_lp = top_k_lp[:, :2]
        logprob_margin = top2_lp[:, 0:1] - top2_lp[:, 1:2]

        pos = torch.tensor([[step_index / max(max_steps - 1, 1)]],
                           dtype=base_logits.dtype, device=base_logits.device).expand(batch, 1)

        if alpha_t.dim() == 1:
            alpha_t = alpha_t.unsqueeze(0).expand(batch, -1)
        alpha_t = alpha_t.to(base_logits.dtype)

        if objective_deficits.dim() == 1:
            objective_deficits = objective_deficits.unsqueeze(0).expand(batch, -1)
        objective_deficits = objective_deficits.to(base_logits.dtype)

        if prev_gate is None:
            prev_gate_feat = torch.zeros(batch, 1, dtype=base_logits.dtype, device=base_logits.device)
        else:
            prev_gate_feat = prev_gate.unsqueeze(-1).to(base_logits.dtype)

        if self.feature_schema == "full_v1":
            distribution_features = [top_k_lp, entropy, logprob_margin]
        elif self.feature_schema == "compact_v1":
            top_k_probs = top_k_lp.exp()
            top1_probability = top_k_probs[:, 0:1]
            probability_margin = top_k_probs[:, 0:1] - top_k_probs[:, 1:2]
            top_k_mass = top_k_probs.sum(dim=-1, keepdim=True)
            distribution_features = [
                entropy, top1_probability, probability_margin, top_k_mass
            ]
        else:
            if parm_logits is None:
                raise ValueError("taro_quality_v2 requires parm_logits")
            if parm_logits.shape != base_logits.shape:
                raise ValueError("parm_logits must match base_logits")
            parm_lp = F.log_softmax(parm_logits.float(), dim=-1)
            parm_probs = parm_lp.exp()
            parm_topk_lp, parm_topk_ids = parm_lp.topk(self.top_k, dim=-1)
            base_topk_ids = log_probs.topk(self.top_k, dim=-1).indices
            base_topk_probs = top_k_lp.exp()
            parm_topk_probs = parm_topk_lp.exp()
            parm_entropy = -(parm_probs * parm_lp).sum(dim=-1, keepdim=True)
            parm_margin = parm_topk_probs[:, 0:1] - parm_topk_probs[:, 1:2]
            top1_disagreement = (
                base_topk_ids[:, :1] != parm_topk_ids[:, :1]
            ).to(base_logits.dtype)
            overlap = (
                base_topk_ids.unsqueeze(-1) == parm_topk_ids.unsqueeze(-2)
            ).any(dim=-1).to(base_logits.dtype).mean(dim=-1, keepdim=True)
            mixture = 0.5 * (probs + parm_probs)
            mixture_lp = mixture.clamp_min(1e-12).log()
            kl_base_mix = (probs * (log_probs - mixture_lp)).sum(-1, keepdim=True)
            kl_parm_mix = (parm_probs * (parm_lp - mixture_lp)).sum(-1, keepdim=True)
            js = 0.5 * (kl_base_mix + kl_parm_mix)
            kl_base_parm = (probs * (log_probs - parm_lp)).sum(-1, keepdim=True)
            kl_parm_base = (parm_probs * (parm_lp - log_probs)).sum(-1, keepdim=True)
            symmetric_kl = 0.5 * (kl_base_parm + kl_parm_base)
            distribution_features = [
                entropy,
                base_topk_probs[:, 0:1],
                base_topk_probs[:, 0:1] - base_topk_probs[:, 1:2],
                base_topk_probs.sum(dim=-1, keepdim=True),
                parm_entropy,
                parm_topk_probs[:, 0:1],
                parm_margin,
                parm_topk_probs.sum(dim=-1, keepdim=True),
                top1_disagreement,
                overlap,
                js,
                symmetric_kl,
            ]

        controller_features = [pos, alpha_t]
        if self.feature_schema != "taro_quality_v3":
            controller_features.extend((objective_deficits, prev_gate_feat))
        features = torch.cat([*distribution_features, *controller_features], dim=-1)
        return features.to(dtype=self.net[0].weight.dtype)

    def set_feature_normalization(
        self, mean: torch.Tensor, scale: torch.Tensor
    ) -> None:
        if mean.numel() != self.input_dim or scale.numel() != self.input_dim:
            raise ValueError("Feature normalization dimension mismatch")
        self.feature_mean.copy_(mean.detach().reshape(-1).to(self.feature_mean))
        self.feature_scale.copy_(
            scale.detach().reshape(-1).clamp_min(1e-6).to(self.feature_scale)
        )

    def gate_logits_from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Return pre-sigmoid gate logits for precomputed training features."""
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, got {features.shape[-1]}"
            )
        features = (features - self.feature_mean) / self.feature_scale
        hidden = self.net(features)
        return self.gate_head(hidden).squeeze(-1)

    def utility_logits_from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Predict per-action utility advantages relative to fixed PARM."""
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, got {features.shape[-1]}"
            )
        features = (features - self.feature_mean) / self.feature_scale
        return self.utility_head(self.net(features))

    def forward_features(
        self,
        features: torch.Tensor,
        threshold: float = 0.5,
    ) -> RouterOutput:
        """Run the router on features materialized by an offline oracle."""
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, got {features.shape[-1]}"
            )
        features = (features - self.feature_mean) / self.feature_scale
        hidden = self.net(features)
        gate_logits = self.gate_head(hidden).squeeze(-1)
        gate_prob = torch.sigmoid(gate_logits)
        uncertainty = self.uncertainty_head(hidden).squeeze(-1).exp()
        if self.mode == "utility_grid":
            utilities = self.utility_head(hidden)
            weights = torch.tensor(
                self.candidate_weights, dtype=utilities.dtype, device=utilities.device
            )
            fallback_index = self.candidate_weights.index(1.0)
            best_index = utilities.argmax(dim=-1)
            best_utility = utilities.gather(-1, best_index.unsqueeze(-1)).squeeze(-1)
            fallback_utility = utilities[:, fallback_index]
            use_adaptive = (best_index != fallback_index) & (
                best_utility - fallback_utility > self.decision_margin
            )
            selected_index = torch.where(
                use_adaptive, best_index, torch.full_like(best_index, fallback_index)
            )
            w_t = weights[selected_index]
            action_probabilities = torch.softmax(utilities, dim=-1)
            gate_prob = 1.0 - action_probabilities[:, fallback_index]
            uncertainty = -(action_probabilities * action_probabilities.clamp_min(1e-12).log()).sum(-1)
        elif self.mode == "binary":
            w_t = (gate_prob > threshold).to(gate_prob.dtype) * self.w_fixed
        else:
            w_t = gate_prob * self.w_fixed
        return RouterOutput(gate_prob=gate_prob, w_t=w_t, uncertainty=uncertainty)

    def forward(
        self,
        base_logits: torch.Tensor,
        parm_logits: Optional[torch.Tensor],
        alpha_t: torch.Tensor,
        objective_deficits: torch.Tensor,
        step_index: int,
        max_steps: int = 256,
        prev_gate: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> RouterOutput:
        features = self.build_features(
            base_logits, parm_logits, alpha_t, objective_deficits,
            step_index, max_steps, prev_gate
        )
        return self.forward_features(features, threshold)

    def save(self, path: str, metadata: Optional[dict[str, Any]] = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "num_objectives": self.num_objectives,
                "top_k": self.top_k,
                "hidden_dim": self.hidden_dim,
                "w_fixed": self.w_fixed,
                "mode": self.mode,
                "dropout": self.dropout,
                "feature_schema": self.feature_schema,
                "candidate_weights": self.candidate_weights,
                "decision_margin": self.decision_margin,
            },
            "metadata": metadata or {},
        }, destination)

    @classmethod
    def load(cls, path: str, **kwargs) -> "TokenRouter":
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt.get("config", {})
        cfg.update(kwargs)
        model = cls(**cfg)
        # Normalization buffers were introduced with taro_quality_v3. Loading
        # an older checkpoint keeps identity normalization for compatibility.
        model.load_state_dict(ckpt["state_dict"], strict=False)
        return model
