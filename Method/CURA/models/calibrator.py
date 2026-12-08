from __future__ import annotations

import torch
from torch import nn


class RobustSignalCalibrator(nn.Module):
    """Candidate-wise robust calibration with uncertainty from residual scale."""

    def __init__(self, num_signals: int, eps: float = 1e-6, default_log_var: float = -2.0):
        super().__init__()
        self.num_signals = int(num_signals)
        self.eps = float(eps)
        self.register_buffer("default_log_var", torch.full((self.num_signals,), float(default_log_var)))

    def forward(self, raw_scores: torch.Tensor, signal_mask: torch.Tensor | None = None):
        # [B, K, J], normalized independently across candidates K.
        scores = raw_scores.float()
        median = scores.median(dim=1, keepdim=True).values
        mad = (scores - median).abs().median(dim=1, keepdim=True).values
        mu = (scores - median) / (1.4826 * mad + self.eps)
        empirical_log_var = (scores - median).square().mean(dim=1, keepdim=True).clamp_min(self.eps).log()
        log_var = empirical_log_var.expand_as(scores)
        if signal_mask is not None:
            mask = signal_mask.bool().unsqueeze(1)
            mu = torch.where(mask, mu, torch.zeros_like(mu))
            unavailable = self.default_log_var.view(1, 1, -1).expand_as(scores) + 8.0
            log_var = torch.where(mask, log_var, unavailable)
        return mu, log_var.clamp(-12.0, 12.0)


class StableRobustSignalCalibrator(nn.Module):
    """Bounded robust calibration for target-free/MVP experiments.

    Unlike the legacy calibrator, uncertainty is expressed in normalized-score
    units. Near-constant candidate sets fall back to standard deviation and
    extreme robust residuals are clipped instead of producing arbitrarily large
    disagreement penalties.
    """

    def __init__(self, num_signals: int, eps: float = 1e-6,
                 default_log_var: float = -2.0, z_clip: float = 8.0):
        super().__init__()
        self.num_signals = int(num_signals)
        self.eps = float(eps)
        self.z_clip = float(z_clip)
        if self.z_clip <= 0:
            raise ValueError("z_clip must be positive")
        self.register_buffer("default_log_var", torch.full((self.num_signals,), float(default_log_var)))

    def forward(self, raw_scores: torch.Tensor, signal_mask: torch.Tensor | None = None):
        scores = raw_scores.float()
        median = scores.median(dim=1, keepdim=True).values
        residual = scores - median
        mad_scale = 1.4826 * residual.abs().median(dim=1, keepdim=True).values
        std_scale = scores.std(dim=1, keepdim=True, unbiased=False)
        scale = torch.where(mad_scale > self.eps, mad_scale, std_scale).clamp_min(self.eps)
        unbounded = residual / scale
        mu = unbounded.clamp(-self.z_clip, self.z_clip)

        # A high std/MAD ratio indicates a contaminated or nearly degenerate
        # candidate set. Clipped residuals receive additional candidate-level
        # uncertainty, while ordinary candidates retain the configured prior.
        contamination = (std_scale / scale).clamp_min(1.0).log()
        clipped_excess = (unbounded.abs() - self.z_clip).clamp_min(0.0).log1p()
        prior = self.default_log_var.view(1, 1, -1)
        log_var = prior + 2.0 * contamination + clipped_excess
        if signal_mask is not None:
            mask = signal_mask.bool().unsqueeze(1)
            mu = torch.where(mask, mu, torch.zeros_like(mu))
            log_var = torch.where(mask, log_var, torch.full_like(log_var, 8.0))
        return mu, log_var.clamp(-12.0, 8.0)


class HeteroscedasticSignalCalibrator(nn.Module):
    """Signal-specific utility calibration with candidate-level uncertainty.

    Every signal owns a small network. Inputs contain its raw score and robust
    within-candidate-set statistics, so uncertainty can vary by candidate rather
    than becoming a step-wise constant that disappears under softmax.
    """

    def __init__(self, num_signals: int, hidden_dim: int = 32, eps: float = 1e-6):
        super().__init__()
        self.num_signals = int(num_signals)
        self.eps = float(eps)
        self.networks = nn.ModuleList([
            nn.Sequential(nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
                          nn.GELU(), nn.Linear(hidden_dim, 2))
            for _ in range(self.num_signals)
        ])

    def forward(self, raw_scores: torch.Tensor, signal_mask: torch.Tensor | None = None):
        scores = raw_scores.float()
        if scores.size(-1) != self.num_signals:
            raise ValueError(f"Expected {self.num_signals} signals, got {scores.size(-1)}")
        median = scores.median(dim=1, keepdim=True).values
        mad = (scores - median).abs().median(dim=1, keepdim=True).values
        robust = ((scores - median) / (1.4826 * mad + self.eps)).clamp(-8.0, 8.0)
        outputs = []
        for index, network in enumerate(self.networks):
            raw = scores[..., index:index + 1]
            signed_log_raw = raw.sign() * raw.abs().log1p()
            signed_log_median = median[..., index:index + 1].sign() * median[..., index:index + 1].abs().log1p()
            features = torch.cat([
                signed_log_raw, robust[..., index:index + 1],
                signed_log_median.expand_as(raw),
                mad[..., index:index + 1].expand_as(raw).log1p(),
            ], dim=-1)
            outputs.append(network(features))
        parameters = torch.stack(outputs, dim=-2)
        mu, log_var = parameters[..., 0], parameters[..., 1].clamp(-12.0, 8.0)
        if signal_mask is not None:
            mask = signal_mask.bool().unsqueeze(1)
            mu = torch.where(mask, mu, torch.zeros_like(mu))
            log_var = torch.where(mask, log_var, torch.full_like(log_var, 8.0))
        return mu, log_var


def build_calibrator(config, num_signals: int):
    calibration = config["calibration"]
    mode = calibration["mode"]
    if mode == "robust_zscore":
        return RobustSignalCalibrator(
            num_signals, calibration.get("epsilon", 1e-6), calibration.get("default_log_var", -2.0)
        )
    if mode == "stable_robust_zscore":
        return StableRobustSignalCalibrator(
            num_signals, calibration.get("epsilon", 1e-6),
            calibration.get("default_log_var", -2.0), calibration.get("z_clip", 8.0)
        )
    if mode == "learned_heteroscedastic":
        return HeteroscedasticSignalCalibrator(
            num_signals, calibration.get("hidden_dim", 32), calibration.get("epsilon", 1e-6)
        )
    raise ValueError(f"Unknown calibration mode: {mode}")
