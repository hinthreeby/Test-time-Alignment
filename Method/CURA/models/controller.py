from __future__ import annotations

import torch
from torch import nn


class CuraController(nn.Module):
    def __init__(self, num_signals: int, feature_dim: int, hidden_dim=256, num_layers=2,
                 dropout=0.1, lambda_max=3.0, signal_costs=None):
        super().__init__()
        self.num_signals = int(num_signals)
        self.lambda_max = float(lambda_max)
        costs = signal_costs or [1.0] * num_signals
        if len(costs) != self.num_signals:
            raise ValueError(f"Expected {self.num_signals} signal costs, got {len(costs)}")
        self.register_buffer("signal_costs", torch.tensor(costs, dtype=torch.float32))
        layers = []
        width = feature_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(width, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim), nn.Dropout(dropout)])
            width = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.weight_head = nn.Linear(width, num_signals)
        self.strength_head = nn.Linear(width, 1)
        self.gate_head = nn.Linear(width, 1)
        self.selector = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.num_signals),
        )

    def forward(self, features, signal_mask=None):
        hidden = self.encoder(features.float())
        logits = self.weight_head(hidden) - 0.05 * self.signal_costs
        gate_logits = self.gate_head(hidden).squeeze(-1)
        if signal_mask is not None:
            if not signal_mask.bool().any(dim=-1).all():
                raise ValueError("At least one reward signal must be available per item")
            logits = logits.masked_fill(~signal_mask.bool(), torch.finfo(logits.dtype).min)
        return {
            "weights": torch.softmax(logits, dim=-1),
            "strength": self.lambda_max * torch.sigmoid(self.strength_head(hidden).squeeze(-1)),
            "gate_logits": gate_logits,
            "gate": torch.sigmoid(gate_logits),
        }

    def selection_logits(self, base_features):
        return self.selector(base_features.float()) - 0.05 * self.signal_costs

    def select_mask(self, base_features, budget: int):
        budget = max(1, min(int(budget), self.num_signals))
        indices = torch.topk(self.selection_logits(base_features), budget, dim=-1).indices
        return torch.zeros(
            base_features.size(0), self.num_signals, dtype=torch.bool, device=base_features.device
        ).scatter(1, indices, True)
