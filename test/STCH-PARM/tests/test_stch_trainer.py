from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from stch_trainer import smooth_tchebycheff  # noqa: E402


def test_stch_matches_logsumexp_definition():
    losses = [torch.tensor(0.4), torch.tensor(0.8)]
    preference = torch.tensor([0.25, 0.75])
    actual = smooth_tchebycheff(losses, preference, mu=0.1)
    expected = 0.1 * torch.logsumexp(preference * torch.stack(losses) / 0.1, dim=0)
    assert torch.allclose(actual, expected)


def test_stch_is_differentiable_and_uses_no_linear_blend():
    first, second = torch.tensor(0.4, requires_grad=True), torch.tensor(0.8, requires_grad=True)
    loss = smooth_tchebycheff([first, second], torch.tensor([0.25, 0.75]), mu=0.1)
    gradients = torch.autograd.grad(loss, (first, second))
    assert all(gradient is not None and torch.isfinite(gradient) for gradient in gradients)
    assert not torch.allclose(loss, 0.25 * first + 0.75 * second)


@pytest.mark.parametrize("mu", [0.0, -0.1])
def test_invalid_mu_rejected(mu):
    with pytest.raises(ValueError, match="positive"):
        smooth_tchebycheff([torch.tensor(1.0)], torch.tensor([1.0]), mu=mu)

