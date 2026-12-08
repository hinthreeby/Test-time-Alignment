from __future__ import annotations

import torch

from stch_trainer import smooth_tchebycheff


def test_stch_matches_stable_definition():
    losses = [torch.tensor(0.7), torch.tensor(0.9)]
    preference = torch.tensor([0.25, 0.75])
    actual = smooth_tchebycheff(losses, preference, mu=0.1)
    expected = 0.1 * torch.logsumexp(
        preference * torch.stack(losses) / 0.1, dim=0
    )
    assert torch.allclose(actual, expected)


def test_stch_gradient_emphasizes_larger_weighted_loss():
    safe = torch.tensor(0.7, requires_grad=True)
    help_ = torch.tensor(0.9, requires_grad=True)
    value = smooth_tchebycheff([safe, help_], torch.tensor([0.5, 0.5]), mu=0.1)
    value.backward()
    assert help_.grad > safe.grad > 0


def test_stch_validates_inputs():
    try:
        smooth_tchebycheff([torch.tensor(1.0)], torch.tensor([0.5, 0.5]))
    except ValueError:
        pass
    else:
        raise AssertionError("expected mismatched length failure")

