from __future__ import annotations

import torch

from calarm_trainer import calibration_loss, implicit_rewards


def test_implicit_rewards_are_reference_relative_and_reference_detached():
    preferred = torch.tensor([3.0], requires_grad=True)
    rejected = torch.tensor([1.0], requires_grad=True)
    base_preferred = torch.tensor([2.0], requires_grad=True)
    base_rejected = torch.tensor([2.0], requires_grad=True)
    chosen_reward, rejected_reward = implicit_rewards(
        0.5, preferred, rejected, base_preferred, base_rejected
    )
    loss = calibration_loss(chosen_reward, rejected_reward).sum()
    loss.backward()
    assert torch.allclose(chosen_reward, torch.tensor([0.5]))
    assert torch.allclose(rejected_reward, torch.tensor([-0.5]))
    assert base_preferred.grad is None
    assert base_rejected.grad is None


def test_calibration_is_zero_at_locked_targets():
    value = calibration_loss(torch.tensor([0.5]), torch.tensor([-0.5]))
    assert torch.equal(value, torch.zeros(1))

