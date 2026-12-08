from __future__ import annotations

import torch

from pa_stch_trainer import preference_anchored_stch, preference_gate


def test_gate_matches_preregistered_safety_power():
    assert torch.allclose(preference_gate(torch.tensor([1.0, 0.0])), torch.tensor(1.0))
    assert torch.allclose(preference_gate(torch.tensor([0.0, 1.0])), torch.tensor(0.0))
    assert torch.allclose(preference_gate(torch.tensor([0.5, 0.5]), power=2), torch.tensor(0.25))


def test_help_endpoint_is_exactly_linear_parm():
    losses = [torch.tensor(0.7), torch.tensor(0.9)]
    total, details = preference_anchored_stch(losses, torch.tensor([0.0, 1.0]))
    assert torch.allclose(total, details["linear"])


def test_scale_match_is_detached_and_gradients_are_finite():
    safe = torch.tensor(0.7, requires_grad=True)
    help_ = torch.tensor(0.9, requires_grad=True)
    total, details = preference_anchored_stch(
        [safe, help_], torch.tensor([0.75, 0.25]), power=1
    )
    assert not details["scale"].requires_grad
    assert torch.allclose(details["matched_stch"].detach(), details["linear"].detach())
    total.backward()
    assert torch.isfinite(safe.grad)
    assert torch.isfinite(help_.grad)
