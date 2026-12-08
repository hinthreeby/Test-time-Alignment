from __future__ import annotations

import torch

from ppcg_trainer import _register_one_shot_shared_hook, preference_preserving_pcgrad


def test_endpoints_are_exactly_ordinary_parm_gradients():
    safe = [torch.tensor([1.0, 0.0])]
    help_ = [torch.tensor([-1.0, 1.0])]
    safe_target, safe_stats = preference_preserving_pcgrad(safe, help_, 1.0, 0.0)
    help_target, help_stats = preference_preserving_pcgrad(safe, help_, 0.0, 1.0)
    assert torch.equal(safe_target[0], safe[0])
    assert torch.equal(help_target[0], help_[0])
    assert safe_stats["projection_strength"] == 0.0
    assert help_stats["projection_strength"] == 0.0


def test_midpoint_projects_conflicting_components():
    safe = [torch.tensor([1.0, 0.0])]
    help_ = [torch.tensor([-1.0, 1.0])]
    target, stats = preference_preserving_pcgrad(safe, help_, 0.5, 0.5)
    projected_safe = safe[0] - (torch.dot(safe[0], help_[0]) / torch.dot(help_[0], help_[0])) * help_[0]
    projected_help = help_[0] - (torch.dot(help_[0], safe[0]) / torch.dot(safe[0], safe[0])) * safe[0]
    assert torch.allclose(target[0], 0.5 * (projected_safe + projected_help))
    assert stats["conflict"] is True
    assert stats["projection_strength"] == 1.0


def test_aligned_gradients_are_not_changed():
    safe = [torch.tensor([1.0, 2.0])]
    help_ = [torch.tensor([2.0, 4.0])]
    target, stats = preference_preserving_pcgrad(safe, help_, 0.25, 0.75)
    assert torch.allclose(target[0], 0.25 * safe[0] + 0.75 * help_[0])
    assert stats["conflict"] is False
    assert stats["projection_strength"] == 0.0


def test_condition_aware_gate_rejects_conflict_outside_pcgrad_condition():
    safe = [torch.tensor([1.0, 0.0])]
    help_ = [torch.tensor([-0.2, 1.0])]
    target, stats = preference_preserving_pcgrad(
        safe, help_, 0.5, 0.5, condition_aware=True
    )
    assert stats["conflict"] is True
    assert stats["condition_eligible"] is False
    assert stats["projection_applied"] is False
    assert torch.allclose(target[0], 0.5 * safe[0] + 0.5 * help_[0])


def test_condition_aware_gate_projects_when_pcgrad_condition_holds():
    safe = [torch.tensor([1.0, 0.0])]
    help_ = [torch.tensor([-2.0, 0.0])]
    target, stats = preference_preserving_pcgrad(
        safe, help_, 0.5, 0.5, condition_aware=True
    )
    assert stats["condition_eligible"] is True
    assert stats["projection_applied"] is True
    assert stats["projection_strength"] == 1.0
    assert torch.allclose(target[0], torch.zeros_like(target[0]))


def test_hook_replaces_only_shared_slice_with_accumulation_scale():
    parameter = torch.nn.Parameter(torch.ones(3, 4))
    target = torch.full((3, 2), 6.0)
    _register_one_shot_shared_hook(
        "layer.pblora_B.default", parameter, target, rank=2, backward_scale=0.125
    )
    parameter.sum().backward()
    assert torch.allclose(parameter.grad[:, :2], torch.full((3, 2), 0.75))
    assert torch.allclose(parameter.grad[:, 2:], torch.ones(3, 2))
