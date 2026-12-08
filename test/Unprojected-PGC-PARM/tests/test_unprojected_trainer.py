from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from unprojected_trainer import unprojected_correction  # noqa: E402


def test_unprojected_rule_exactly_matches_declared_formula():
    g0 = torch.tensor([1.0, 2.0])
    ga = torch.tensor([-1.0, 4.0])
    final, info = unprojected_correction([g0], [ga], strength=0.25)
    assert torch.allclose(final[0], g0 + 0.25 * (ga - g0))
    assert info["projection_enabled"] == 0.0
    assert info["projection_coefficient"] == 0.0


def test_conflicting_component_is_not_projected_away():
    g0 = torch.tensor([1.0, 0.0])
    ga = torch.tensor([0.0, 1.0])
    final, info = unprojected_correction([g0], [ga], strength=0.25)
    assert torch.allclose(final[0], torch.tensor([0.75, 0.25]))
    assert info["conflict"] == 1.0


def test_lambda_zero_is_parm_and_lambda_one_is_stch():
    g0, ga = torch.tensor([1.0, 2.0]), torch.tensor([-2.0, 3.0])
    at_zero, _ = unprojected_correction([g0], [ga], strength=0.0)
    at_one, _ = unprojected_correction([g0], [ga], strength=1.0)
    assert torch.equal(at_zero[0], g0)
    assert torch.equal(at_one[0], ga)


@pytest.mark.parametrize("strength", [-0.1, float("nan"), float("inf")])
def test_invalid_strength_rejected(strength):
    with pytest.raises(ValueError, match="finite and non-negative"):
        unprojected_correction([torch.ones(1)], [torch.ones(1)], strength=strength)

