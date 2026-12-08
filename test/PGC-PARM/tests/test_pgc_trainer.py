from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pgc_trainer import projected_correction


def test_nonconflicting_correction_is_retained():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([2.0, 1.0])]
    final, info = projected_correction(base, auxiliary, strength=0.25)
    assert torch.allclose(final[0], torch.tensor([1.25, 0.25]))
    assert info["conflict"] == 0.0


def test_conflicting_correction_is_projected_off_base():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([0.0, 1.0])]
    final, info = projected_correction(base, auxiliary, strength=0.25)
    assert torch.allclose(final[0], torch.tensor([1.0, 0.25]))
    assert info["conflict"] == 1.0
    assert info["final_dot_base"] > 0.0


def test_zero_strength_recovers_linear_parm_gradient():
    base = [torch.tensor([1.0, 2.0])]
    auxiliary = [torch.tensor([-2.0, 3.0])]
    final, _ = projected_correction(base, auxiliary, strength=0.0)
    assert torch.allclose(final[0], base[0])


def test_amplified_strength_is_supported():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([2.0, 1.0])]
    final, info = projected_correction(base, auxiliary, strength=2.0)
    assert torch.allclose(final[0], torch.tensor([3.0, 2.0]))
    assert info["strength"] == 2.0


@pytest.mark.parametrize("strength", [-0.1, float("nan"), float("inf")])
def test_invalid_strength_is_rejected(strength):
    with pytest.raises(ValueError, match="finite and non-negative"):
        projected_correction(
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([2.0, 1.0])],
            strength=strength,
        )
