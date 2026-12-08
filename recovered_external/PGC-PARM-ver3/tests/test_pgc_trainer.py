from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pgc_trainer import conflict_gated_correction


def test_aligned_correction_is_cosine_weighted_and_capped():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([2.0, 1.0])]
    final, info = conflict_gated_correction(
        base, auxiliary, strength=0.25, max_injected_ratio=0.05
    )
    assert torch.linalg.vector_norm(final[0] - base[0]) == pytest.approx(0.05)
    assert info["conflict"] == 0.0
    assert info["injected_to_base_ratio"] == pytest.approx(0.05)
    assert info["capped"] == 1.0


def test_conflicting_correction_is_dropped():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([0.0, 1.0])]
    final, info = conflict_gated_correction(base, auxiliary, strength=0.25)
    assert torch.allclose(final[0], base[0])
    assert info["conflict"] == 1.0
    assert info["effective_strength"] == 0.0


def test_zero_strength_recovers_linear_parm_gradient():
    base = [torch.tensor([1.0, 2.0])]
    auxiliary = [torch.tensor([-2.0, 3.0])]
    final, _ = conflict_gated_correction(base, auxiliary, strength=0.0)
    assert torch.allclose(final[0], base[0])


def test_orthogonal_correction_is_dropped():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([1.0, 2.0])]
    final, info = conflict_gated_correction(base, auxiliary)
    assert torch.allclose(final[0], base[0])
    assert info["alignment"] == 0.0


def test_zero_cap_recovers_parm():
    base = [torch.tensor([1.0, 0.0])]
    auxiliary = [torch.tensor([2.0, 0.0])]
    final, info = conflict_gated_correction(base, auxiliary, max_injected_ratio=0.0)
    assert torch.allclose(final[0], base[0])
    assert info["injected_correction_norm"] == 0.0


def test_invalid_cap_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        conflict_gated_correction(
            [torch.tensor([1.0])],
            [torch.tensor([2.0])],
            max_injected_ratio=-0.1,
        )


def test_random_updates_respect_gate_and_norm_cap():
    generator = torch.Generator().manual_seed(7)
    for _ in range(100):
        base = [torch.randn(31, generator=generator)]
        auxiliary = [torch.randn(31, generator=generator)]
        final, info = conflict_gated_correction(
            base, auxiliary, strength=0.25, max_injected_ratio=0.05
        )
        injected = torch.linalg.vector_norm(final[0] - base[0])
        assert injected <= 0.05 * torch.linalg.vector_norm(base[0]) + 1e-6
        if info["conflict"] == 1.0:
            assert torch.allclose(final[0], base[0])
        assert info["final_dot_base"] >= torch.dot(base[0], base[0]).item() - 1e-5
