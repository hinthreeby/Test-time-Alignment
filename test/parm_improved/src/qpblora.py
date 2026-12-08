"""Quadratic preference-basis extension for PARM's PBLoRA.

The baseline PEFT fork remains untouched.  Calling :func:`install_qpblora_patch`
extends its PBLoraLayer at runtime with one trainable interaction matrix per
adapted layer:

    W2(alpha) = alpha @ W_objective + 4 alpha_0 alpha_1 W_mix.

The interaction is zero at both simplex endpoints, so endpoint behavior keeps
the same parameterization as PARM.  A zero-initialized W_mix also makes the
initial model exactly the ordinary PBLoRA model for every preference.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


_PATCHED = False
_DEFAULT_MIX_SCALE = 1.0


def interaction_feature(preference: torch.Tensor) -> torch.Tensor:
    """Return the endpoint-preserving quadratic feature for two objectives."""
    if preference.ndim != 1 or preference.numel() != 2:
        raise ValueError(
            "QPBLoRA currently requires a one-dimensional, two-objective preference vector"
        )
    total = preference.sum()
    if not torch.isfinite(preference).all() or torch.any(preference < 0) or total <= 0:
        raise ValueError("preference must be finite, non-negative, and have positive sum")
    normalized = preference / total
    return 4.0 * normalized[0] * normalized[1]


def install_qpblora_patch() -> None:
    """Patch the local PARM PEFT fork once in the current Python process."""
    global _PATCHED
    if _PATCHED:
        return

    from peft.tuners.pblora.layer import Linear, PBLoraLayer

    original_update_layer = PBLoraLayer.update_layer

    def update_layer(
        self,
        adapter_name,
        r1,
        r2,
        obj_num,
        pref_vec_init,
        lora_alpha,
        lora_dropout,
    ):
        if obj_num != 2:
            raise ValueError(f"QPBLoRA supports exactly two objectives; received {obj_num}")
        # ``original_update_layer`` ends by iterating every registered adapter
        # container, so the extension container must exist before that call.
        if not hasattr(self, "pblora_Wmix"):
            self.pblora_Wmix = nn.ParameterDict({})
        original_update_layer(
            self,
            adapter_name,
            r1,
            r2,
            obj_num,
            pref_vec_init,
            lora_alpha,
            lora_dropout,
        )
        reference = self.pblora_W2[adapter_name]
        self.pblora_Wmix[adapter_name] = nn.Parameter(
            torch.zeros(r2 * r2, device=reference.device, dtype=reference.dtype)
        )
        self.qp_mix_scale = getattr(self, "qp_mix_scale", _DEFAULT_MIX_SCALE)

    def get_lora_matrices(self, adapter, cast_to_fp32=False):
        pblora_A = self.pblora_A[adapter]
        pblora_B = self.pblora_B[adapter]
        pblora_W1 = self.pblora_W1[adapter]
        pblora_W2 = self.pblora_W2[adapter]
        pblora_Wmix = self.pblora_Wmix[adapter]
        preference = self.pref_vec[adapter].to(pblora_A.dtype)
        r1, r2 = self.r1[adapter], self.r2[adapter]

        original_dtype = pblora_A.dtype
        if cast_to_fp32:
            pblora_A = pblora_A.float()
            pblora_B = pblora_B.float()
            pblora_W1 = pblora_W1.float()
            pblora_W2 = pblora_W2.float()
            pblora_Wmix = pblora_Wmix.float()
            preference = preference.float()

        normalized = preference / preference.sum()
        linear = normalized @ pblora_W2
        interaction = interaction_feature(normalized) * pblora_Wmix
        weighted = (linear + float(self.qp_mix_scale) * interaction).view(r2, r2)
        delta = (
            pblora_B[:, :r1] @ pblora_W1 @ pblora_A[:r1, :]
            + pblora_B[:, r1:] @ weighted @ pblora_A[r1:, :]
        )
        return delta.to(original_dtype) if cast_to_fp32 else delta

    PBLoraLayer.update_layer = update_layer
    PBLoraLayer._get_lora_matrices = get_lora_matrices
    # The local fork overrides this helper on ``Linear`` rather than solely
    # inheriting it from ``PBLoraLayer``.
    Linear._get_lora_matrices = get_lora_matrices
    if "pblora_Wmix" not in PBLoraLayer.adapter_layer_names:
        PBLoraLayer.adapter_layer_names = (*PBLoraLayer.adapter_layer_names, "pblora_Wmix")
    PBLoraLayer.qpblora_enabled = True
    _PATCHED = True


def set_mix_scale(model: nn.Module, value: float) -> int:
    """Set the interaction ablation scale on every patched PBLoRA layer."""
    if not torch.isfinite(torch.tensor(value)):
        raise ValueError("mix scale must be finite")
    count = 0
    for module in model.modules():
        if hasattr(module, "pblora_Wmix"):
            module.qp_mix_scale = float(value)
            count += 1
    if count == 0:
        raise RuntimeError("No QPBLoRA layers were found")
    return count


def set_default_mix_scale(value: float) -> None:
    """Set the scale assigned to subsequently constructed QPBLoRA layers."""
    global _DEFAULT_MIX_SCALE
    if not torch.isfinite(torch.tensor(value)):
        raise ValueError("mix scale must be finite")
    _DEFAULT_MIX_SCALE = float(value)


def qpblora_parameters(model: nn.Module) -> Iterable[tuple[str, nn.Parameter]]:
    """Yield method-owned parameters for audits and parameter accounting."""
    for name, parameter in model.named_parameters():
        if "pblora_" in name:
            yield name, parameter
