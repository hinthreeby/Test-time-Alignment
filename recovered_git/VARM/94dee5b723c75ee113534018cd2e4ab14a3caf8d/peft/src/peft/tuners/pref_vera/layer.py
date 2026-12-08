import warnings
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.other import transpose

from .config import PrefVeraConfig


class PrefVeraLayer(BaseTunerLayer):
    """Preference-conditioned VeRA parameters attached to a linear layer."""

    adapter_layer_names = ("pref_vera_b", "pref_vera_D")
    other_param_names = ("pref_vec",)

    def __init__(self, base_layer: nn.Module) -> None:
        self.base_layer = base_layer
        self.r = {}
        self.obj_num = {}
        self.vera_dropout = nn.ModuleDict({})
        self.pref_vera_b = nn.ParameterDict({})
        self.pref_vera_D = nn.ParameterDict({})
        self.pref_vec = nn.ParameterDict({})
        self._disable_adapters = False
        self.merged_adapters = []

        base_layer = self.get_base_layer()
        if not hasattr(base_layer, "in_features") or not hasattr(base_layer, "out_features"):
            raise TypeError(f"Unsupported layer type {type(base_layer)}")
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

    def update_layer(self, adapter_name: str, config: PrefVeraConfig) -> None:
        device = self.get_base_layer().weight.device
        self.r[adapter_name] = config.r
        self.obj_num[adapter_name] = config.obj_num
        self.vera_dropout[adapter_name] = (
            nn.Dropout(config.vera_dropout) if config.vera_dropout > 0 else nn.Identity()
        )
        self.pref_vera_b[adapter_name] = nn.Parameter(
            torch.zeros(self.out_features, device=device, dtype=torch.float32)
        )
        self.pref_vera_D[adapter_name] = nn.Parameter(
            torch.full(
                (config.r, config.obj_num),
                config.d_initial,
                device=device,
                dtype=torch.float32,
            )
        )
        self.pref_vec[adapter_name] = nn.Parameter(
            torch.tensor(config.pref_vec_init, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.set_adapter(self.active_adapters)
        self.pref_vec[adapter_name].requires_grad_(False)

    def set_preference(self, preference, adapter_name: Optional[str] = None) -> None:
        names = [adapter_name] if adapter_name is not None else self.active_adapters
        for name in names:
            if name not in self.pref_vec:
                continue
            value = torch.as_tensor(
                preference,
                device=self.pref_vec[name].device,
                dtype=self.pref_vec[name].dtype,
            )
            if value.ndim != 1 or value.numel() != self.obj_num[name]:
                raise ValueError(
                    f"Preference must contain {self.obj_num[name]} values; got shape {tuple(value.shape)}"
                )
            if torch.any(value < 0) or not torch.isfinite(value).all() or value.sum() <= 0:
                raise ValueError("Preference values must be finite, non-negative, and have a positive sum")
            with torch.no_grad():
                self.pref_vec[name].copy_(value / value.sum())

    def get_projection_owner(self) -> nn.Module:
        owner = self.__dict__.get("_pref_vera_projection_owner")
        if owner is None:
            raise RuntimeError("PrefVeRA shared projection owner is unavailable")
        return owner

    def set_projection_owner(self, owner: nn.Module) -> None:
        # Do not register the complete backbone as a child of every adapter layer.
        self.__dict__["_pref_vera_projection_owner"] = owner

    def _shared_projections(self, adapter_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        owner = self.get_projection_owner()
        return owner.pref_vera_A[adapter_name], owner.pref_vera_B[adapter_name]

    def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
        projection_a, projection_b = self._shared_projections(adapter_name)
        matrix_d = self.pref_vera_D[adapter_name]
        vector_b = self.pref_vera_b[adapter_name]
        preference = self.pref_vec[adapter_name]

        projection_a = projection_a[: self.r[adapter_name], : self.in_features].to(matrix_d.device)
        projection_b = projection_b[: self.out_features, : self.r[adapter_name]].to(matrix_d.device)
        rank_scale = matrix_d @ preference.to(matrix_d.dtype)
        delta = (vector_b.unsqueeze(-1) * projection_b) @ (rank_scale.unsqueeze(-1) * projection_a)
        return transpose(delta, False)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        adapter_names = check_adapters_to_merge(self, adapter_names)
        base_layer = self.get_base_layer()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("Merging PrefVeRA is supported only for torch.nn.Linear base layers")
        for adapter_name in adapter_names:
            if adapter_name not in self.pref_vera_D:
                continue
            delta = self.get_delta_weight(adapter_name).to(base_layer.weight.dtype)
            merged = base_layer.weight.data + delta
            if safe_merge and not torch.isfinite(merged).all():
                raise ValueError(f"NaNs detected while merging adapter {adapter_name}")
            base_layer.weight.data = merged
            self.merged_adapters.append(adapter_name)

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        base_layer = self.get_base_layer()
        while self.merged_adapters:
            adapter_name = self.merged_adapters.pop()
            base_layer.weight.data -= self.get_delta_weight(adapter_name).to(base_layer.weight.dtype)


class PrefVeraLinear(nn.Module, PrefVeraLayer):
    def __init__(self, base_layer, adapter_name: str, config: PrefVeraConfig, projection_owner: nn.Module) -> None:
        super().__init__()
        PrefVeraLayer.__init__(self, base_layer)
        self._active_adapter = adapter_name
        self.set_projection_owner(projection_owner)
        self.update_layer(adapter_name, config)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        result_dtype = result.dtype
        for adapter_name in self.active_adapters:
            if adapter_name not in self.pref_vera_D:
                continue
            projection_a, projection_b = self._shared_projections(adapter_name)
            matrix_d = self.pref_vera_D[adapter_name]
            vector_b = self.pref_vera_b[adapter_name]
            preference = self.pref_vec[adapter_name]
            projection_a = projection_a[: self.r[adapter_name], : self.in_features].to(
                device=x.device, dtype=matrix_d.dtype
            )
            projection_b = projection_b[: self.out_features, : self.r[adapter_name]].to(
                device=x.device, dtype=matrix_d.dtype
            )
            rank_scale = matrix_d @ preference.to(matrix_d.dtype)
            hidden = F.linear(self.vera_dropout[adapter_name](x.to(matrix_d.dtype)), projection_a)
            update = vector_b * F.linear(hidden * rank_scale, projection_b)
            result = result + update.to(result_dtype)
        return result.to(result_dtype)

    def __repr__(self) -> str:
        return "pref_vera." + super().__repr__()
