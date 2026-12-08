import math
import warnings

import torch
from torch import nn

from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer, check_target_module_exists
from peft.utils import TRANSFORMERS_MODELS_TO_PREF_VERA_TARGET_MODULES_MAPPING

from .config import PrefVeraConfig
from .layer import PrefVeraLayer, PrefVeraLinear


class PrefVeraModel(BaseTuner):
    """Inject preference-conditioned VeRA adapters into linear layers."""

    prefix = "pref_vera_"

    @staticmethod
    def _check_target_module_exists(pref_vera_config, key):
        return check_target_module_exists(pref_vera_config, key)

    @staticmethod
    def _dimensions(target):
        if isinstance(target, BaseTunerLayer):
            target = target.get_base_layer()
        if not hasattr(target, "in_features") or not hasattr(target, "out_features"):
            return None
        return target.in_features, target.out_features

    def _prepare_model(self, peft_config: PrefVeraConfig, model: nn.Module) -> None:
        dimensions = []
        for key, module in model.named_modules():
            if self._check_target_module_exists(peft_config, key):
                value = self._dimensions(module)
                if value is not None:
                    dimensions.append(value)
        if not dimensions:
            raise ValueError(f"No supported target modules found for {peft_config.target_modules}")

        max_in = max(value[0] for value in dimensions)
        max_out = max(value[1] for value in dimensions)
        if not hasattr(model, "pref_vera_A"):
            model.pref_vera_A = nn.ParameterDict({})
            model.pref_vera_B = nn.ParameterDict({})

        adapter_name = next(
            name for name, config in self.peft_config.items() if config is peft_config
        )
        if adapter_name in model.pref_vera_A:
            return
        device = next(model.parameters()).device
        generator = torch.Generator(device="cpu").manual_seed(peft_config.projection_prng_key)
        projection_a = torch.empty(peft_config.r, max_in, dtype=torch.float32)
        projection_b = torch.empty(max_out, peft_config.r, dtype=torch.float32)
        nn.init.kaiming_uniform_(projection_a, a=math.sqrt(5), generator=generator)
        nn.init.kaiming_uniform_(projection_b, a=math.sqrt(5), generator=generator)
        model.pref_vera_A[adapter_name] = nn.Parameter(projection_a.to(device), requires_grad=False)
        model.pref_vera_B[adapter_name] = nn.Parameter(projection_b.to(device), requires_grad=False)

    def _create_and_replace(
        self, pref_vera_config, adapter_name, target, target_name, parent, current_key
    ) -> None:
        if current_key is None:
            raise ValueError("Current key cannot be None")
        if isinstance(target, PrefVeraLinear):
            target.update_layer(adapter_name, pref_vera_config)
            return
        if self._dimensions(target) is None:
            raise TypeError(f"Target module {target} is not supported by PrefVeRA")
        new_module = PrefVeraLinear(target, adapter_name, pref_vera_config, self.model)
        if adapter_name != self.active_adapter:
            new_module.requires_grad_(False)
        setattr(parent, target_name, new_module)

    def _mark_only_adapters_as_trainable(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "pref_vera_b" in name or "pref_vera_D" in name

    @staticmethod
    def _prepare_adapter_config(peft_config, model_config):
        if peft_config.target_modules is None:
            model_type = model_config.get("model_type")
            if model_type not in TRANSFORMERS_MODELS_TO_PREF_VERA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = set(
                TRANSFORMERS_MODELS_TO_PREF_VERA_TARGET_MODULES_MAPPING[model_type]
            )
        return peft_config

    def _check_new_adapter_config(self, config: PrefVeraConfig) -> None:
        if config.bias != "none":
            raise ValueError("PrefVeRA supports only bias='none'")

    def set_preference(self, preference) -> None:
        for module in self.model.modules():
            if isinstance(module, PrefVeraLayer):
                module.set_preference(preference)

    def set_adapter(self, adapter_name: str | list[str]) -> None:
        for module in self.model.modules():
            if isinstance(module, PrefVeraLayer):
                if module.merged:
                    warnings.warn("Unmerging PrefVeRA before changing the active adapter")
                    module.unmerge()
                module.set_adapter(adapter_name)
                for preference in module.pref_vec.values():
                    preference.requires_grad_(False)
        self.active_adapter = adapter_name

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)
