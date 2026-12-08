from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "test" / "PARM" / "peft" / "src"))
sys.path.insert(0, str(ROOT / "test" / "parm_improved" / "src"))

from qpblora import install_qpblora_patch, interaction_feature, set_mix_scale


install_qpblora_patch()
from peft.tuners.pblora.layer import Linear


def layer() -> Linear:
    module = Linear(
        torch.nn.Linear(3, 2, bias=False),
        "default",
        r1=1,
        r2=2,
        obj_num=2,
        pref_vec_init=[0.5, 0.5],
        lora_alpha=2,
        lora_dropout=0.0,
    )
    with torch.no_grad():
        module.pblora_A["default"].fill_(0.2)
        module.pblora_B["default"].fill_(0.3)
        module.pblora_W1["default"].fill_(0.4)
        module.pblora_W2["default"].copy_(torch.arange(8).reshape(2, 4) / 10)
    return module


def set_preference(module: Linear, values: list[float]) -> None:
    with torch.no_grad():
        module.pref_vec["default"].copy_(torch.tensor(values))


def test_interaction_is_normalized_and_endpoint_preserving():
    assert interaction_feature(torch.tensor([1.0, 0.0])).item() == 0.0
    assert interaction_feature(torch.tensor([0.0, 2.0])).item() == 0.0
    assert interaction_feature(torch.tensor([3.0, 3.0])).item() == 1.0


def test_zero_initialization_is_exact_pb_lora_equivalent():
    module = layer()
    set_preference(module, [0.25, 0.75])
    actual = module._get_lora_matrices("default")
    A, B = module.pblora_A["default"], module.pblora_B["default"]
    W1, W2 = module.pblora_W1["default"], module.pblora_W2["default"]
    expected = B[:, :1] @ W1 @ A[:1] + B[:, 1:] @ ((torch.tensor([0.25, 0.75]) @ W2).view(2, 2)) @ A[1:]
    torch.testing.assert_close(actual, expected)


def test_mix_changes_middle_but_not_endpoints_and_receives_gradient():
    module = layer()
    with torch.no_grad():
        module.pblora_Wmix["default"].fill_(0.5)
    set_preference(module, [1.0, 0.0])
    endpoint_on = module._get_lora_matrices("default").clone()
    set_mix_scale(module, 0.0)
    endpoint_off = module._get_lora_matrices("default").clone()
    torch.testing.assert_close(endpoint_on, endpoint_off)

    set_preference(module, [0.5, 0.5])
    set_mix_scale(module, 1.0)
    middle_on = module._get_lora_matrices("default")
    set_mix_scale(module, 0.0)
    middle_off = module._get_lora_matrices("default")
    assert not torch.allclose(middle_on, middle_off)

    set_mix_scale(module, 1.0)
    module.zero_grad(set_to_none=True)
    module(torch.ones(2, 3)).sum().backward()
    gradient = module.pblora_Wmix["default"].grad
    assert gradient is not None and torch.count_nonzero(gradient) > 0


def test_state_dict_round_trip_contains_interaction_parameter():
    source = layer()
    with torch.no_grad():
        source.pblora_Wmix["default"].fill_(0.123)
    state = source.state_dict()
    assert any("pblora_Wmix" in key for key in state)
    target = layer()
    target.load_state_dict(state, strict=True)
    torch.testing.assert_close(
        target.pblora_Wmix["default"], source.pblora_Wmix["default"]
    )
