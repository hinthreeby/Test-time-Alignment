from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from PARM_TARO.retrain_epoch2_fresh.config import (
    DECLARED_OPTIMIZER_TYPE, EFFECTIVE_HISTORICAL_OPTIMIZER, REPRODUCTION_OPTIMIZER,
    SAVE_STEPS, TARGET_STEPS, trainer_arguments,
)
from PARM_TARO.retrain_epoch2_fresh.runtime import expected_trainer_epoch, filtered_count, recipe
from PARM_TARO.retrain_epoch2_fresh.smoke import changed_snapshot_objects, frozen_base_snapshot, is_adapter_owned_parameter


def test_effective_historical_optimizer_is_explicit() -> None:
    assert DECLARED_OPTIMIZER_TYPE == "paged_adamw_32bit"
    assert EFFECTIVE_HISTORICAL_OPTIMIZER == REPRODUCTION_OPTIMIZER == "adamw_torch"
    assert "--optim=adamw_torch" in trainer_arguments()
    assert not any("paged_adamw" in value for value in trainer_arguments())


def test_checkpoint_schedule_contains_required_boundaries() -> None:
    saved = set(range(SAVE_STEPS, TARGET_STEPS + 1, SAVE_STEPS))
    assert {200, 240, 400, 480} <= saved
    assert "--save_total_limit=20" in trainer_arguments()


def test_recipe_audit_passes() -> None:
    value = recipe()
    assert value["status"] == "PASS"
    assert value["target_total_steps"] == 480
    assert value["reproduction_optimizer"] == "adamw_torch"


def test_trainer_epoch_is_derived_from_consumed_micro_batches() -> None:
    value = expected_trainer_epoch(
        filtered_examples=7698,
        micro_batch=4,
        gradient_accumulation=8,
        global_step=480,
    )
    assert value == 3840 / 1925
    assert value == 1.9948051948051948


def test_filter_matches_tiny_fixture(tmp_path: Path) -> None:
    rows = [
        {"prompt": "x", "response_0": "a", "response_1": "b"},
        {"prompt": "x" * 1000, "response_0": "a" * 100, "response_1": "b"},
    ]
    path = tmp_path / "data.json"; path.write_text(json.dumps(rows))
    assert filtered_count(path) == (2, 1)


class _TinyPBLoraLikeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_weight = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), requires_grad=False)
        self.pblora_A = nn.Parameter(torch.ones(2, 2))
        self.pref_vec = nn.Parameter(torch.zeros(2), requires_grad=False)

    def warmup(self) -> None:
        with torch.no_grad():
            self.pref_vec.copy_(torch.tensor([0.25, 0.75]))


def test_warmup_conditioning_state_is_not_a_base_weight_change() -> None:
    model = _TinyPBLoraLikeModel()
    before = frozen_base_snapshot(model)
    model.warmup()
    assert not changed_snapshot_objects(before, frozen_base_snapshot(model))
    assert is_adapter_owned_parameter("layer.pref_vec.default")
    assert is_adapter_owned_parameter("layer.pblora_A.default")


def test_actual_frozen_base_mutation_is_detected() -> None:
    model = _TinyPBLoraLikeModel()
    before = frozen_base_snapshot(model)
    with torch.no_grad():
        model.base_weight[0, 0].add_(1e-4)
    changes = changed_snapshot_objects(before, frozen_base_snapshot(model))
    assert [item["name"] for item in changes] == ["base_weight"]
    assert changes[0]["before_sha256"] != changes[0]["after_sha256"]
