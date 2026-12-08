from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dap_trainer import AnnealedPreferenceSchedule


METHOD_ROOT = Path(__file__).resolve().parents[1]


def test_schedule_is_deterministic_normalized_and_interior():
    schedule = AnnealedPreferenceSchedule(max_steps=250)
    first = [schedule.at(step) for step in range(250)]
    second = [schedule.at(step) for step in range(250)]
    assert first == second
    for harmlessness, helpfulness, exponent, base_ray in first:
        assert np.isclose(harmlessness + helpfulness, 1.0)
        assert 0.0 < harmlessness < 1.0
        assert 0.0 < helpfulness < 1.0
        assert 0.0 < exponent <= 1.0
        assert 0.0 < base_ray < 1.0


def test_schedule_moves_same_ray_from_centre_toward_edge():
    schedule = AnnealedPreferenceSchedule(max_steps=250)
    early_help = schedule.at(0)[1]      # base ray 0.05
    late_help = schedule.at(245)[1]     # same base ray 0.05
    assert abs(early_help - 0.5) < abs(late_help - 0.5)
    assert late_help < early_help < 0.5


def test_locked_dev_sets_are_nested_and_unique():
    root = METHOD_ROOT / "dev_sets" / "seed_20261004"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ids10 = manifest["prompt_ids"]["dev10"]
    ids50 = manifest["prompt_ids"]["dev50"]
    ids100 = manifest["prompt_ids"]["dev100"]
    assert ids10 == ids50[:10]
    assert ids50 == ids100[:50]
    assert len(set(ids100)) == 100
    assert manifest["nesting_checks"] == {
        "dev10_subset_dev50": True,
        "dev50_subset_dev100": True,
    }
