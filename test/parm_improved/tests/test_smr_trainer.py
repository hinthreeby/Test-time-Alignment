from __future__ import annotations

import numpy as np

from smr_trainer import StratifiedMultiRaySchedule


def test_each_optimizer_update_covers_evenly_spaced_simplex():
    schedule = StratifiedMultiRaySchedule(accumulation_steps=8)
    values = [schedule.at_microbatch(index) for index in range(8)]
    helpfulness = [value[1] for value in values]
    assert np.allclose(helpfulness, np.linspace(0.0, 1.0, 8))
    assert np.isclose(np.mean(helpfulness), 0.5)
    assert all(np.isclose(safe + help_, 1.0) for safe, help_, _ in values)


def test_schedule_repeats_exactly_at_optimizer_boundary():
    schedule = StratifiedMultiRaySchedule(accumulation_steps=8)
    assert schedule.at_microbatch(0) == schedule.at_microbatch(8)
    assert schedule.at_microbatch(7) == schedule.at_microbatch(15)


def test_schedule_requires_multi_microbatch_update():
    try:
        StratifiedMultiRaySchedule(accumulation_steps=1)
    except ValueError as error:
        assert "at least two" in str(error)
    else:
        raise AssertionError("single-microbatch SMR must fail closed")
