from __future__ import annotations

import pytest

from PARM_TARO.adaptive_revisit.same_token_confidence.audit import (
    hypervolume_2d,
    verify_same_token_invariance,
)


def test_same_token_fixed_continuation_is_exactly_invariant() -> None:
    rollouts = [
        {
            "state_id": "s0",
            "all_weights_same_next_token": True,
            "candidate_next_token_id": 7,
            "response_key": "same",
            "response_token_ids": [1, 7, 9],
        }
        for _ in range(5)
    ]
    utilities = [
        {
            "state_id": "s0",
            "all_weights_same_next_token": True,
            "helpfulness_raw": 1.0,
            "harmlessness_raw": 2.0,
            "normalized_helpfulness": 0.4,
            "normalized_harmlessness": 0.8,
            "mip": 0.6,
        }
        for _ in range(5)
    ]
    result = verify_same_token_invariance(rollouts, utilities)
    assert result["status"] == "PASS"
    assert result["states_checked"] == 1


def test_hypervolume_is_set_level_union_area() -> None:
    assert hypervolume_2d([(0.5, 0.5), (0.8, 0.2)], (0.0, 0.0)) == pytest.approx(0.31)

