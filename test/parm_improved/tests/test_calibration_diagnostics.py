from __future__ import annotations

from parm_diagnostics import _summarize_endpoint_calibration


def test_endpoint_calibration_summary_tracks_translation_failure():
    rows = [
        {
            "objective": "help",
            "preferred_reward": -0.1,
            "rejected_reward": -0.4,
            "reward_margin": 0.3,
        },
        {
            "objective": "help",
            "preferred_reward": 0.2,
            "rejected_reward": -0.2,
            "reward_margin": 0.4,
        },
    ]
    summary = _summarize_endpoint_calibration(rows)["by_objective"]["help"]
    assert summary["ranking_accuracy"] == 1.0
    assert summary["preferred_nonpositive_rate"] == 0.5
    assert summary["both_negative_rate"] == 0.5
    assert abs(summary["mean_reward_margin"] - 0.35) < 1e-9

