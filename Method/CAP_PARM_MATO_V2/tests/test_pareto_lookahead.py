import pytest

from src.controllers.pareto_lookahead import LookaheadCandidate, pareto_safe_select


def candidate(alpha, objectives, utility):
    return LookaheadCandidate(tuple(alpha), tuple(objectives), utility, (1, 2))


def test_accepts_positive_pareto_safe_headroom():
    baseline = candidate([0.5, 0.5], [0.20, 0.20], 0.20)
    proposal = candidate([0.6, 0.4], [0.23, 0.21], 0.22)
    decision = pareto_safe_select(
        [baseline, proposal], [0.5, 0.5], utility_margin=0.01,
        objective_tolerance=0.01,
    )
    assert decision.selected == proposal
    assert decision.accepted_adaptation
    assert decision.utility_gain == pytest.approx(0.02)


def test_rejects_an_objective_regression_despite_utility_gain():
    baseline = candidate([0.8, 0.2], [0.20, 0.20], 0.20)
    proposal = candidate([0.9, 0.1], [0.30, 0.15], 0.27)
    decision = pareto_safe_select(
        [baseline, proposal], [0.8, 0.2], utility_margin=0.01,
        objective_tolerance=0.01,
    )
    assert decision.selected == baseline
    assert not decision.accepted_adaptation


def test_rejects_gain_below_margin():
    baseline = candidate([0.5, 0.5], [0.20, 0.20], 0.20)
    proposal = candidate([0.55, 0.45], [0.205, 0.205], 0.205)
    decision = pareto_safe_select(
        [baseline, proposal], [0.5, 0.5], utility_margin=0.01,
        objective_tolerance=0.01,
    )
    assert decision.selected == baseline
    assert decision.reason == "fallback_fixed_parm"


def test_rejects_negative_thresholds():
    baseline = candidate([0.5, 0.5], [0.20, 0.20], 0.20)
    with pytest.raises(ValueError):
        pareto_safe_select([baseline], [0.5, 0.5], utility_margin=-0.1)
