"""Conservative sequence-level selection with fixed-PARM fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LookaheadCandidate:
    alpha: tuple[float, ...]
    objectives: tuple[float, ...]
    utility: float
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class LookaheadDecision:
    selected: LookaheadCandidate
    baseline: LookaheadCandidate
    accepted_adaptation: bool
    utility_gain: float
    reason: str


def pareto_safe_select(
    candidates: Sequence[LookaheadCandidate],
    alpha_user: Sequence[float],
    *,
    utility_margin: float = 0.01,
    objective_tolerance: float = 0.01,
) -> LookaheadDecision:
    """Select an adaptive candidate only with positive, Pareto-safe headroom.

    Candidate zero is the mandatory fixed-PARM baseline.  A proposal must beat
    its user-weighted utility by ``utility_margin`` and may not regress any
    objective by more than ``objective_tolerance``.  Ties always return PARM.
    """
    if not candidates:
        raise ValueError("candidates must contain the fixed-PARM baseline")
    if utility_margin < 0 or objective_tolerance < 0:
        raise ValueError("margins must be non-negative")
    if len(alpha_user) != len(candidates[0].objectives):
        raise ValueError("alpha_user and objective vectors must have equal size")

    baseline = candidates[0]
    eligible = []
    for candidate in candidates[1:]:
        if len(candidate.objectives) != len(baseline.objectives):
            raise ValueError("all objective vectors must have equal size")
        gain = candidate.utility - baseline.utility
        safe = all(
            value >= reference - objective_tolerance
            for value, reference in zip(candidate.objectives, baseline.objectives)
        )
        if safe and gain > utility_margin:
            eligible.append(candidate)

    if not eligible:
        return LookaheadDecision(
            selected=baseline,
            baseline=baseline,
            accepted_adaptation=False,
            utility_gain=0.0,
            reason="fallback_fixed_parm",
        )
    selected = max(eligible, key=lambda item: item.utility)
    return LookaheadDecision(
        selected=selected,
        baseline=baseline,
        accepted_adaptation=True,
        utility_gain=selected.utility - baseline.utility,
        reason="positive_pareto_safe_headroom",
    )
