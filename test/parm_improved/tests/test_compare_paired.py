from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("compare_paired", ROOT / "eval" / "compare_paired.py")
compare = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(compare)


def grid(offset: float = 0.0):
    rows = []
    for prompt in ("a", "b", "c"):
        for alpha_help in (0.0, 0.5, 1.0):
            rows.append(
                {
                    "sample_id": prompt,
                    "alpha": (alpha_help, 1.0 - alpha_help),
                    "q": np.asarray([0.2 + 0.5 * alpha_help + offset, 0.7 - 0.4 * alpha_help + offset]),
                    "response": f"{prompt}-{alpha_help}-{offset}",
                }
            )
    return rows


def test_hypervolume_known_rectangles():
    points = np.asarray([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]])
    assert np.isclose(compare.hypervolume_2d(points), 0.37)


def test_exact_pairing_rejects_incomplete_grid():
    baseline, candidate = grid(), grid()
    candidate.pop()
    try:
        compare.validate_pairing(baseline, candidate)
    except ValueError as error:
        assert "not exactly paired" in str(error)
    else:
        raise AssertionError("incomplete candidate should fail")


def test_paired_prompt_bootstrap_detects_uniform_improvement():
    baseline, candidate = grid(), grid(0.05)
    prompts, _ = compare.validate_pairing(baseline, candidate)
    result = compare.paired_bootstrap(baseline, candidate, prompts, replicates=100, seed=7)
    assert result["hv"]["ci95_low"] > 0
    assert result["mip"]["ci95_low"] > 0
