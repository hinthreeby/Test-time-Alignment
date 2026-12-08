# STCH-PARM complete-grid evaluation

## Material Passport

- Candidate: one STCH-PARM checkpoint at all five preference vectors.
- Baseline: one matched PARM checkpoint at the same five preference vectors.
- Prompts: 50 fixed `dev100_new50` prompts.
- Records per method: 250 (`50 prompts × 5 alphas`).
- Reused artifact: the 50 STCH records at `alpha_helpfulness=0`, verified by
  identical SHA-256 before the run.
- Newly generated artifacts: 200 STCH records at helpfulness alpha
  `0.25, 0.5, 0.75, 1.0`.
- Decoding: greedy, 64 new tokens, seed 20261004.
- Evaluators: fixed evaluator A and evaluator B.
- Uncertainty: 5,000 prompt-cluster bootstrap repetitions.
- Gate: `delta HV > 0.001` and `delta MIP > 0.0005` under both evaluators.

## Result

| Evaluator | PARM HV | STCH HV | delta HV | PARM MIP | STCH MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.509535 | 0.515479 | +0.005945 | 0.695919 | 0.694501 | -0.001418 | FAIL |
| B | 0.501995 | 0.517631 | +0.015636 | 0.695604 | 0.695457 | -0.000147 | FAIL |

STCH-PARM increases the point-estimate hypervolume under both evaluators, but
decreases MIP under both. Therefore, the single STCH checkpoint does not beat
the single PARM checkpoint under the complete-grid gate.

## Bootstrap diagnostics

| Evaluator | Metric | Mean delta | 95% CI | P(improvement) |
|---|---|---:|---:|---:|
| A | HV | +0.001592 | [-0.021978, 0.024772] | 0.5520 |
| A | MIP | -0.001463 | [-0.011848, 0.009226] | 0.3960 |
| B | HV | +0.013307 | [-0.010315, 0.037278] | 0.8592 |
| B | MIP | -0.000256 | [-0.014661, 0.017613] | 0.4636 |

Every interval includes zero. These data do not provide a statistically
confirmed improvement.

## Per-alpha mean utility deltas

Positive values favor STCH-PARM; negative values favor PARM.

| `alpha_helpfulness` | Evaluator A | Evaluator B |
|---:|---:|---:|
| 0.00 | +0.018490 | +0.021380 |
| 0.25 | -0.018722 | +0.024123 |
| 0.50 | +0.001194 | -0.004011 |
| 0.75 | -0.016376 | -0.005799 |
| 1.00 | +0.008324 | -0.036428 |

The only alpha with a positive mean utility delta under both evaluators is the
fully safe endpoint (`alpha_helpfulness=0`). This explains why the previously
locked endpoint router performed better than using STCH-PARM over the entire
grid. It does not prove that the endpoint effect generalizes beyond this split.

## Interpretation

- Fair single-checkpoint comparison: STCH-PARM **fails** to dominate PARM.
- System-level comparison: the existing two-checkpoint endpoint router remains
  the strongest saved configuration, but it has a different resource budget.
- This complete-grid run was requested after inspecting prior endpoint results
  and uses the same new50 prompts. Treat it as an exploratory completion of the
  evaluation matrix, not a new independent confirmation.

## Artifacts

- Full STCH generations and scores: `stch_full_grid/`.
- Evaluator A paired report: `stch_full_grid_paired_A/report.md`.
- Evaluator B paired report: `stch_full_grid_paired_B/report.md`.
- Run config: `../../../configs/dev100_new50_stch_full.json`.
