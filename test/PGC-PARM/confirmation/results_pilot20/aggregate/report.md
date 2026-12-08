# Confirmatory PGC-PARM report

Overall decision: **FAIL**

All four simultaneous lower bounds exceed locked practical minima and at least 4/5 seed deltas are positive.

| Evaluator | Metric | Mean delta | Simultaneous CI | Positive seeds | Threshold | Pass |
|---|---|---:|---:|---:|---:|---|
| A | HV | -0.002696 | [-0.029852, +0.027340] | 2/5 | 0.001000 | FAIL |
| A | MIP | -0.001342 | [-0.016671, +0.016502] | 2/5 | 0.000500 | FAIL |
| B | HV | +0.006077 | [-0.023419, +0.038173] | 3/5 | 0.001000 | FAIL |
| B | MIP | +0.002781 | [-0.019349, +0.017779] | 4/5 | 0.000500 | FAIL |

Bootstrap resamples training seeds and prompt IDs independently with replacement; every selected prompt retains its complete alpha grid and the same draws are used for PARM and PGC.
