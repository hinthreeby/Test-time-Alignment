# Phase 18 — PARM Feature × Intervention Budget Confirmation

> **EXPLORATORY ONLY:** these 91 prompts selected the Phase-18 hypothesis in Phase 17; results cannot be used as independent confirmation.

## Result

| Question | Answer |
|---|---|
| Stable direct-PARM contribution? | See D16 and DFULL CIs in `paired_bootstrap_ci.csv`; stability is evaluated per seed. |
| Contribution changes with k? | Primary interaction estimate -0.000388, 95% paired-prompt CI [-0.008691, 0.007986]. |
| HV interaction | 0.011089, 95% CI [-0.008410, 0.020306]. |
| Consistent across seeds? | Seed MIP interactions: 0.002626, -0.002106, -0.001685. |
| Verdict | **EXPLORATORY_INTERACTION_NOT_ESTABLISHED** |
| Adaptive feature/adaptive-k basis? | There is not yet enough confirmatory basis for adaptive feature selection or adaptive-k. |

Training-seed uncertainty is reported as three separate effects and their standard deviation. Prompt-sampling uncertainty is reported by a paired unique-prompt bootstrap; the three seeds are not treated as thousands of independent observations. HV is recomputed from alpha-level objective means in every bootstrap replicate.

## Scientific scope

This confirms or fails to confirm an architecture × intervention-budget interaction. Feature diagnostics may correlate with outcomes, but the study does not establish hidden-state drift or another causal mechanism. FULL helpfulness/harmlessness trade-offs are reported in `help_safety_tradeoff.csv`.

FINAL_HOLDOUT untouched: **TRUE**.

![Interaction plot](interaction_plot.png)
