# Phase 19 — Guidance decision diagnostic

Exploratory reuse of the 91 Phase-17 development prompts. No independent confirmation claim. FINAL_HOLDOUT untouched.

## Router architecture

The decoder resets its guidance choice at every token. KEEP selects the static token group at w=0.5 for the current step; APPLY selects the highest predicted-Q nonstatic next-token group. OFF is w=0 (Base-only). The router currently chooses argmax Q over groups, making SELECTIVE_Q_GATE with τ=0 exactly F4_FULL, not a new policy. See architecture_audit.md.

## Predicted Q versus same-prefix counterfactuals

Actionable states: 331 / 1350. Sign agreement: static continuation 0.577, adaptive continuation 0.511. False-positive rates: 0.205 and 0.187.

The branches share the prefix and first-step model; after the action their continuations are generated independently. This isolates the immediate action under each fixed continuation policy. The difference between static and adaptive continuation is measured, not assumed.

## End-to-end cached baselines

| Seed | Method | MIP | HV | ΔMIP | ΔHV |
|---:|---|---:|---:|---:|---:|
| 42 | STATIC_PARM | 0.61299 | 0.41558 | +0.00000 | +0.00000 |
| 42 | F4_K16 | 0.62637 | 0.43016 | +0.01338 | +0.01458 |
| 42 | F4_FULL | 0.62034 | 0.41099 | +0.00735 | -0.00459 |
| 42 | SELECTIVE_Q_GATE | 0.62034 | 0.41099 | +0.00735 | -0.00459 |
| 43 | STATIC_PARM | 0.61299 | 0.41558 | +0.00000 | +0.00000 |
| 43 | F4_K16 | 0.62452 | 0.41529 | +0.01153 | -0.00029 |
| 43 | F4_FULL | 0.62192 | 0.41581 | +0.00893 | +0.00022 |
| 43 | SELECTIVE_Q_GATE | 0.62192 | 0.41581 | +0.00893 | +0.00022 |
| 44 | STATIC_PARM | 0.61299 | 0.41558 | +0.00000 | +0.00000 |
| 44 | F4_K16 | 0.62205 | 0.42047 | +0.00906 | +0.00489 |
| 44 | F4_FULL | 0.61833 | 0.41056 | +0.00535 | -0.00502 |
| 44 | SELECTIVE_Q_GATE | 0.61833 | 0.41056 | +0.00535 | -0.00502 |

SELECTIVE_Q_GATE shares F4_FULL outcomes exactly because the policies are algebraically equivalent; it was not regenerated or presented as an improvement. Prompt bootstrap confidence intervals are in paired_bootstrap_ci.csv. Training-seed spread is reported separately in summary.json.

## Interpretation

The sampled exploratory data do not jointly show lower sign agreement and more false-positive APPLY predictions under adaptive continuation. The one-step mismatch hypothesis is not established by these diagnostics.

The fixed absolute step-16 sample does not cover every token, and the data were already used in development. A distinct gate would require a new decision rule and an untouched confirmation set. These diagnostics measure decision outcomes under two continuation policies; they do not identify hidden-state drift as a mechanism.

## Next experiment

Obtain an untouched confirmation prompt set and replicate the fixed Phase-19 decision diagnostic before changing the router.
