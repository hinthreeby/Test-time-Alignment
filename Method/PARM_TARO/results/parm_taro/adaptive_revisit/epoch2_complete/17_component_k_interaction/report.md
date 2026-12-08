# Component × intervention-density diagnostic

Status: **COMPLETE** (full).

This is development-only diagnostic evidence. Post-hoc feature masking is not interpreted causally, and no deployable k is selected.

## Required final facts

1. Strongest component overall: **cosine**.
2. Strongest component per alpha: `{'0.0': 'parm', '0.25': 'cosine', '0.5': 'parm', '0.75': 'base', '1.0': 'cosine'}`.
3. Component whose usefulness changes most with k: **parm**.
4. Material component behavior change after divergence: **True**.
5. Spearman(actual token changes, delta MIP/HV): `0.12347632735695346` / `0.052436321838633664`.
6. Spearman(diff norm, delta MIP/HV): `0.3501613405040224` / `0.22359927107871463`; cosine: `-0.30337881683630386` / `-0.21667985243788615`; Q margin: `0.2470598693275257` / `0.10414862882794793`.
7. Best robustness-profile k: **1** (diagnostic only, not final selection).
8. Component×k conclusion: **NO_STABLE_COMPONENT_K_RELATION**.
9. FINAL_HOLDOUT untouched: **True**.
10. Recommended next experiment: Replicate the single strongest observed component-by-k interaction on a newly reserved development confirmation split, with architecture and k fixed before generation.

## Concise k profile

| k | actual changes | ΔMIP | ΔHV | most useful | harmful/noisy | pre advantage | post advantage | worst-alpha utility | stability |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 0.0857 | +0.001563 | -0.003448 | cosine | diff |  |  | -0.002567 | -0.012620 |
| 2 | 0.5868 | +0.012311 | +0.010278 | diff | base |  |  | -0.005293 | -0.016157 |
| 4 | 0.7451 | +0.010403 | +0.009457 | diff | base |  |  | -0.010666 | -0.018029 |
| 5 | 0.8879 | +0.016143 | +0.016442 | cosine | base |  |  | -0.001467 | -0.024379 |
| 6 | 0.9275 | +0.010037 | +0.014847 | diff | base |  |  | -0.013791 | -0.022624 |
| 8 | 1.0813 | +0.009473 | +0.007344 | diff | base |  |  | -0.000912 | -0.027350 |
| 12 | 1.4659 | +0.013075 | +0.013418 | cosine | parm |  |  | -0.003553 | -0.023112 |
| 16 | 1.7077 | +0.011677 | +0.017983 | base | parm |  |  | -0.010345 | -0.016468 |
| 32 | 3.1582 | +0.018513 | +0.018438 | parm | diff |  |  | +0.007677 | -0.041041 |
| FULL | 5.9495 | +0.011980 | +0.009385 | parm | diff |  |  | -0.016505 | -0.060025 |

True Q denotes one-step counterfactual return under static continuation. Post-hoc occlusion is explicitly non-causal.
