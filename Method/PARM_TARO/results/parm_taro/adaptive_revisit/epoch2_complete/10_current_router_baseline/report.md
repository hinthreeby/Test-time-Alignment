# Epoch-2 router baseline and confidence audit

TRAIN/DEV only; the sealed holdout was not opened.

## Experiment A

- Static Epoch-2 PARM: MIP `0.5877938974`, HV `0.3733274039`.
- Retrained historical R1 router: MIP `0.5438917402`, HV `0.3229246163`.
- Router minus static: MIP `-0.0439021573`, HV `-0.0504027877`.
- Prompt-bootstrap MIP/HV CI95: `[-0.08639883365706233, -0.008283742828975564]` / `[-0.10567348247514433, 0.005442691112487288]`.
- Static/router latency per token: `0.063073` / `0.065717` seconds.

This is the Epoch-2 DEV result, not the historical Epoch-1 result. The one-step oracle is not treated as deployable.

## Experiment B

- States with a non-static same-token candidate: `2497`.
- Maximum absolute confidence change per state, median/P95/max: `0.032972` / `0.167226` / `0.509659`.
- Maximum JS per state, median/P95/max: `0.008336` / `0.083015` / `0.213658`.
- Maximum TV per state, median/P95/max: `0.088817` / `0.306453` / `0.599781`.

The previous zero result compared static `w=0.5` with a utility-tied representative also selected as `w=0.5` in `2068` / `2068` rows. The new envelope evaluates every non-static weight preserving the static token.
