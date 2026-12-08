# Phase 18 — PARM Feature × Intervention Budget Confirmation

## Status

**CONFIRMATION_DATA_UNAVAILABLE**. Full training, generation, scoring, and confirmation analysis were not run.

Phase 17 used 91 unique prompts and 455 prompt–preference cases (91 × 5), not 455 unique prompts. The repository has no remaining independent development confirmation prompts: Phase-16 reserve prompts were allocated to router training (350), common validation (50), and consumed confirmation (83); FINAL_HOLDOUT contains 300 IDs/hashes and remains untouched.

To unlock this study, provide at least 80 newly sourced unique prompts in a frozen manifest that passes zero-overlap checks against Phase 17, Phase 16, PBLoRA train/validation, the existing test pool, and FINAL_HOLDOUT.

## Frozen design

- Architectures: R0_FULL_F4 and R2_NO_PARM.
- Budgets: k=16 and FULL only.
- Seeds: 42, 43, 44.
- Primary metric: MIP; secondary: HV.
- Paired bootstrap: unique prompt, at least 5,000 replicates, with HV recomputed in every replicate.
- FINAL_HOLDOUT untouched: **TRUE**.
