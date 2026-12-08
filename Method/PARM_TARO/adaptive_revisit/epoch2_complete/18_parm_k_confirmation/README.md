# Phase 18 — PARM Feature × Intervention Budget Confirmation

This directory implements the preregistered R0_FULL_F4 versus R2_NO_PARM comparison at `k=16` and `FULL`, with training seeds 42/43/44 and paired unique-prompt bootstrap inference.

The repository currently has no independent unused development confirmation set. In default `--study-mode confirmation`, `prepare` records `CONFIRMATION_DATA_UNAVAILABLE` and `all` stops before GPU work. It never presents Phase-17 development, consumed Phase-16 confirmation, PBLoRA train/validation, or `FINAL_HOLDOUT` as confirmation.

`--study-mode exploratory` is an explicit non-confirmatory fallback. It reuses exactly the 91 Phase-17 development prompts with their original prompt-grouped folds, writes to a separate output directory, and marks all artifacts `EXPLORATORY_REUSE_PHASE17_DEVELOPMENT`. It cannot support an independent confirmation claim and still never accesses `FINAL_HOLDOUT`.

To unlock execution, freeze a new JSON manifest before generation. It must point to a new JSON-list source dataset and contain at least 80 unique prompt hashes. See the generated `results/.../18_parm_k_confirmation/confirmation_manifest.json` for the schema. The source dataset and manifest are SHA-verified, and every prompt is audited against all protected repository sets.

Phases are `prepare`, `train`, `generate`, `reward`, `cost`, `analyze`, `report`, or `all`. All expensive phases require a successful preflight and support `--resume` with integrity-checked checkpoints/caches.
