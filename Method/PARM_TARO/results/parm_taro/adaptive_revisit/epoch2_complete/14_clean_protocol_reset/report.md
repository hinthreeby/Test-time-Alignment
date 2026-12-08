# Clean protocol reset and intervention-density study

Old DEV and old holdout are retired as exploratory contaminated data. The future FINAL_HOLDOUT was reserved by ID/hash only and was not generated, state-built, scored, or used for decisions.

## Split reset

- Router development prompts: 91 (all untouched validation prompts available; target shortfall 109).
- CLEAN_CONFIRM_DEV: 100.
- FINAL_HOLDOUT: 300.
- Prompt overlap audit: PASS.

## Selection and confirmation

- Selected k: 5.
- Development CV delta MIP/HV: 0.016142874780295413 / 0.01644171182466303.
- Clean-confirm delta MIP/HV: 0.003757598262819295 / -0.006456119483256195.
- Clean-confirm MIP CI: [-0.009130674060044502, 0.017849442497880157].
- Clean-confirm HV CI: [-0.026114317950465357, 0.016700556025196576].
- Mean actual token changes/response: 0.854.
- Decision: **SPARSE_GAIN_MIXED**.
