# Router data-scaling study

FINAL_HOLDOUT remained IDs/hashes only and untouched.

- Router development total: 400 (350 nested-training universe + 50 common validation).
- FRESH_CONFIRM_DEV_2: 83 (83 is the maximum remaining after preserving the frozen 300-prompt FINAL_HOLDOUT).
- Selected training size: 150.
- Confirm2 delta MIP: 0.01277809323639778 CI [-0.0018761119617081322, 0.028038352909057124].
- Confirm2 delta HV: 0.0245616354503711 CI [-0.004046707741334716, 0.05020704770038784].
- Final interpretation: **ROUTER_NOT_DATA_LIMITED**.

Token states were never treated as independent samples; grouped CV and bootstrap use unique prompts.
