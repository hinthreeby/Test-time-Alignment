# Mixed-gain diagnosis

`CLEAN_CONFIRM_DEV_1` is now a **CONSUMED_DEVELOPMENT_DIAGNOSTIC**. This analysis is diagnostic only. The 300-prompt FINAL_HOLDOUT remains IDs/hashes only and untouched.

## Fixed-density generalization

- Best diagnostic fixed k (descriptive, not a post-hoc deployable selection): 12
- k=5 diagnostic delta MIP/HV: 0.003757598262819295 / -0.006456119483256195
- Best-k diagnostic delta MIP/HV: 0.0031260124976327797 / 6.58496207467385e-06
- CV-vs-diagnostic robust-score rank correlation: -0.35757575757575755
- k=5 HV mechanism: ENDPOINT_CONTRACTION

## One-step router quality

- alpha_help=0: static Q=0.7599997116327286, router Q=0.7595293043851853, oracle Q=0.7768818089962005, headroom=0.016882097363471904, recovered=-0.02786426576126458.
- alpha_help=1: static Q=0.5785600821077823, router Q=0.5757412700653076, oracle Q=0.5940614339113236, headroom=0.015501351803541286, recovered=-0.18184298235401228.

## Diagnosis

- Primary diagnosis: **K_SELECTION_MISMATCH**
- Exactly one next experiment: **fixed-k replication with the strongest cross-dataset diagnostic k on a newly reserved untouched confirmation set**

No PBLoRA or Group-Q retraining, F4 change, threshold tuning, or FINAL_HOLDOUT access occurred in this run.
