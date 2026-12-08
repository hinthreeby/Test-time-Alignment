# Phase 19 — Guidance decision diagnostic

Run `run_study.py --help` for the CLI. `--phase all --resume` prepares the 91-prompt exploratory split, runs a ten-state GPU smoke sample, evaluates same-prefix KEEP/APPLY counterfactuals with static/adaptive continuation, scores them using the validated Beaver models, and writes Q diagnostics plus cached end-to-end Phase-18 baselines.

The source is the completed Phase-18 exploratory run. Its 18 trained router checkpoints and all Phase-17/18 source/results remain read-only. Phase-19 output is separate. Full-run decision states are at fixed generation position 16; responses ending earlier are omitted, and only complete prompt blocks across five preferences and three seeds are retained. The prepared split has 90 complete prompts and 1,350 decision states. The label `SELECTIVE_Q_GATE` is checked against F4_FULL at threshold zero, so no new end-to-end gate generations are claimed.

The output manifest records `EXPLORATORY_REUSE_PHASE17_DEVELOPMENT`; no independent confirmation data is available. `FINAL_HOLDOUT` remains IDs/hashes only. GPU work pauses when free memory falls below the configured guard and continues after it recovers; set `PHASE18_GPU_WAIT_TIMEOUT_SECONDS=0` for unlimited waiting.

Results appear under `results/parm_taro/adaptive_revisit/epoch2_complete/19_guidance_decision_diagnostic/`. Until the GPU phases finish, the presence of source code or a prepared manifest does not imply completed counterfactual evidence.
