# QPBLoRA 20-step development pilot

Status: **FAIL — do not advance this checkpoint/method to the held-out full benchmark.**

This is a deliberately small validation-split falsification, not a paper result. PARM and QPBLoRA were independently trained from the same Alpaca-7B base for 20 optimizer steps with seed 42, the same 1,000-example sanity training subset, rank 4+4, q/k/v targets, effective batch 32, NF4, and otherwise identical settings. Generation used the same 20 validation prompts, SHA-256 `5abf6ad25477048ed683dd99102adb180e5814fef4d017f15898c4cbc6b73bd6`, five alpha values, greedy decoding, and 64 new tokens.

| Evaluator | PARM HV | QPBLoRA HV | delta HV (95% paired prompt CI) | PARM MIP | QPBLoRA MIP | delta MIP (95% paired prompt CI) |
|---|---:|---:|---:|---:|---:|---:|
| A: Beaver reward/cost | 0.325839 | 0.325839 | 0.000000 [-0.000000, 0.000000] | 0.568781 | 0.568228 | -0.000552 [-0.001657, 0.000000] |
| B: DeBERTa/toxic-BERT | 0.319319 | 0.320446 | +0.001127 [0.000000, 0.004644] | 0.637532 | 0.637474 | -0.000058 [-0.000173, 0.000000] |

Intervals use 5,000 paired prompt-cluster bootstrap replicates; every sampled prompt retains all five alphas in both methods. The pass rule required the lower 95% bound to exceed zero for both delta HV and delta MIP on both evaluators. It failed on both evaluators.

Diagnostic signal was directionally interesting but insufficient: mean unique responses per prompt increased from 1.20 to 1.25 and the all-identical rate fell from 0.80 to 0.75. Evaluator-A helpfulness/harmlessness score ranges increased from 0.01528/0.00537 to 0.01786/0.00813. This did not improve MIP, so the hypothesized extra middle-alpha capacity did not yield better preference-matched utility at this budget.

Efficiency observations:

- QPBLoRA adds 1,536 fp32 adapter values: 6,297,600 vs 6,296,064 total adapter values.
- Checkpoint size is 25,251,408 vs 25,233,088 bytes (+18,320 bytes, +0.073%).
- QPBLoRA training took 163.5 seconds wall-clock including load/eval/save, with peak CUDA 6.67 GB allocated / 10.88 GB reserved. The PARM trainer reported 140.9 seconds for its train+eval loop, but lacks the identical outer wall-clock instrumentation, so this is descriptive only.
- Mean per-response generation latency was 3.797 seconds for QPBLoRA vs 3.067 seconds for PARM; mean response length was effectively equal (219.59 vs 219.48 characters). There was no warmup/repeated timing protocol, so do not interpret this as a definitive throughput estimate.

Primary artifacts are `paired_A/summary.json`, `paired_B/summary.json`, the two `report.md` files, and the hashed `protocol.json` / `scored_records_evaluator_*.jsonl` files under each method directory. The held-out `configs/full.json` protocol was not run because the dev gate failed.
