# Current Group-Q + F4 router training audit

## Verdict

`ROUTER_PIPELINE_AUDIT_HAS_LEAKAGE`

The Group-Q fit itself is prompt-group isolated (60 TRAIN prompts) and does not load holdout rows. However, the overall pipeline is not clean: the upstream 2,500-state build materialized and Beaver-scored the sealed holdout, F4 was selected on the same DEV prompts later used for E2E reporting, and all router prompts originate from the PBLoRA validation pool.

## Provenance

- Source: PKU-SafeRLHF round0, 10,000 preference-pair rows / 5,929 unique prompts.
- PBLoRA optimizer data: 7698 filtered preference pairs (4621 unique prompt hashes) from the 8,000-row TRAIN split.
- PBLoRA eval data: 470 filtered preference pairs (275 unique prompt hashes) from the 500-row validation split.
- Router data: 100 unique prompts selected from that validation file; 60/20/20 TRAIN/DEV/holdout, five requested alphas and five sampled static positions, totaling 2,500 states.
- Router-vs-PBLoRA TRAIN overlap: zero prompt hashes. Router-vs-raw PBLoRA validation overlap: 100/100 prompt hashes.
- Canonical adapter SHA verified: `d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987`.

## Target audit (TRAIN only)

- 1 action group: 70.33%
- 2 groups: 16.07%
- 3 groups: 9.53%
- 4+ groups: 4.07%
- Same-token Q maximum range: 0; PASS at 1e-12.
- Tied-best groups: mean 1.0000, median 1.0, P90 1.0.

Q is the normalized Beaver sequence utility after taking the candidate greedy token once and then continuing with static `w=0.5`. Advantage is `Q(w)-Q(0.5)`. The final loss regresses absolute Q on one representative per token group; pairs with utility gap at most `1e-6` are omitted. The larger 0/.0025/.005/.01 tolerances are diagnostic only.

## F4 representation

- Action tensor: `[B,11,929]` = 17 shared scalar + 12 candidate scalar + 800 endpoint top-k context + 100 candidate top-k.
- Base/PARM hidden tensors: `[B,4096]`, final transformer layer, last prefix token, cached float16 then L2-normalized.
- Projections: action 929→128; Base 4096→128; PARM 4096→64; `(PARM−Base)` 4096→64; cosine adds 1 scalar.
- Head: 385→128→1, Tanh activations. Total parameters: 1,217,409.
- Feature z-score mean/std are fit only on the applicable TRAIN fold; the final model uses all 1,500 TRAIN states × 11 actions. Hidden vectors use separate per-vector L2 normalization.

## Training

- AdamW, LR 1e-3, weight decay 1e-4, no scheduler, batch size 128 states, seed 42.
- Loss: `MSE(Q) + 0.05 * pairwise_softplus`; no advantage-regression term despite advantages being reported diagnostically.
- No early stopping. Epoch candidates 40/80; 40 selected via 3-fold unique-TRAIN-prompt CV on mean selected true Q, then refit on all TRAIN states.
- F4 selection is not TRAIN-CV-only: all F1–F5 models were compared on DEV, and the best DEV family was reused for final DEV E2E reporting.

## Leakage findings

1. **Sealed holdout was previously opened upstream:** all 500 prompt-alpha cases were generated into 2,500 states and all 27,500 counterfactual rollout rows were reward/cost scored. There are 500 holdout state rows. Group-Q does not fit on them, but the pipeline-level sealed-holdout claim is false.
2. **DEV selection/evaluation reuse:** F4 is selected by offline DEV action quality and then reported on the same DEV prompts in the E2E comparison.
3. **PBLoRA validation reuse:** all router prompts come from the PBLoRA validation file. There is no PBLoRA TRAIN overlap and no router TRAIN/DEV/holdout prompt overlap.

Exact sample IDs and prompt SHA256 values are recorded in `dataset_manifest.json` and `split_manifest.json`. This audit did not read holdout response text, Q values, scorer values, or hidden tensors.
