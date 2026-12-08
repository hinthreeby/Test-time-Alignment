# 250-state adaptive confidence audit

## Verdict

**SAME_TOKEN_CONFIDENCE_CHANGES_BUT_NOT_PREDICTIVE**

## Provenance

- Exact historical source: `/home/jupyter-iec2024se10/Test-time-Alignment/results/parm_taro/adaptive_parm/04_token_headroom` (Git source commit `9f8107893391cdcae1704c1588041fb0809259cd`)
- 10 unique prompts, 50 prompt-alpha cases, 250 states, 1,250 candidate rollouts
- Requested alphas (helpfulness, harmlessness): `[[1.0, 0.0], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0.0, 1.0]]`
- Candidate grid: `[0.0, 0.25, 0.5, 0.75, 1.0]`; stored fixed reference weight: `w=1.0`
- Canonical fusion: `z=(1-w) log(p_base) + w log(p_PARM)`
- Generation: greedy 64-token `w=1` reference; five relative state positions; one candidate token; common greedy `w=1` continuation to a 32-token horizon
- Epoch-1 adapter SHA recorded by generation: `c0ee843c467e8d58f50c20280c8efe25da27c4d462036769feda6966abd4db4e`; adapter currently available: `False`

The historical experiment's `w=1` means the pure PBLoRA guide. It must not be confused with legacy `lambda=1`, which maps to `w=0.5`.

## Action effect versus state information

- SAME-TOKEN: **186/250 (74.4%)**
- TOKEN-CHANGING: **64/250 (25.6%)**
- The explicit invariance test passed for all 186 same-token states: identical candidate token plus common continuation produced identical responses, Beaver scores, normalized objectives, and MIP.
- Therefore same-token states have zero immediate one-step sequence effect in this stored design. This does not prove that their state information is useless.

## Distribution evidence and missing identifiability

The state files did not serialize full base/guide vocabulary log-probabilities. They contain endpoint summaries and the five chosen token IDs only. The recorded Epoch-1 adapter is no longer present. Exact per-weight p1/p2, margin, entropy, shared-token log probability, top-k rank stability, and KL/JS from fixed PARM cannot be recomputed without silently recreating the experiment. Requested fields remain blank in `state_metrics.csv` and are marked `NOT_IDENTIFIABLE`.

Because `w=0` and `w=1` are members of the candidate grid, the absolute endpoint difference is a rigorous lower bound on the full-grid range. Among same-token states, the mean/median/maximum confidence-range lower bounds are `0.052854` / `0.040427` / `0.256366`. These are not mislabeled as the exact full-grid ranges.

## Future actionability

- Primary target: any later sampled state on the same fixed trajectory becomes token-changing (or has positive one-step oracle gain).
- All-state LOPO logistic ROC-AUC: `0.5870445344129555`; balanced accuracy: `0.537050668629616`
- Same-token-only LOPO logistic ROC-AUC: `0.493308842823406`; balanced accuracy: `0.4996064025190239`
- These diagnostics use endpoint summaries, not the unavailable across-w confidence ranges, and cannot by themselves validate the broader confidence hypothesis.

## Sequence-level comparison

No full autoregressive rollout of the historical learned adaptive policy exists. It would be scientifically invalid to invent one from isolated state predictions.

For the existing **position-0 one-step diagnostic only**, each selected first token is followed by the common fixed continuation and evaluated once per prompt-alpha case:

| Policy | MIP | set-level HV |
|---|---:|---:|
| Static stored w=1 | 0.566310 | 0.325772 |
| Existing learned one-step policy | 0.551539 | 0.315034 |
| One-step oracle | 0.628416 | 0.409995 |

Learned minus static: MIP `-0.014771`, HV `-0.010739`. Prompt-cluster bootstrap intervals are in `hv_mip_comparison.json`. These numbers are not a claim about a complete adaptive decoder.

## Answers

1. There are 186 same-token and 64 token-changing states.
2. Exact full-grid extrema cannot be recovered. The endpoint lower bound nevertheless shows nonzero confidence change: mean 0.052854, median 0.040427, maximum 0.256366.

3. Same-token states show endpoint distribution differences, but candidate-grid magnitude is not identifiable.
4. Endpoint-feature future-actionability diagnostics are reported with prompt-held-out CV; they do not replace missing confidence-range features.
5. “64 meaningful states” was too restrictive. They are the 64 states with immediate token-changing action effects, not necessarily the only informative states.
6. Full learned adaptive MIP is unavailable; only the existing one-step diagnostic is valid.
7. Full learned adaptive HV is unavailable; one-step set-level HV is reported correctly over five alpha-level points.
8. One-step differences are bootstrapped by the 10 unique prompts; the full adaptive question remains unanswered.

No router or other model was trained.
