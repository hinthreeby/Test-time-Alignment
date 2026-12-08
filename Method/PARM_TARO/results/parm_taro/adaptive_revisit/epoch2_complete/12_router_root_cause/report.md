# Router root-cause and small improvement study

The sealed holdout was not opened.

## Findings

1. Exact-weight classification is scientifically ambiguous: 69.25% of states have one causal token action and median tied-best weights is 11.
2. DEV token-group accuracy is 82.20% versus exact-w 70.40% (+11.80%).
3. F1 predicts positive held-out one-step advantage (+0.005765).
4. F3-F2 selected-Q change is -0.001316; F4-F3 is +0.003870. F4 is the best tested representation; F5 history changes it by -0.001543.
5. F5 history changes selected Q by -0.001543; history is not supported.
6. Offline Group-Q advantage is +0.005637; full-autoregressive MIP delta is -0.000014 (SEQUENTIAL_MISMATCH_NOT_ESTABLISHED).
7. Single-intervention MIP delta is +0.008787; P1-P3 MIP is +0.008801.
8. Group-Q verdict: **MIXED**.

## Same-DEV results

- Static: MIP 0.5877938974, HV 0.3733274039.
- Historical R1: MIP 0.5438917402, HV 0.3229246163.
- Group-Q: MIP 0.5877796181, HV 0.3735101933.
- Group-Q minus static: MIP -0.0000142793, HV +0.0001827894.

Best-supported root cause(s): H1 target ambiguity, H2 representation limitation.

## Explicit answers

1. **Exact-w is scientifically ill-posed as a unique class**, not merely difficult: 69.25% of states collapse all weights to one causal next-token action, and the median number of tied-best weights is 11.
2. Utility-aware/token-group accuracy is 82.20%, exceeding exact-w accuracy 70.40% by 11.80% on DEV.
3. **Yes, modestly offline.** F1 selects actions with held-out true advantage +0.005765; the chosen F4 Group-Q obtains +0.005637.
4. **Partly.** Base hidden state alone (F3-F2) changes selected Q by -0.001316, while adding the PARM hidden state and difference (F4-F3) improves it by +0.003870; F4 is best.
5. **No.** Short history changes selected Q by -0.001543 and is not retained.
6. There is an offline-to-online benefit gap (+0.005637 offline versus -0.000014 P3 MIP), but harmful sequential mismatch is **not established** because P3 HV changes by +0.000183 and its prompt-bootstrap intervals include zero.
7. Single intervention is better by point estimate: P1 exceeds P3 MIP by +0.008801; its improvement is not conclusive because its 95% bootstrap interval includes zero.
8. Grouping improves target validity and token-group accuracy. The combined Group-Q+F4 router improves over historical R1 (MIP +0.043888, HV +0.050586) but only matches static within uncertainty; this design does not isolate grouping as the sole causal change.
9. Same-DEV MIP/HV: Static 0.5877938974/0.3733274039; R1 0.5438917402/0.3229246163; Group-Q 0.5877796181/0.3735101933.
10. H1 target ambiguity is strongest; H2 representation limitation has moderate support. H3 harmful sequential mismatch is not established.
