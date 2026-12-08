# PPCG-PARM focused audit and repair plan

## Material Passport

- Origin skill: `academic-research-suite`
- Workflows: deep research plus experiment planning
- Date: 2026-10-07
- Verification status: `ANALYZED` for the saved local artifacts and primary-source claims; no new training run was executed
- Version: `ppcg_pcgrad_audit_v1`
- Scope: one idea paper, one failed method, one bounded repair path

## Research question

Why did PPCG-PARM fail to improve PARM even though safe/help shared gradients frequently conflicted, and is there a paper-faithful, parameter-free restriction of PPCG worth testing before abandoning gradient surgery?

In scope:

- PCGrad as the single idea paper;
- PPCG-PARM versus matched PARM;
- saved checkpoints, trainer states, PPCG trace, and dev10 evaluator artifacts;
- a diagnostic and preregisterable repair plan.

Out of scope:

- combining PPCG with CAGrad, Cal-DPO, PaLoRA, or another paper mechanism;
- hyperparameter search;
- a new training run in this audit;
- claiming confirmation from the repeatedly reused dev10 set.

## Selected paper and source verification

The sole idea source is Yu et al., **“Gradient Surgery for Multi-Task Learning,” NeurIPS 2020**. The paper and metadata are available from the [official NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html), and the authors' implementation is in the [official PCGrad repository](https://github.com/tianheyu927/PCGrad). NeurIPS is the high-ranked venue requested for this focused iteration. PARM's [official ICML/PMLR paper](https://proceedings.mlr.press/v267/lin25h.html) is used only to define the target system, not as a second improvement recipe.

The relevant paper claims are narrower than “negative cosine implies PCGrad should help”:

1. Negative task-gradient cosine defines conflict, but the paper explicitly states that conflict alone is not necessarily harmful (Section 2.2).
2. The proposed harmful configuration is the **tragic triad**: conflict, sufficiently different gradient magnitudes, and high positive curvature (Sections 2.2 and 2.4).
3. Theorem 2 gives sufficient one-step conditions involving gradient angle, magnitude similarity, curvature, and learning rate; it is not a general guarantee for every conflicting update.
4. Algorithm 1 performs full projection of each conflicting task gradient and sums the projected gradients. It does not contain PARM's preference factor `4*alpha_safe*alpha_help` or a shared-slice-only restriction.

## Paper-to-code mapping

| Component | PCGrad paper | PPCG-PARM implementation | Consequence |
|---|---|---|---|
| Conflict trigger | Project when task gradients conflict; theoretical advantage is analyzed under stronger tragic-triad conditions | Any shared-gradient dot product below zero triggers intervention | Candidate selection and runtime intervention are broader than the paper's sufficient-benefit region |
| Projection | Full normal-plane projection | Projection multiplied by `c(alpha)=4*alpha_safe*alpha_help` | Full deconfliction occurs only at `alpha=.5`; elsewhere conflict is attenuated, not removed |
| Aggregation objective | Unweighted sum of task losses in the two-task analysis | Preference-weighted safe/help ARM loss | The paper's theorem does not directly cover the preference-conditioned objective |
| Parameter scope | Shared model parameters | PBLoRA shared `A1/B1/W1` slices only | This is a PARM-specific transfer, not paper-equivalent PCGrad |
| Evaluation target | Task learning performance | Generated-response HV/MIP after base-plus-ARM decoding | Lower local ARM interference need not improve downstream generation utility |

Implementation anchors: `src/ppcg_trainer.py:20-61` defines the modified projection, `src/ppcg_trainer.py:147-179` injects it into the shared slices, and `test/PARM/code/training/pref_arm_trainer.py:45-82` defines the underlying ARM pairwise loss.

## Saved-run evidence

### 1. The mechanism was active, not broken

- PPCG completed 250 optimizer steps and 2,000 traced microbatches.
- It projected 1,049/2,000 microbatches (`52.45%`).
- The final PPCG validation loss was `.703963`, compared with `.699779` for matched PARM.
- Final held-out pair accuracy was lower for PPCG on both objectives: safe `.5574` versus `.5766`, helpful `.4319` versus `.4340`.

Therefore the failure is not explained by an inactive hook, zero gradients, an incomplete run, or improved ARM optimization that merely failed to transfer. PPCG was active and finished, but it did not improve even the final held-out ARM objective.

### 2. Original candidate selection checked only one part of the paper's premise

The original PARM checkpoint diagnostic found shared-gradient conflict on 8/8 batches, with median cosine `-.510`. However, shared gradient norm ratios were only `1.006-1.962`. For the paper's magnitude-similarity term

```text
Phi(gs, gh) = 2 ||gs|| ||gh|| / (||gs||^2 + ||gh||^2),
```

none of the eight baseline diagnostic batches satisfied the paper's sufficient angle/magnitude condition `cos(gs,gh) <= -Phi(gs,gh)`. Curvature was not measured. This does not prove PCGrad cannot help—the condition is sufficient, not necessary—but it shows that the preregistered “negative cosine” gate was not paper-complete.

On the completed PPCG trajectory:

- only 84/1,049 conflicting microbatches (`8.0%`) satisfied `cos <= -Phi`;
- the conflicting-gradient norm-ratio median was `1.258`, p90 `1.736`, p95 `1.978`, maximum `3.623`;
- PPCG therefore modified 965 conflicting microbatches outside that sufficient angle/magnitude condition.

These are trajectory diagnostics, not causal attribution. They show scope mismatch between the intervention and the theorem; they do not establish that the other 965 projections caused the dev10 regression.

### 3. “Endpoint preserving” was only a per-update algebraic property

The factor `c(alpha)` is zero for a hypothetical endpoint training microbatch, but interior updates still alter the same shared parameters later used at both endpoints. Thus endpoint equality of the update rule does not imply endpoint equality of the trained function.

The dev10 result is consistent with this limitation: evaluator-B utility at helpfulness `1.0` fell by `.07530`. This is an observed association, not proof that shared drift alone caused the endpoint loss.

### 4. Endpoint repair alone cannot rescue the method

A diagnostic counterfactual retained PARM records at `alpha_help in {0,1}` and PPCG records at `.25/.5/.75`. It is not a realizable checkpoint, but it isolates whether the observed endpoint regressions alone explain failure.

| Evaluator | Counterfactual delta HV | Counterfactual delta MIP | Result |
|---|---:|---:|---|
| A | `-.008231` | `-.005301` | Still fails both metrics |
| B | `-.000037` | `+.003370` | MIP improves, HV remains slightly negative |

Therefore an endpoint anchor by itself is insufficient. A useful repair must also improve interior generation utility, especially under evaluator A.

### 5. PPCG remains the closest completed full-run candidate, but not a near-pass in a confirmatory sense

The original PPCG point deltas were:

| Evaluator | Delta HV | Delta MIP |
|---|---:|---:|
| A | `-.018882` | `-.009265` |
| B | `+.030634` | `-.011505` |

All paired confidence intervals crossed zero. The small dev10 set and repeated candidate selection make these screening observations uncertain and selection-conditioned.

## Root-cause assessment

### Most supported: mechanism-selection mismatch

PPCG was selected because conflict was frequent, but the source paper says conflict alone is not the harmful regime. Magnitude dominance was modest in the original eight-batch diagnostic, curvature was not measured, and the stronger angle/magnitude condition held on 0/8 baseline diagnostic batches. This is the clearest correctable research-design error.

### Supported: transfer changed the algorithm materially

The alpha-scaled partial projection and shared-slice-only application are defensible engineering choices, but they remove the direct link to Algorithm 1 and Theorem 2. Calling the candidate “PCGrad-inspired” is accurate; treating the paper's results as evidence that this specific rule should improve PARM is not.

### Supported: optimization-to-generation mismatch

PPCG slightly worsened validation ARM loss and pair accuracy, while response-level utility varied by evaluator and alpha. More broadly, the base-plus-ARM decoding path means the training loss is not the final HV/MIP target. This mismatch is real, but changing the loss in the same candidate would confound attribution and is outside this one-paper repair.

### Not established

- That gradient conflict is harmless in PARM.
- That projections outside `cos <= -Phi` caused the regressions.
- That endpoint drift is the dominant cause.
- That a condition-aware variant will beat PARM.
- That dev10 effects generalize beyond the ten prompts.

## Proposed repair: CA-PPCG

**CA-PPCG (Condition-Aware Preference-Preserving PCGrad)** is a minimal, parameter-free restriction of the existing method:

```text
Phi = 2 ||gs|| ||gh|| / (||gs||^2 + ||gh||^2)
eligible = cos(gs, gh) <= -Phi
c(alpha) = 4 alpha_safe alpha_help

if eligible:
    use the existing PPCG partial projection
else:
    use the ordinary PARM weighted gradient
```

This does not claim Theorem 2 applies directly: the theorem analyzes full PCGrad on an unweighted two-task sum, whereas CA-PPCG remains preference-weighted and partially projected. The theorem supplies a principled, parameter-free **screen**, not a transferred guarantee.

Why this repair is preferred over endpoint anchoring:

- it fixes the identified selection/intervention mismatch rather than masking one output symptom;
- it introduces no coefficient sweep, parameters, inference path, or new paper mechanism;
- it can be falsified cheaply before a full training run;
- endpoint anchoring alone already fails the counterfactual gate.

Why confidence is limited:

- the gate was inactive on all eight original baseline batches;
- it was active on only `4.2%` of all PPCG trajectory microbatches;
- a highly selective candidate may behave almost like PARM and therefore may have too little effect to win.

## Experiment plan

### Stage D0 — one-step replay diagnostic; mandatory before implementation freeze

- Reconstruct the matched PARM checkpoint and the original training/data path.
- Use 32 deterministic seed-42 batches, with zero persistent optimizer steps.
- For each batch, compute shared safe/help gradients and record cosine, norms, `Phi`, `cos <= -Phi`, and the existing PPCG strength.
- Temporarily evaluate three equal-step updates from the same parameter, Adam-moment, and scheduler state: ordinary PARM, existing PPCG, and CA-PPCG. Restore model and optimizer state after every probe.
- Measure immediate weighted ARM-loss change on the probe batch and on a separate fixed validation batch.
- Estimate directional curvature or, equivalently for this decision, record the realized error between first-order predicted and actual post-update loss. Do not invent a universal “high curvature” threshold absent from the paper.

CA-PPCG is eligible for a training candidate only if:

1. `cos <= -Phi` occurs on more than zero of the 32 fixed batches;
2. on those eligible batches, CA-PPCG has lower mean post-update validation loss than ordinary PARM at the identical step size;
3. the improvement is not obtained by worsening either objective on every eligible batch;
4. all gradients, losses, and temporary parameter restores pass finite/exact-restoration checks.

If any gate fails, close PPCG as an unsupported direction. Do not tune the gate or fall back to CAGrad in the same round.

### Stage D1 — implementation and smoke test, only if D0 passes

- Change only the projection eligibility predicate.
- Add trace fields: `magnitude_similarity_phi`, `condition_a`, pre/post objective directional derivatives, update cosine versus ordinary PARM, and update norm ratio.
- Unit tests must cover: aligned gradients unchanged; negative cosine that fails `cos <= -Phi` unchanged; eligible conflict projected; endpoints identical to ordinary PARM update; accumulation scaling unchanged.
- Run five optimizer steps and require a complete checkpoint, finite gradients/losses, and exact trace accounting.

### Stage T1 — one full matched run, only if D1 passes

- Seed 42, 250 optimizer steps, effective batch 32.
- Same model, PBLoRA rank, data, optimizer, scheduler, beta, Dirichlet sampler, and decoding as matched PARM.
- No coefficient sweep and no second repair candidate.
- Report wall time, peak memory, projection rate, condition rate, validation curve, pair accuracy, and response-generation latency.

### Evaluation

Because the original dev10 has already been reused across many candidates, create and lock a fresh round-specific dev10 from validation prompts that exclude all old dev100 IDs. Generate the matched PARM checkpoint and CA-PPCG on the identical prompt/alpha grid.

Primary screening gate remains unchanged:

- evaluator A: delta HV > 0 and delta MIP > 0;
- evaluator B: delta HV > 0 and delta MIP > 0.

Paired prompt bootstrap confidence intervals remain diagnostic at dev10. Failure of any point gate stops the method; no dev50, dev100, or test evaluation follows.

## Devil's-advocate check

### Verdict: REVISE BEFORE TRAINING

No critical issue blocks the D0 diagnostic. A full CA-PPCG training run is not yet justified.

Major challenges:

1. **Sufficient is not necessary.** Rare satisfaction of Theorem 2's condition does not prove other projections are harmful. CA-PPCG may discard useful updates.
2. **Trajectory confounding.** The 84/1,049 statistic comes from the PPCG trajectory; CA-PPCG would follow another trajectory.
3. **Objective mismatch remains.** A better one-step ARM loss may still fail generated HV/MIP, as prior experiments demonstrate.
4. **Low intervention rate.** The repair may collapse to PARM and be incapable of a practically meaningful gain.

Strongest counterargument: the evidence supports abandoning PPCG, not spending another 250-step budget on a weaker version. The mandatory D0 gate is therefore part of the method decision, not optional analysis.

## Decision

Do not train CA-PPCG yet. Implement the D0 diagnostic first. The focused PCGrad audit changes the working hypothesis from “frequent negative cosine justifies projection” to “projection is eligible only if a paper-consistent adverse geometry produces a measured one-step advantage on PARM.”

## AI-assistance disclosure

This audit, local artifact analysis, counterfactual calculation, and experiment-plan drafting were produced with an AI coding/research assistant. External claims were restricted to the official NeurIPS paper, the authors' official PCGrad repository, and the official PMLR record for PARM. No new model training or external upload was performed.
