# Round 7 experiment result: STCH-PARM

## Outcome

The strongest result is a predeclared two-checkpoint endpoint router: use the
STCH-PARM checkpoint only at `alpha_helpfulness=0` and the matched PARM
checkpoint at `0.25, 0.5, 0.75, 1.0`. On the independent 50-prompt validation
set, this router passed the locked point-estimate thresholds on both evaluator
families.

| Evaluator | PARM HV | Router HV | delta HV | PARM MIP | Router MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.509535 | 0.519568 | +0.010034 | 0.695919 | 0.699629 | +0.003710 | PASS |
| B | 0.501995 | 0.517631 | +0.015636 | 0.695604 | 0.699880 | +0.004276 | PASS |

The locked gate required `delta HV > 0.001` and `delta MIP > 0.0005` for both
evaluators. Bootstrap intervals were diagnostic rather than decisive and all
four 95% intervals include zero. Evaluator B's dominated-alpha rate also rose
from 0.6 to 0.8. The defensible claim is therefore a successful independent
screening result, not statistical confirmation.

## Material Passport

- Research question: can a focused, diagnosis-driven modification improve the
  PARM preference frontier instead of merely combining unrelated methods?
- Baseline: matched PARM, seed 42, 250 optimizer steps.
- Intervention: Smooth Tchebycheff scalarization (STCH), `mu=0.1`, zero ideal
  point, no objective normalization, with every other matched training setting
  retained.
- Source basis: Lin et al., *Smooth Tchebycheff Scalarization for
  Multi-Objective Optimization*, ICML 2024.
- Trained artifact: `outputs/stch_steps250_seed42/final_checkpoint`.
- Data ladder: dev10 exploration; fresh dev50/new40 router rejection; locked
  endpoint rule; independent dev100/new50 validation.
- Independent validation split:
  `dev_sets/seed_20261004/dev100_new50.json`, SHA-256
  `87df8767dc3a8bec0f376f800b0532de582eb62e3218bfd3db7b4074d0c4649f`.
- Evaluators: the repository's fixed evaluator A and B families.
- Decoding: greedy, 64 new tokens, five alpha values.
- Decision rule: point estimate; 5,000 prompt-cluster bootstrap repetitions
  retained as uncertainty diagnostics.

## Diagnosis and iteration record

1. The original PPCG diagnosis found gradient conflict frequently, but the
   sufficient PCGrad angle/norm condition was rare: 1 of 32 screened batches.
2. A condition-aware PPCG implementation was tested first. In a matched
   five-step check it produced worse safe and helpful validation losses than
   PARM, so the branch was falsified before expensive training.
3. STCH-PARM replaced only PARM's linear scalarization with a smooth maximum,
   focusing learning on the currently worse weighted objective. Unit and smoke
   tests passed, then one seed-42 250-step run was performed.
4. The STCH checkpoint alone passed evaluator A on dev10 but failed evaluator B
   MIP. A broad alpha router selected on dev10 also failed fresh dev50/new40,
   including a fully negative evaluator-B MIP interval, and was rejected.
5. A simpler safety-endpoint rule was selected on new40 and frozen before the
   independent new50 run. It passed all four locked point thresholds without
   post-result adjustment.

## Important interpretation

The validated candidate is a two-checkpoint inference policy, not evidence that
the standalone STCH checkpoint dominates PARM over the complete alpha grid.
The rule adds storage for a second adapter but no learned router. Repeated
development on nested splits makes the complete research sequence exploratory;
the final new50 check is independent of the endpoint rule selection but is too
small for narrow confidence intervals. A larger untouched test and multiple
training seeds are required before a publication-level superiority claim.

## Artifacts

- Training implementation: `src/stch_trainer.py`, `train_stch.py`.
- Training trace: `outputs/stch_steps250_seed42/stch_trace.jsonl` (2,000 finite rows).
- Locked endpoint protocol: `endpoint_router_protocol.json` and
  `configs/dev100_new50_endpoint_router.json`.
- Final evaluator reports:
  `dev100_new50/router_paired_A/report.md` and
  `dev100_new50/router_paired_B/report.md`.
- Rejected broad-router validation: `dev50/router_paired_A` and
  `dev50/router_paired_B`.

Research assistance disclosure: literature review, implementation, experiment
execution, and reporting used an AI coding/research assistant. Numeric claims
above are taken from saved repository artifacts; paper claims are attributed to
the official proceedings source.
