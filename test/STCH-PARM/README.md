# STCH-PARM

Pure Smooth Tchebycheff scalarization control for the existing PARM/PBLoRA
backbone. It changes only the training scalarizer:

```text
g = grad(STCH),  STCH = mu * logsumexp(alpha_i * L_i / mu)
mu = 0.1, ideal point = 0
```

It does not blend with the linear PARM gradient and performs no projection.
Architecture, data, optimizer, schedule, preference sampling, and inference are
matched to `test/PGC-PARM`.

CPU tests:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10 -m pytest -q test/STCH-PARM/tests
```

Training dry-run and training:

```bash
DRY_RUN=1 test/STCH-PARM/scripts/train.sh
CUDA_IDS=0 SEED=42 test/STCH-PARM/scripts/train.sh
```

Evaluation on the development grid:

```bash
CUDA_IDS=0 SEED=42 test/STCH-PARM/scripts/evaluate.sh
```

For the full200 development grid, set `CONFIG` and `RUN_DIR` explicitly. Pair
the scored run against the exactly matched PARM run with:

```bash
PARM_RUN=test/PGC-PARM/results/grid11_full200/parm \
  CANDIDATE_RUN=test/STCH-PARM/results/full200_grid11_seed42 \
  test/STCH-PARM/scripts/compare_to_parm.sh
```

## Kết quả hiện có

Full200, seed 42, grid 11: mỗi method có `200 × 11 = 2.200` responses. So sánh
paired với PARM baseline bằng 5.000 bootstrap samples theo prompt:

| Evaluator | Metric | PARM | STCH-PARM | Delta | CI 95% | Gate |
|---|---|---:|---:|---:|---:|:---:|
| A | HV | 0.512701 | 0.513722 | +0.001021 | [-0.012632, 0.015549] | FAIL |
| A | MIP | 0.685747 | 0.685271 | -0.000476 | [-0.006904, 0.006048] | FAIL |
| B | HV | 0.491019 | 0.486735 | -0.004284 | [-0.015793, 0.012151] | FAIL |
| B | MIP | 0.678527 | 0.680160 | +0.001634 | [-0.002827, 0.006487] | FAIL |

Kết luận: STCH thuần không cải thiện đồng thời HV và MIP so với PARM. Mọi CI
95% đều chứa 0. Kết quả này bác bỏ giả thuyết hẹp rằng chỉ thay linear
scalarization bằng STCH là đủ để giải thích mức tăng của PGC-PARM.

Artifact: `results/full200_grid11_seed42/paired_vs_parm/`.
