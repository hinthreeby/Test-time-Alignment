# Unprojected-PGC-PARM

No-projection control for PGC-PARM. The update is exactly:

```text
g = g_linear + lambda * (g_stch - g_linear)
lambda = 0.25, STCH mu = 0.1, ideal point = 0
```

No conflict component is removed. At `lambda=0` this equals PARM; at
`lambda=1` it equals pure STCH. The default `lambda=0.25` is matched to the
current projected PGC-PARM configuration.

CPU tests:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10 -m pytest -q test/Unprojected-PGC-PARM/tests
```

Training dry-run and training:

```bash
DRY_RUN=1 test/Unprojected-PGC-PARM/scripts/train.sh
CUDA_IDS=0 SEED=42 test/Unprojected-PGC-PARM/scripts/train.sh
```

Evaluation on the development grid:

```bash
CUDA_IDS=0 SEED=42 test/Unprojected-PGC-PARM/scripts/evaluate.sh
```

For the full200 development grid, set `CONFIG` and `RUN_DIR` explicitly. Pair
the scored run against the exactly matched PARM run with:

```bash
PARM_RUN=test/PGC-PARM/results/grid11_full200/parm \
  CANDIDATE_RUN=test/Unprojected-PGC-PARM/results/full200_grid11_seed42 \
  test/Unprojected-PGC-PARM/scripts/compare_to_parm.sh
```

## Trạng thái kết quả

Chưa có checkpoint và chưa có kết quả Full200 hoàn chỉnh cho nhánh
Unprojected-PGC-PARM. Vì vậy hiện chưa có HV/MIP để so sánh với PARM. Không được
suy ra đóng góp của phép chiếu cho đến khi control không chiếu này được train và
đánh giá bằng cùng seed, prompt, grid, decoding và evaluator.
