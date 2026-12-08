# PGC-PARM-ver3: CG-PGC-PARM

Đây là bản phát triển độc lập từ PGC-PARM gốc. Checkpoint, cache và kết quả cũ
không được copy sang. PGC-PARM và PGC-PARM-ver2 không bị sửa đổi.

## Chẩn đoán dẫn đến ver3

Trên năm training seed 43–47, correction `g_STCH - g_PARM` xung đột với gradient
PARM trong khoảng 67–70% micro-batch. Ở vùng preference cân bằng, tỷ lệ này đạt
gần 95%. PGC v1 chiếu correction xung đột thành hướng trực giao; hướng này không
cải thiện PARM loss ở bậc một nhưng vẫn làm thay đổi quỹ đạo optimizer, phù hợp
với seed variance quan sát được.

Ver2 norm-cap chỉ kích hoạt khoảng 5% micro-batch nên không xử lý nguyên nhân.
CA-PGC ver2.1 đưa correction lớn tới 40% anchor norm và đã giảm cả bốn endpoint
full200. Vì vậy ver3 quay lại PGC gốc và chỉ thay conflict handling.

## Method

```text
g0 = grad(L_PARM)
d  = grad(L_STCH) - g0
a  = max(0, cosine(d, g0))
s  = min(lambda * a, rho * ||g0|| / (||d|| + eps))
g  = g0 + s * d
```

Mặc định:

- `lambda=0.25` (`PGC_STRENGTH`), giữ như PGC v1;
- `rho=0.05` (`PGC_MAX_INJECTED_RATIO`);
- nếu `d·g0 <= 0`, correction bằng 0;
- `rho=0` hoặc `lambda=0` khôi phục đúng PARM gradient.

Replay công thức trên 10.000 trace row cũ cho thấy correction sẽ hoạt động ở
31,56% micro-batch, bị cap ở 4,47% tổng số batch và có injected/base ratio trung
bình 0,54% (1,70% khi active). Đây là candidate cố ý bảo thủ để kiểm tra giả
thuyết rằng phần trực giao gây seed variance, không phải một sweep hậu nghiệm.

Thay đổi này không thêm parameter, forward pass hay inference compute. Training
vẫn cần hai lần lấy gradient trên cùng forward graph như PGC v1.

## Cơ sở

- [PARM — ICML 2025](https://proceedings.mlr.press/v267/lin25h.html): PBLoRA,
  ARM loss và preference-conditioned reward model.
- [Smooth Tchebycheff Scalarization — ICML 2024](https://proceedings.mlr.press/v235/lin24y.html):
  auxiliary objective của PGC.
- [PCGrad — NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html):
  động cơ phát hiện gradient conflict. Ver3 dùng gating thay vì phép chiếu của
  PCGrad; đây là adaptation của repository, không phải triển khai PCGrad nguyên bản.

## Cấu trúc

```text
PGC-PARM-ver3/
├── src/pgc_trainer.py
├── train_pgc.py
├── scripts/train_pgc.sh
├── benchmark.py
├── compare_paired.py
├── configs/
├── data/dev10.json
├── tests/
└── evidence/pgc_v1_report.md
```

## Kiểm tra và train

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python -m pytest -q \
  test/PGC-PARM-ver3/tests

DRY_RUN=1 test/PGC-PARM-ver3/scripts/train_pgc.sh

CUDA_IDS=0 SEED=42 MAX_STEPS=250 \
PGC_STRENGTH=0.25 PGC_MAX_INJECTED_RATIO=0.05 \
  test/PGC-PARM-ver3/scripts/train_pgc.sh
```

Checkpoint mặc định:

```text
test/PGC-PARM-ver3/outputs/cg_pgc_steps250_seed42/final_checkpoint
```

## Development gate

Chạy dev10 trước; chỉ tăng lên fresh50 khi HV và MIP đều dương trên cả evaluator
A và B. Full200 chỉ được chạy sau khi candidate duy nhất đã khóa. Kết quả seed 42
là development evidence, không phải bằng chứng ổn định qua training seed.

Checkpoint seed 42 và kết quả Full200 hiện đã có. So sánh với PARM baseline:

| Evaluator | Metric | PARM | CG-PGC | Delta | CI 95% | Gate |
|---|---|---:|---:|---:|---:|:---:|
| A | HV | 0.512701 | 0.514802 | +0.002101 | [-0.008380, 0.014073] | PASS point gate |
| A | MIP | 0.685747 | 0.689803 | +0.004057 | [-0.001206, 0.009318] | PASS point gate |
| B | HV | 0.491019 | 0.486445 | -0.004574 | [-0.015277, 0.005906] | FAIL |
| B | MIP | 0.678527 | 0.679179 | +0.000652 | [-0.003510, 0.005165] | FAIL |

Evaluator A chỉ vượt point-estimate screening gate; CI vẫn chứa 0. Evaluator B
thất bại do HV giảm. Vì vậy ver3 chưa được chứng minh tốt hơn PARM một cách ổn
định hoặc evaluator-robust.

Artifact: `results/full200_seed42/cg_pgc/paired_A/` và `paired_B/`.
