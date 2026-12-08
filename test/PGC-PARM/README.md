# PGC-PARM

Thư mục tập trung cho **PGC-PARM (PARM-anchored Projected Gradient
Correction)**, được sao chép và tổ chức lại từ `test/parm_improved`. Dữ liệu và
kết quả gốc vẫn được giữ nguyên.

PGC-PARM dùng gradient PARM làm hướng neo và thêm hiệu chỉnh từ STCH. Thành
phần hiệu chỉnh xung đột với gradient PARM được chiếu bỏ trước khi cập nhật:

```text
g0     = grad(L_PARM)
ga     = grad(L_STCH)
d      = ga - g0
d_proj = d - (d.g0 / ||g0||^2) g0       nếu d.g0 < 0
g      = g0 + lambda * d_proj
```

Cấu hình đang được kiểm tra là `lambda=0.25`, STCH `mu=0.1`.

`lambda` chấp nhận mọi số hữu hạn không âm. Miền `0 <= lambda <= 1` là nội suy
giữa PARM và correction đầy đủ; `lambda > 1` khuếch đại correction và phải được
báo cáo như một amplified-correction ablation, không phải cấu hình mặc định.

## Cấu trúc

```text
test/PGC-PARM/
├── src/pgc_trainer.py          # PGC và STCH auxiliary objective
├── train_pgc.py                # entrypoint train PGC-PARM
├── benchmark.py                # prepare, generate và chấm điểm
├── compare_paired.py           # paired HV/MIP và prompt bootstrap
├── scripts/                    # script train development
├── configs/                    # cấu hình dev10/full200 grid 11
├── outputs/                    # checkpoint development seed 42
├── results/                    # kết quả development seed 42
└── confirmation/               # thí nghiệm xác nhận 5 seed mới
```

Kết quả confirmatory của hai method được tách riêng:

```text
confirmation/
├── checkpoints/
│   ├── parm_seed43/ ... parm_seed47/
│   └── pgc_seed43/  ... pgc_seed47/
└── results/
    ├── seed_43/
    │   ├── parm/
    │   └── pgc/
    └── seed_44/ ... seed_47/
```

## Kết quả thực nghiệm hiện có

### Full200 — seed 42

PGC-PARM `lambda=0.25` so với matched PARM trên 200 prompt x 11 preference
(2.200 responses cho mỗi method):

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Kết luận |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.512701 | 0.530048 | +0.017347 | [0.002496, 0.030341] | PASS |
| A | MIP | 0.685747 | 0.693100 | +0.007353 | [0.001327, 0.013492] | PASS |
| B | HV | 0.491019 | 0.497481 | +0.006462 | [-0.007222, 0.021642] | FAIL |
| B | MIP | 0.678527 | 0.675597 | -0.002930 | [-0.007028, 0.001435] | FAIL |

Evaluator A cho cải thiện có ý nghĩa ở cả hai metric. Evaluator B chưa xác nhận
được cải thiện và point estimate MIP giảm. Đây là **development evidence**, chưa
phải bằng chứng xác nhận độc lập vì method được lựa chọn trên seed 42.

### Pilot20 — seed 43

Kết quả trên 20 prompt x 11 preference (220 responses cho mỗi method), với
10.000 prompt-bootstrap replicates:

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Kết luận |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.524665 | 0.531954 | +0.007289 | [-0.028169, 0.041293] | FAIL |
| A | MIP | 0.691952 | 0.695828 | +0.003876 | [-0.015820, 0.024576] | FAIL |
| B | HV | 0.476999 | 0.470513 | -0.006486 | [-0.050401, 0.033272] | FAIL |
| B | MIP | 0.668924 | 0.656515 | -0.012409 | [-0.044192, 0.012666] | FAIL |

Seed 43 có cùng hướng với full200: evaluator A nghiêng về PGC-PARM còn evaluator
B nghiêng về PARM. Tất cả CI đều chứa 0 do pilot chỉ có 20 prompt, vì vậy kết
quả này chỉ dùng để kiểm tra pipeline và xu hướng, không phải bằng chứng
confirmatory. Báo cáo chi tiết nằm tại
`confirmation/results_pilot20/seed_43/paired_A/` và `paired_B/`.

Thí nghiệm `confirmation/` dùng các seed mới để kiểm tra khả năng lặp lại qua
training randomness; pilot20 vẫn phải được tổng hợp qua đủ seed trước khi diễn
giải xu hướng chung.

## Thiết kế confirmatory đã khóa

- Training seed: `43 44 45 46 47`.
- Mỗi seed train một cặp matched PARM và PGC-PARM.
- 500 prompt mới, không trùng full200 theo ID hoặc normalized text.
- Grid 11 preference: `{0.0, 0.1, ..., 1.0}`.
- Evaluator A và B đều bắt buộc.
- Tổng cộng `5 x 2 x 500 x 11 = 55,000` responses.
- Crossed seed-by-prompt bootstrap, 10.000 replicates.
- Seed 42 bị loại khỏi primary confirmatory analysis.

Xem decision rule đầy đủ trong `confirmation/PROTOCOL.md`.

## Hướng dẫn chạy confirmatory experiment

Chạy mọi lệnh từ repository root:

```bash
cd /home/jupyter-iec2024se10/Test-time-Alignment
```

Python mặc định là
`/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python`. Dùng `CUDA_IDS=0`
để chọn GPU 0. Nên chạy tuần tự trên một GPU để tránh hết VRAM.

### 1. Xác minh protocol

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/confirmation/scripts/freeze_protocol.py --verify
```

Chỉ tiếp tục nếu kết quả là `PASS` và không có hash mismatch.

### 2. Train riêng PARM đối chứng

```bash
for seed in 43 44 45 46 47; do
  CUDA_IDS=0 METHOD=parm SEED="$seed" \
    test/PGC-PARM/confirmation/scripts/train_one.sh
done 2>&1 | tee test/PGC-PARM/confirmation/train_parm.log
```

Đầu ra:

```text
test/PGC-PARM/confirmation/checkpoints/parm_seed<SEED>/final_checkpoint/
```

### 3. Train riêng PGC-PARM

```bash
for seed in 43 44 45 46 47; do
  CUDA_IDS=0 METHOD=pgc SEED="$seed" \
    test/PGC-PARM/confirmation/scripts/train_one.sh
done 2>&1 | tee test/PGC-PARM/confirmation/train_pgc.log
```

Đầu ra:

```text
test/PGC-PARM/confirmation/checkpoints/pgc_seed<SEED>/final_checkpoint/
```

Hoặc train cả hai method theo từng cặp seed:

```bash
CUDA_IDS=0 test/PGC-PARM/confirmation/scripts/train_all.sh \
  2>&1 | tee test/PGC-PARM/confirmation/train_all.log
```

`train_one.sh` từ chối ghi đè output directory không rỗng để tránh mất
checkpoint.

### 4. Kiểm tra tiến độ

```bash
find test/PGC-PARM/confirmation/checkpoints \
  -path "*/final_checkpoint/adapter_model.safetensors" -print

/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/confirmation/scripts/status.py
```

Cần đủ 10 checkpoint trước khi đánh giá.

### 5. Generate và đánh giá

```bash
CUDA_IDS=0 test/PGC-PARM/confirmation/scripts/evaluate_all.sh \
  2>&1 | tee test/PGC-PARM/confirmation/evaluate.log
```

Nếu có hai GPU, có thể đánh giá hai method song song trong hai terminal:

```bash
# Terminal 1: PARM trên GPU 0
CUDA_IDS=0 METHOD=parm \
  test/PGC-PARM/confirmation/scripts/evaluate_one.sh \
  2>&1 | tee test/PGC-PARM/confirmation/evaluate_parm.log
```

```bash
# Terminal 2: PGC-PARM trên GPU 1
CUDA_IDS=1 METHOD=pgc \
  test/PGC-PARM/confirmation/scripts/evaluate_one.sh \
  2>&1 | tee test/PGC-PARM/confirmation/evaluate_pgc.log
```

Không chạy hai terminal trên cùng một GPU vì có thể hết VRAM.

Kết quả từng seed nằm tại:

```text
test/PGC-PARM/confirmation/results/seed_<SEED>/parm/
test/PGC-PARM/confirmation/results/seed_<SEED>/pgc/
```

### 6. Phân tích thống kê

Chỉ chạy sau khi đủ cả 10 runs:

```bash
test/PGC-PARM/confirmation/scripts/analyze.sh \
  2>&1 | tee test/PGC-PARM/confirmation/analyze.log
```

Kết quả tổng hợp:

```text
test/PGC-PARM/confirmation/results/aggregate/report.md
test/PGC-PARM/confirmation/results/aggregate/summary.json
test/PGC-PARM/confirmation/results/aggregate/per_seed_metrics.csv
```

Xem báo cáo:

```bash
sed -n '1,240p' \
  test/PGC-PARM/confirmation/results/aggregate/report.md
```

Không xem từng seed để dừng sớm, đổi `lambda`, loại seed hoặc đổi prompt set.
Nếu protocol thất bại, thay đổi method là một vòng development mới và cần một
confirmatory set mới.

## Chạy nền

```bash
nohup env CUDA_IDS=0 \
  test/PGC-PARM/confirmation/scripts/train_all.sh \
  > test/PGC-PARM/confirmation/train_all.log 2>&1 &

tail -f test/PGC-PARM/confirmation/train_all.log
```

## Pilot nhanh với 20 prompt

Pilot này dùng cùng 5 cặp checkpoint và grid 11, nhưng chỉ lấy cố định 20 prompt
từ fresh500. Kết quả nằm riêng trong `confirmation/results_pilot20/` và chỉ có
giá trị kiểm tra pipeline/xu hướng, không phải bằng chứng confirmatory.

```bash
# Chạy PGC-PARM trước
CUDA_IDS=0 METHOD=pgc PROFILE=pilot20 \
  test/PGC-PARM/confirmation/scripts/evaluate_one.sh \
  2>&1 | tee test/PGC-PARM/confirmation/evaluate_pgc_pilot20.log

# Sau đó chạy PARM trên cùng GPU
CUDA_IDS=0 METHOD=parm PROFILE=pilot20 \
  test/PGC-PARM/confirmation/scripts/evaluate_one.sh \
  2>&1 | tee test/PGC-PARM/confirmation/evaluate_parm_pilot20.log
```

Phân tích pilot:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/confirmation/scripts/hierarchical_eval.py \
  --config test/PGC-PARM/confirmation/configs/pilot20_grid11.json \
  --output-dir test/PGC-PARM/confirmation/results_pilot20/aggregate
```

## Chạy lại full200 development

```bash
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python
CONFIG=test/PGC-PARM/configs/full200_grid11.json
RESULTS=test/PGC-PARM/results/grid11_full200_rerun

$PY test/PGC-PARM/benchmark.py all \
  --config "$CONFIG" \
  --adapter test/PGC-PARM/outputs/parm_steps250_seed42/final_checkpoint \
  --run-dir "$RESULTS/parm" --method parm --device cuda

$PY test/PGC-PARM/benchmark.py all \
  --config "$CONFIG" \
  --adapter test/PGC-PARM/outputs/pgc_steps250_seed42/final_checkpoint \
  --run-dir "$RESULTS/pgc_lam025" --method pgc --device cuda
```

## Train development PGC-PARM

```bash
CUDA_IDS=0 MAX_STEPS=250 PGC_STRENGTH=0.25 \
  test/PGC-PARM/scripts/train_pgc.sh
```

Chỉ kiểm tra command mà không train:

```bash
DRY_RUN=1 test/PGC-PARM/scripts/train_pgc.sh
```

## Provenance

Các kết quả lịch sử được sao chép nguyên byte. Vì vậy một số file như
`protocol.json`, `selection_manifest.json` và `summary.json` vẫn ghi đường dẫn
dưới `test/parm_improved`. Không sửa các trường này vì sẽ làm thay đổi checksum
và provenance. Run mới sẽ tự ghi đường dẫn dưới `test/PGC-PARM`.
