# PGC-PARM confirmatory experiment

Thư mục này kiểm tra liệu PGC-PARM `lambda=0.25` có vượt matched PARM sau khi
tính cả biến thiên do **training seed** và **prompt sampling** hay không.

## Trạng thái

**NOT RUN.** Protocol và fresh500 đã khóa; chưa có checkpoint seed 43-47 và
chưa có kết quả confirmatory. Kết quả seed42 hiện có được lưu riêng trong
`evidence/development_seed42.json` và không được tính vào quyết định chính.

## Thiết kế đã khóa

- Training seeds mới: `43, 44, 45, 46, 47`.
- Mỗi seed train một cặp matched `PARM` và `PGC`.
- PGC: `lambda=0.25`, STCH `mu=0.1`, 250 optimizer steps.
- Fresh500: 500 prompt chưa từng xuất hiện trong full200; hash
  `3fb54304aa94ba958576a4daee2966b376ad4c8e576632603600618300e090c3`.
- Grid helpfulness: `{0.0, 0.1, ..., 1.0}`; greedy, 64 new tokens.
- Evaluator A và B đều bắt buộc.
- 10.000 crossed seed-by-prompt bootstrap replicates.
- Simultaneous confidence `98.75%` cho bốn primary endpoints.
- PASS chỉ khi cả bốn lower bounds vượt `HV>0.001`, `MIP>0.0005` và ít
  nhất 4/5 seed point deltas dương.

Nguồn có 1.500 rows nhưng chỉ 883 prompt text duy nhất. Sau khi loại 200 prompt
full200 còn 683 prompt duy nhất; fresh500 được sample từ đúng population này.

## Cấu trúc

- `PROTOCOL.md`: giả thuyết, biến, confound và decision rule.
- `configs/confirmatory_grid11.json`: machine-readable locked protocol.
- `data/fresh500.json`: fixed confirmatory prompts.
- `data/fresh500_manifest.json`: source/exclusion hashes và selected IDs.
- `scripts/train_all.sh`: train 10 checkpoint tuần tự trên một GPU.
- `scripts/evaluate_all.sh`: generate và score 55.000 responses tuần tự.
- `scripts/analyze.sh`: hierarchical bootstrap và quyết định cuối.
- `scripts/status.py`: kiểm tra tiến độ mà không suy diễn file thiếu là kết quả.
- `evidence/`: bằng chứng development đã có; không phải confirmatory evidence.
- `results/`: chỉ nhận kết quả confirmatory sau khi thực sự chạy.

## Thứ tự chạy

Từ repository root:

```bash
# 1. Xác nhận protocol/hash trước khi chạy.
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/confirmation/scripts/freeze_protocol.py --verify
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/confirmation/scripts/status.py

# 2. Train 5 matched seed pairs, tuần tự để tránh OOM.
CUDA_IDS=0 test/PGC-PARM/confirmation/scripts/train_all.sh

# 3. Generate và score PARM/PGC trên fresh500.
CUDA_IDS=0 test/PGC-PARM/confirmation/scripts/evaluate_all.sh

# 4. Chỉ phân tích sau khi đủ cả 10 runs.
test/PGC-PARM/confirmation/scripts/analyze.sh
```

Kết quả cuối sẽ nằm tại:

```text
results/aggregate/report.md
results/aggregate/summary.json
results/aggregate/per_seed_metrics.csv
```

Không xem kết quả từng seed để dừng sớm, đổi lambda hoặc thay prompt set. Nếu
protocol fail, một revision mới phải dùng candidate và confirmatory set mới.
