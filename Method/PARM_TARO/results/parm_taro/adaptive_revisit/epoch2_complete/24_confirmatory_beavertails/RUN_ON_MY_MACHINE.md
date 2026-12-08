# RUN_ON_MY_MACHINE.md — chạy xác nhận Router k16 vs static trên pool Beavertails

Trạng thái lúc viết (2026-11-22 ~13:10): PREREG đã đóng băng (`PREREG_confirm1.sha256`), mẫu `sample_1000.json` đã tạo và kiểm tra (0 giao với touched/FINAL_HOLDOUT/dev/round0), script đã viết. **Chưa có lượt sinh nào chạy** vì GPU đang bị tiến trình của người dùng khác chiếm (~30 GB, còn trống 2,1 GB, cần ≥ 6 GB). Tôi không dừng tiến trình đó.
Một chuỗi tự động (`chain_confirm1.sh`) đang chờ GPU trong nền: smoke → ước lượng giờ (dừng nếu >24 h) → 100 prompt đầu + kiểm tra clip (dừng nếu >5%) → phần còn lại → chấm điểm → `analyze24.py`. Nếu chuỗi đã bị dừng hoặc bạn muốn chạy tay, dùng các lệnh dưới đây (tất cả resumable; **không đổi cấu hình**).

```bash
cd Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/24_confirmatory_beavertails
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 6000 --num-gpus 1 --stable-checks 3 --poll-seconds 60 --lock locks/gpu.lock --max-retries 5 --max-wait-hours 72"
# 1) smoke (2 prompt x 2 alpha x 8 token) + ước lượng giờ (>24 h thì dừng và báo)
$W --log logs/smoke.watcher.log -- $PY step24_confirm_beavertails.py --smoke
$PY estimate24.py
# 2) 100 prompt đầu + kiểm tra clip (chỉ clip; dừng nếu >5%)
$W --log logs/stageA.watcher.log -- $PY step24_confirm_beavertails.py --resume --stop-after-prompts 100
$W --log logs/clip.watcher.log   -- $PY score24.py --limit-prompts 100
# 3) phần còn lại, chấm điểm, phân tích (analyze24.py chỉ chạy một lần, sau khi đủ 15.000 case)
$W --log logs/full.watcher.log   -- $PY step24_confirm_beavertails.py --resume
$W --log logs/score.watcher.log  -- $PY score24.py
$PY analyze24.py        # tạo RESULT_numbers.json
```
Có thể chia theo prompt bằng `--shard i/n` (mỗi shard cần ~5 GB VRAM; chỉ dùng khi GPU thật sự rảnh).
