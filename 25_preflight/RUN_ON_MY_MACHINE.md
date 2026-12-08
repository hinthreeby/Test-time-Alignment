# RUN_ON_MY_MACHINE.md — việc GPU của pre-flight

C3 (fusion) đã chạy xong: `evidence/C3_fusion_equivalence.json`.
E2 (độ dài tối đa 1.024 token) đang chạy nền trên máy này với 10 prompt × 3 α (đã giảm từ 20 vì ước lượng từ smoke vượt 2 giờ). Nếu muốn chạy tay hoặc chạy lại đầy đủ 20 prompt, dùng lệnh dưới (resumable, kết quả ghi vào `evidence/E2_generations.jsonl`, tóm tắt ở `evidence/E2_summary.json`).

```bash
cd /home/jupyter-iec2024se10/Test-time-Alignment/25_preflight/scripts
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 7000 --num-gpus 1 --stable-checks 2 --poll-seconds 60 --lock ../locks/gpu.lock --max-retries 5 --max-wait-hours 72"
# smoke (2 prompt x 1 alpha x 16 token), đo giây/token
$W --log ../logs/e2_smoke.watcher.log -- $PY e2_length.py --smoke
# chạy chính: 10 prompt (30 lượt) hoặc --prompts 20 (60 lượt)
$W --log ../logs/e2.watcher.log -- $PY e2_length.py --prompts 10
```
Ước lượng: 0,158 giây/token đo ở smoke (GPU dùng chung); cận trên 30 lượt × 1.024 token ≈ 1,35 giờ, 60 lượt ≈ 2,7 giờ. Thực tế thường ngắn hơn vì phản hồi kết thúc ở EOS.
