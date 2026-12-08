# env_report.md — Kiểm tra môi trường (2026-11-15)

Thư mục đầu ra: `Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/20_sparse_guidance_diagnostic/` (cùng cấp `19_guidance_decision_diagnostic/`).

## Phần cứng / phần mềm
| Mục | Kết quả |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32.607 MiB, lúc kiểm tra dùng 10 MiB / trống 32.092 MiB, không có tiến trình khác (`nvidia-smi --query-compute-apps` rỗng) |
| `python3` hệ thống | 3.10.12, **không có torch/pandas/matplotlib** (chỉ numpy 2.2.6, scipy 1.15.3) |
| Python của mã người dùng | `/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10`: torch 2.7.1+cu128 (CUDA available = True), transformers 4.39.3, peft 0.10.0, pandas 2.2.2 → **dùng cho mọi job GPU** |
| Python cho phân tích CPU (Bước 1) | venv `20_.../.venv` (`--system-site-packages`) + pandas 2.3.3, matplotlib 3.10.9 |
| RAM / CPU / đĩa | 62 GB / 32 lõi / 303 GB trống |

## Đường dẫn (đã `ls` trên máy thực)
| Mục | Trạng thái |
|---|---|
| Thư mục kết quả stage 2–19 (`epoch2_complete/`) | CÓ (00…19) |
| Base LM = `models/tulu-2-7b` (theo `config.py`; không phải alpaca) | CÓ |
| `models/beaver-7b-v1.0-reward`, `-cost` | CÓ |
| PBLoRA adapter `results/parm_taro/recovery/reproduced/pblora_epoch2_fresh/final_checkpoint/adapter_model.safetensors` | CÓ, sha256 = `d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987` (khớp) |
| Dataset PKU-SafeRLHF đã chia (`dataset/parm_taro/{train,validation,test}.json`, `manifest.json`) | CÓ |
| `previously_touched_prompt_hashes.json` (`14_clean_protocol_reset/`) | CÓ, 200 hash (xem lưu ý rò rỉ ở PREREG §7) |
| Mã nguồn thật | **Nằm ở `Method/PARM_TARO/adaptive_revisit/epoch2_complete/`** (`core.py`, `generation.py`, `config.py`, …) và `19_guidance_decision_diagnostic/study.py`, `18_.../study.py`; `online.py` ở `Method/PARM_TARO/training/online.py` và `12_router_root_cause/online.py`. (CONTEXT ghi [CHƯA THẤY mã nguồn]; thực tế đã thấy.) |
| Checkpoint router | CÓ: `17_component_k_interaction/internal/full/models/R0_FULL_F4_fold{0,1,2}_seed{42,43,44}.pt` và `R6_ACTION_ONLY_*` (chưa mở, chưa kiểm tra nguồn gốc) |
| `historical_router.joblib` | tồn tại, **không mở** (quy tắc 4) |
| `gpu_watcher.py` | **KHÔNG tìm thấy** (không nằm trong `paper/`, `find /` rỗng) dù PROMPT nói đính kèm. Tôi viết lại bản tương đương theo đặc tả (flock, đợi VRAM ổn định, log, thử lại OOM) tại `20_.../gpu_watcher.py`; xin xác nhận/thay bằng bản gốc của bạn nếu cần. |

## Cơ chế chờ GPU của mã người dùng (đọc từ `watch_and_run.py`, `common.py`)
- `MIN_FREE_MIB` mặc định **15000**, `CHECK_INTERVAL` 15 s, `fcntl.flock` trên `watcher.lock`, `CUDA_VISIBLE_DEVICES=0`, `require_free_vram(min_free_mib)` kiểm tra trước khi nạp model.
- Không thấy biến `PHASE18_GPU_WAIT_TIMEOUT_SECONDS` trong `epoch2_complete/*.py` (có thể nằm ở `18_.../study.py`; chưa cần dùng).
- Ngưỡng `--min-free-mb` tạm = **15000** (của người dùng) cho đến khi smoke đo `max_memory_allocated` (ghi bổ sung ở đây sau Bước 2 smoke).

## Nhánh
**Nhánh A** (dữ liệu + GPU dùng được, môi trường conda có torch). Bước 0 & 1a chạy bằng venv CPU; job GPU (1b, Bước 2, 3) chạy bằng python conda qua watcher.

## Snapshot bất biến thư mục cũ
`logs/old_stage_snapshot_before.tsv` (207.969 file ngoài `20_*`, đường dẫn/kích thước/mtime), sha256 `156a61f00511d1e30e07be0638e40f32dbbb0fcaf24939f182312f4482b14918`. So sánh lại khi kết thúc từng giai đoạn.

## Bổ sung sau khi chạy (đo thực)
- Smoke + chạy thật: đỉnh `max_memory_allocated` mỗi tiến trình sinh = 4.330 MiB (`step2/memory_2a.json`); Step 1b 3.971 MiB. Chạy 4 shard song song (≈17,5–19,8 GB dùng thực) với `--min-free-mb 22000`.
- Tốc độ: 0,0685 s/token (1 tiến trình, smoke) so với ~0,213 s/token/shard khi 4 shard song song ⇒ tăng thông lượng chỉ ~1,3×. Không dùng số độ trễ để so sánh cấu hình.
- Thư mục stage cũ: `logs/old_stage_snapshot_{before,after}.tsv` giống hệt (`cmp` UNCHANGED).
