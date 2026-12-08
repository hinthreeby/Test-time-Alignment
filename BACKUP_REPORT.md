# Báo cáo backup nghiên cứu — 08/12/2026

**Trạng thái: PARTIAL.** Source và các batch Git hợp lệ đã được push/xác minh; 10 file lớn quan trọng vẫn cần tải archive ra khỏi Postmaster. Chưa có xác nhận archive đã được lưu ngoài máy chủ. Không xóa dữ liệu gốc, không đổi logic nghiên cứu, không chạy training hoặc GPU evaluation.

## Phạm vi

- Project thật: `/home/jupyter-iec2024se10/Test-time-Alignment`. Dung lượng trên đĩa ban đầu khoảng 96 GiB; logical bytes của 249,502 file ngoài `.git`: 100,847,341,831 byte.
- Hidden files, tracked/untracked/ignored, symlink, Git history, orphaned objects, custom libraries và cache HF ngoài project đã được kiểm kê. Cache ngoài project: 21 snapshot file, 26,958,452,335 byte, đều khớp public upstream đúng revision.
- File snapshot gốc được bảo toàn qua Git: 242,282; thêm 1,660 file từ Trash và orphaned VARM trees. Metadata sinh mới và các file lịch sử giữ từ remote được thống kê riêng bằng Git tree.
- Tổng bytes nội dung file của các batch dữ liệu: 28,965,227,741. Đây là logical bytes (có bản trùng); không phải số byte wire/network. Git tự deduplicate và compress blob.
- Batch dữ liệu: 132; push được kiểm tra `ls-remote`: 132. Nhánh source khẩn cấp có lịch sử commit riêng; xem SOURCE_BRANCH_BACKUP / RECOVERED_EXTERNAL_PROGRESS / GIT_RESCUE_PROGRESS. Metadata và báo cáo được commit/push bổ sung, SHA cuối nằm ở kết quả verification và HEAD của nhánh.

## Checkpoint và thực nghiệm

- 729 thư mục chứa tensor/weights đã phát hiện (gồm public models, adapters, router và training state; không đồng nhất với số model độc lập). Trong đó 713 có component đã lưu Git, 5 còn component PENDING_TRANSFER, 11 dùng public weights đã ghim revision; thêm 19 thư mục tensor được cứu.
- 691 thư mục gốc có dấu hiệu weights/config; 51 có optimizer/scheduler/RNG/trainer_state theo kiểm tra file-level. Đây không phải kiểm thử inference hoặc resume. Xem CHECKPOINT_INVENTORY.csv để đánh giá từng thư mục.
- 1,102 thư mục bằng chứng thực nghiệm, gồm baseline, ablation, failure, negative results, lambda sweep, multi-seed, preference grid, raw scores và evaluator A/B. Danh sách chi tiết: EXPERIMENT_INVENTORY.csv. Dữ liệu bổ sung: PGC-PARM-ver3, STCH checkpoint/smoke, seed_42 và peft_vera_reference.
- Methods/source đã giữ: CAP_PARM_MATO, CAP_PARM_MATO_V2, CD, CURA, GenARM, MOD, MultiSignal, PARM, PARM_TARO, RAD, Router_Apdative, args, VARM/PREF_VERA, PBLoRA, VeRA, STCH-PARM, PGC-PARM, Unprojected-PGC-PARM, QPBLoRA, DAP-PARM, SMR-PARM, PPCG-PARM, CA-PPCG, OSLN-PARM, Cal-ARM, PGC-PARM-ver3. Các cải tiến trong cùng thư mục có scripts/config/log riêng; không suy diễn rằng mọi ý tưởng trong README đều đã train.
- Đã cứu 1.046 Git object mồ côi, gồm custom PREF_VERA bị thiếu trong working tree. Ba cây VARM giữ riêng dưới recovered_git/VARM; không tự trộn phiên bản. 11 cached adapter VARM có cùng weights, chứa đủ projection A/B và b/D.

## File lớn và archive

40 file vượt 95 MiB. 30 public weight file được đối chiếu SHA-256 với upstream và revision cụ thể; lưu REDOWNLOADABLE_ASSETS.json. 10 file còn lại không bị bỏ qua: có trong archive nhưng vẫn PENDING_TRANSFER. Chi tiết đầy đủ, lý do từng file: LARGE_FILES.csv.

| File cần chuyển | Bytes | Phương án |
|---|---:|---|
| `dataset/GenARM/full-hh-rlhf/data/train-00000-of-00001-8349d0765e6718df.parquet` | 122508703 | archive; PENDING_TRANSFER |
| `models/helpfulness-deberta-v3-large/pytorch_model.bin` | 1740392185 | archive; PENDING_TRANSFER |
| `models/rad_rm_sentiment/pytorch_model.bin` | 510411525 | archive; PENDING_TRANSFER |
| `models/genarm-gpt2-small-sentiment/model.safetensors` | 248894512 | archive; PENDING_TRANSFER |
| `models/genarm-gpt2-small-hh/model.safetensors` | 248894512 | archive; PENDING_TRANSFER |
| `Method/CD/checkpoints/cd_q.pt` | 497807679 | archive; PENDING_TRANSFER |
| `Method/CD/checkpoints/cd_fudge.pt` | 497817839 | archive; PENDING_TRANSFER |
| `Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/16_router_data_scaling/02_state_cache/dev/action_distributions.jsonl` | 240121676 | archive; PENDING_TRANSFER |
| `Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/17_component_k_interaction/internal/full/generations.jsonl` | 429676447 | archive; PENDING_TRANSFER |
| `Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/17_component_k_interaction/internal/full/onpolicy_label_rollouts/rollouts.jsonl` | 433652581 | archive; PENDING_TRANSFER |

Archive chính: `/tmp/mord-backup-20261208/transfer/critical-project-snapshot.tar.gz`, 23,843,630,077 byte; 242,292 entries, không thiếu hoặc lệch checksum với manifest. SHA-256: `faf78ffd1cb128f4144fde07ad383a9826dd85a2618be275b201092c015c39c4`. External storage đã xác nhận: 0 byte. Không dùng LFS do chưa xác minh quota miễn phí. Không chia checkpoint để lách giới hạn Git.

## Git và lịch sử

- Repository duy nhất: https://github.com/hinthreeby/Test-time-Alignment.git. Public; người dùng đã xác nhận cho phép upload public trong phiên. Origin của project gốc giữ nguyên.
- Nhánh đầy đủ: `backup/20261208-postmaster`. Latest verified **data** commit: `1c0eb76bd71354a21a347b238ce0ec584e12fff6`. Commit metadata/báo cáo sau đó lấy bằng `git rev-parse HEAD` trên nhánh và git ls-remote. Báo cáo không thể nhúng SHA của chính commit chứa nó.
- Nhánh source khẩn cấp: `backup/20261208-source`, latest rescued source commit `f24c46d6025c6a66f94c5c9e0e0d2d0bd4f9fa3a`. Mọi source/recovered file cũng đã tích hợp vào nhánh đầy đủ.
- Nhánh backup bắt đầu từ remote main đã fetch, không merge/rebase/force push vào main. 6 local commit cũ được bảo toàn trong unpushed-commits.bundle; bundle toàn lịch sử ban đầu ở `/tmp/mord-backup-20261208/private/original-history.bundle`, không upload trực tiếp qua Git do kích thước. Pack cứu orphaned objects được lưu riêng trong metadata/history.
- Gitlink Method/MOD thiếu .gitmodules được flatten chỉ trong staging; source thật đã được giữ. Các thư viện custom trong Method/PARM/peft và test/PARM/peft không bị bỏ qua.
- Hai lần khớp mẫu secret trong working tree là false positive đã review (image filename desk-...jpg và RECORD hash). Không phát hiện credential thật trong phạm vi scan; không xuất giá trị environment secrets. Scan heuristic không chứng minh tuyệt đối mọi binary/format đều không có secret.

## Verification

- Từng batch: danh sách file chính xác, file dưới 95 MiB, scan metadata tensor/source, kiểm tra staged deletion, commit, push và đối chiếu SHA remote.
- Archive: kiểm tra tất cả 242,292 entries bằng SHA-256 so với audit snapshot, không mismatch/missing.
- HV/MIP full200 evaluator A/B: tính lại từ raw score, khớp point estimates đã lưu ở 200 prompt × 11 preference × 2 methods; không chạy generation/scoring hoặc bootstrap mới.
- Custom PREF_VERA: CPU model nhỏ forward/save/reload khớp logits; trained cache tensor hữu hạn và giữ projection A/B. Chưa thử model Alpaca 7B thực.
- Restore scripts: bash syntax/Python AST; smoke test từ chối archive sai SHA/path traversal, giữ file hiện có, phục hồi file mới và sửa symlink nội bộ.
- Clone độc lập và so sánh SHA snapshot sẽ được ghi trong FINAL_CLONE_VERIFICATION.json sau commit metadata. Xem bản cập nhật báo cáo cuối để biết kết quả thực tế.

## Lỗi và giới hạn

HTTP 500 khi push nhánh recovery đã được retry và xác minh thành công. Git LFS billing API 404/thiếu scope: không sử dụng quota chưa biết. Git pack mặc định muốn tạo temp trong `.git` gốc chỉ đọc: đã chuyển object directory sang /tmp và cứu thành công. Current effective Python bị user-site contamination; môi trường gốc giữ nguyên. File thiếu/đường dẫn cũ và giới hạn resume chi tiết trong MISSING_ARTIFACTS.md.

## Việc cần thực hiện trước khi mất account

1. Trên máy cá nhân chạy `rsync -avP --partial -e ssh jupyter-iec2024se10@postmaster:/tmp/mord-backup-20261208/transfer/ ./postmaster-backup/`. Thay postmaster bằng SSH endpoint/alias thực nếu hostname không phân giải từ máy cá nhân.
2. Chạy `sha256sum -c SHA256SUMS` trong thư mục đã tải; tải cả archive lịch sử/metadata bổ sung khi xuất hiện trong transfer. Chưa được xóa bản gốc.
3. Clone nhánh backup, tải public dependencies đúng revision, khôi phục archive bằng scripts/restore_artifacts.sh, chạy verify_backup.py và --all.
4. Theo RESTORE.md để chọn custom PEFT đúng method, tắt user-site, tạo environment và chuyển các đường dẫn cũ. Chỉ resume checkpoint đủ state qua launcher hỗ trợ resume; PARM entrypoint hiện gọi trainer.train() không truyền resume_from_checkpoint.

**PARTIAL — Chưa có xác nhận 10 file lớn quan trọng đã được lưu ngoài Postmaster và kiểm tra thành công.**
