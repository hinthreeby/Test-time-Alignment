# Dữ liệu thiếu và blocker

- Các file lớn sau chưa được lưu ngoài Postmaster; đã có trong archive xác minh bytes. Không coi archive cục bộ là backup hoàn tất.

| File | Bytes | Trạng thái |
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

- 9.022 file tracked vắng khỏi working tree gốc. Không tự commit việc xóa; giữ dữ liệu cũ ở nhánh nền và lịch sử/bundle. Xem TRACKED_MISSING_FROM_WORKTREE.json. Những đường dẫn chỉ có trong 6 commit local cũ được giữ trong unpushed-commits.bundle.
- VARM final_checkpoint trong các cây orphan chỉ còn config; trained weights được bảo toàn tương đương qua 11 cache có cùng SHA-256, gồm projection A/B và b/D. Source PREF_VERA đã cứu nguyên bytes. Không có đầy đủ optimizer/scheduler/RNG cho VARM final này.
- Một số external path tham chiếu không tồn tại hoặc là đường dẫn lịch sử/placeholder; xem environment/external-paths.json (số đếm chính xác lấy trường exists). Không khẳng định mọi tham chiếu này từng là artifact đã train.
- Một số final adapter không có training state: dùng cho inference khi đủ base/dependency; không tuyên bố exact resume.
- Quota LFS không xác minh được (billing API 404, thiếu user scope). Không upload LFS và không phát sinh phí.
- GPU driver và toàn bộ process/job của host không quan sát đầy đủ từ namespace backup. Không job nào bị dừng.
- Môi trường effective bị user-site chen vào. Đã lưu lock isolated và hướng dẫn PYTHONNOUSERSITE=1. Original httpcore/h11 có conflict; lock khôi phục riêng chỉ đổi httpcore sang 1.0.9, pip check qua temporary overlay không còn broken requirements. Không sửa môi trường gốc.
- Chưa kiểm thử inference 7B, scoring bằng model hay resume training trên máy mới.
