# DEVIATIONS.md — thay đổi thủ tục sau khi đóng băng PREREG (không đổi cấu hình hay tiêu chí)

1. 2026-11-22 ~16:25, theo yêu cầu người dùng (chạy song song cho nhanh). Lúc này chưa có điểm số hay so sánh nào được tính.
   - Smoke đã chạy xong; ước lượng 18,6 h ≤ 24 h (`ESTIMATE.json`), nên chuỗi gốc đã tự bắt đầu 100 prompt đầu.
   - Thêm tùy chọn `--skip-first-prompts` vào `step24_confirm_beavertails.py` (chỉ chọn prompt nào chạy; logic sinh không đổi).
   - Prompt 100–999 chạy ngay bằng 3 shard song song (`--shard i/3`), đồng thời với 100 prompt đầu, thay vì chờ kiểm tra clip giữa kỳ xong.
   - Kiểm tra clip trên 100 prompt đầu vẫn áp dụng: nếu > 5% thì dừng các shard và không phân tích.
   - Cấu hình (R0_FULL_F4 final_router, k=16, static, base-only, N=1000, 5 α, 64 token), tiêu chí quyết định và bootstrap không đổi.
   - Static và router của cùng một case luôn chạy trong cùng một tiến trình (cùng code, batch 1), nên so sánh paired không bị ảnh hưởng bởi việc chia shard.
   - Chuỗi gốc `chain_confirm1.sh` đã được dừng (tiến trình 100 prompt đầu của nó vẫn chạy); `chain_confirm1_parallel.sh` thay thế phần còn lại.
