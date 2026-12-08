# PREREG v2 — Phase 20c: thử H-E bằng `anti_gate` (đóng băng TRƯỚC khi chạy bất kỳ cấu hình nào dưới đây)

**Nguồn gốc (nói thẳng): các cấu hình này được chọn SAU KHI đã thấy kết quả 2a và Bước 1 (post-hoc về nguồn gốc).** Mọi kết quả trên dev (91 prompt, đã dùng ở Phase 17–19) là **EXPLORATORY**. Chỉ `CONFIRM_3` (chạy một lần) mới có thể cho nhãn xác nhận. `PREREG.md` (v1, sha256 trong `PREREG.sha256`) giữ nguyên, không sửa.

**H-E (suy luận từ dữ liệu, chưa kiểm tra):** tắt guidance (w=0) ở một số ít state — token đầu hoặc entropy cao — và giữ static (w=0,5) ở phần còn lại có thể cải thiện MIP so với static. Cơ sở: oracle chọn w=0 ở 236/432 state có gain, tập trung ở token đầu/entropy cao.

## Định nghĩa (giữ nguyên PREREG v1: `H_t` = entropy Base toàn từ vựng, `step2/tau_table.json` KHÔNG hiệu chuẩn lại; greedy, 64 token, 91 dev prompt × 5 α = 455 case; fusion `canonical_fused_logprobs`)
- `anti_entropy(r)`: bước có `H_t > τ_r` dùng **w=0**; bước còn lại **w=0,5**. r ∈ {0,1, 0,3}.
- `anti_position(m)`: m bước đầu dùng w=0, phần còn lại w=0,5. m ∈ {1, 6, 19}.
- `anti_random(r, seed)`: Bernoulli(r) mỗi bước dùng w=0, còn lại w=0,5; r ∈ {0,1, 0,3}; seed ∈ {1, 2, 3}. Khởi tạo RNG như Phase 20 (`default_rng([seed, prompt_hash[:8], α_index])`).
- `static_parm` chạy lại trong cùng job (paired; phải khớp với 2a: kiểm tra khớp chuỗi token từng case, báo số case lệch).
- Danh sách: static (1) + anti_entropy (2) + anti_position (3) + anti_random (2×3=6) = **12 lượt**, 11 cấu hình mới. Tổng cấu hình đã thử ở Phase 20 sau 20c = 14 (2a, gồm 2 mốc) + 11 = **25** (static đếm một lần). Ngoài danh sách = `POST_HOC`.

## Kiểm định và tiêu chí
- Họ kiểm định chính = 5 cấu hình không phải đối chứng (2 `anti_entropy` + 3 `anti_position`). Bonferroni: **CI 99%** (0,05/5), bootstrap 5.000 theo unique prompt, seed 20260101; CI 95% chỉ để mô tả.
- **A1_MET** nếu tồn tại cấu hình thỏa: (i) ΔMIP so với static > 0 với cận dưới CI99 > 0; (ii) ΔMIP > 0 ở cả 3 fold chia theo prompt (fold: `step2/folds.json`, tính ΔMIP trên prompt của từng fold); (iii) với `anti_entropy` và `anti_position(6/19)`: hơn trung bình 3 seed `anti_random` cùng nhóm tỉ lệ (r=0,1 cho `anti_entropy(0,1)` và `anti_position(6)`; r=0,3 cho `anti_entropy(0,3)` và `anti_position(19)`) với hiệu paired có CI99 loại 0 (cận dưới > 0). `anti_position(1)` (tỉ lệ ≈ 1,6%): chỉ cần (i) và (ii), vì không có đối chứng ngẫu nhiên có nghĩa.
- `GATE_INFERIOR` (nhãn cho Phase 20c): mọi cấu hình họ chính có cận trên CI99 của ΔMIP < 0. `A1_NOT_MET`: có kết quả đủ hẹp nhưng không thỏa A1 và không thỏa `GATE_INFERIOR`. `INCONCLUSIVE_CI_WIDE`: nếu có cấu hình có ước lượng điểm > 0 nhưng cận dưới CI99 ≤ 0 (không loại được 0) — nhãn này **có ưu tiên** khi A1 không đạt và có ≥1 cấu hình điểm > 0. Thứ tự gán: A1_MET > INCONCLUSIVE_CI_WIDE > GATE_INFERIOR > A1_NOT_MET. `NOT_RUN` nếu chưa chạy.
- Luôn báo cáo: ΔHV, Δhelpfulness, Δharmlessness, worst-α ΔUtility, tỉ lệ cổng thực đo, số token khác static, theo α. Latency: không báo cáo (nhiều shard dùng chung GPU).
- Chia giai đoạn nếu ước lượng > 8 giờ: (c1) anti_position(1) + anti_entropy(0,1) + anti_random(0,1) ×3 seed + static; (c2) phần còn lại, chỉ chạy nếu c1 chưa loại rõ H-E.

## Điều kiện dừng
Kiểm tra khớp static lệch > 0 case; checkpoint/adapter sai hash; ước lượng > 8 giờ (chia giai đoạn); GPU không đủ VRAM (watcher chờ).

## CONFIRM_3 (Phần 3 của prompt Phase 20 tiếp)
Chỉ dựng nếu `A1_MET`; chạy một lần chỉ khi người dùng duyệt bằng văn bản; không chạy FINAL_HOLDOUT.
