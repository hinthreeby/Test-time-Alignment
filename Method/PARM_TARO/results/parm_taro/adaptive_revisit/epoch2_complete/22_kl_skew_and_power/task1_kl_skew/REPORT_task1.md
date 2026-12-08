# REPORT_task1 — Lỗi `symmetric_kl` có làm router chọn khác đi không?

Nhãn: `[CODE]` đọc từ mã, `[MEASURED]` tôi tính (kèm file), `[SUY LUẬN]` diễn giải. Ngưỡng đóng băng ở `../THRESHOLDS.md` (sha256 `24b55f05…`, kiểm lại bằng assert trong `task1_analyze.py`). Không huấn luyện lại, không sinh văn bản, không chạy end-to-end.

## Kết luận: `SKEW_COSMETIC` — 0 / 331 state actionable đổi nhóm (R0_FULL_F4)

| Chỉ số (R0_FULL_F4, 3 seed gộp) | Giá trị | File |
|---|---|---|
| Tỉ lệ đổi nhóm argmax, state actionable | **0,0% (0/331)**, CI95 bootstrap theo prompt [0, 0] | `task1_summary.json` |
| Tỉ lệ đổi nhóm, mọi state | 0,0% (0/1350) | như trên |
| Mẫu phụ theo vị trí (không dùng gán nhãn) | 0/281 actionable (0/900) trên vị trí 0,1,2,4,8,24,32,48,63 | `decision_change_breakdown.csv` |
| Đảo thứ hạng nhóm | 0% | |
| Spearman giữa Q hai dạng (các nhóm đại diện) | 1,000 | |
| Chênh |ΔQ| trung bình (state actionable) | 0,00027 (mẫu chính); 0,00044 (mẫu phụ) | |
| `R6_ACTION_ONLY` (đối chiếu) | 1/331 actionable đổi (0,30%); 1/1350 mọi state | |

Phân tách theo α (5 mức), seed (3), fold (3), tertile entropy Base, và vị trí đều cho 0% đổi (`decision_change_breakdown.csv`). Vì không có state nào đổi, bảng chéo w_chọn(infer) × w_chọn(train) chỉ có đường chéo (`crosstab_w_infer_by_w_train_actionable.csv`) và **hướng dịch chuyển không xác định** (`direction_R0.n_changed = 0`). Tỉ lệ chọn nhóm static trong state actionable giống nhau ở hai dạng: 55,3% / 55,3%.

## Điều kiện hợp lệ (frozen) — ĐẠT
- Parity với log Phase 19 (`parity_check.json`) `[MEASURED]`: `candidate_token_ids`, `apply_index`, `chosen_index`, `actionable` trùng 1350/1350; |ΔQ_keep| median = 0, max = 0 (bit-for-bit). Chạy lặp: ΔX max = 0, ΔQ max = 0.
- Chỉ chiều 16 thay đổi giữa hai dạng: `x_diff_other_dims_max = 0` trong 928 chiều còn lại.
- Kiểm tra feature < 1e-5 trên vector gốc: `NOT_AVAILABLE` (log gốc không lưu vector feature), thay bằng parity ở mức Q và quyết định như đã đóng băng.
- Checkpoint đọc bằng `weights_only=True`, đọc được cả `R0_FULL_F4` và `R6_ACTION_ONLY` (không có `NOT_READABLE`).

## 1.1 Thống kê chuẩn hóa `[MEASURED]` (`normalizer_zscore.json`)
- Trung bình/độ lệch chuẩn của `symmetric_kl` lúc huấn luyện (chiều 16, 9 checkpoint R0): mean 1,269–1,380; std 2,871–3,012.
- Giá trị lúc phục vụ ở bước 16 (1350 state): `infer_form` trung bình 0,312 (median 0,118); `train_form` trung bình 0,192 (median 0,066).
- Tỉ lệ infer/train: trung bình theo state 1,78, median 1,87, tỉ lệ của hai trung bình 1,62. Con số "gấp khoảng 2" của audit hơi cao; đo được **~1,6–1,9 lần**.
- Sau chuẩn hóa: z(infer) trung bình −0,35, z(train) −0,39. **Lệch trung bình chỉ 0,04 độ lệch chuẩn** (cả hai nằm dưới trung bình huấn luyện; không có chuyện nằm ngoài phân phối: |z|>2 ở 0,1% state với infer, 0% với train).
- Theo vị trí (`sensitivity_context.json`): lệch z lớn nhất ở token 0 (trung bình 0,35 std, tối đa 0,87; feature ≈ 6,6 vs 5,6), còn lại 0,02–0,08 std (tối đa 1,35 std ở một state bước 16).

## Ngữ cảnh về độ nhạy
Ở 612 state actionable (mẫu chính + phụ), chênh Q top1–top2 giữa các nhóm có median 0,052 (p05 0,0044), trong khi |ΔQ| lớn nhất trên các nhóm có median 0,00023 và max 0,0051. Có 2 state mà |ΔQ| tối đa vượt biên Q top1–top2, nhưng cả hai nhóm dịch chuyển cùng chiều nên argmax không đổi `[MEASURED]`.

## Đối chiếu sign agreement
Tất cả 331 state actionable đều không đổi quyết định, nên không có tập "state đổi" để ghép. Trung bình sign agreement trên 331 state (static 0,577; adaptive 0,511) tái tạo đúng số của Phase 19 (`sign_agreement_overlap`). Kết luận về việc "state đổi có trùng state sign-agreement kém không": **không áp dụng** (0 state đổi).

## Giới hạn
- Chỉ đo ảnh hưởng của lỗi lên **quyết định một bước** của các checkpoint đã huấn luyện (với feature lúc huấn luyện cho hai dạng đầu vào), không đo end-to-end và không đo việc huấn luyện với feature đã sửa.
- Mẫu chính nằm ở một vị trí (token 16) trên 90 prompt dev (không độc lập); mẫu phụ 900 state ở 9 vị trí.
- Đường forward là teacher-forced (như Phase 19), không dùng KV-cache như lúc sinh liên tục. Parity với log Phase 19 đạt bit-for-bit nhưng chưa so với đường KV-cache.
- `ood_distance` không tính (dùng NN giả) và không ảnh hưởng quyết định.

## `[SUY LUẬN]` Về việc router chỉ thu hồi 4–22% headroom
Lỗi `symmetric_kl` **không** giải thích được điều đó: sửa feature không đổi một quyết định nào trong 2.250 state (mẫu chính + phụ). Lệch feature nhỏ (0,04 std) so với bề rộng phân phối huấn luyện, nên router gần như không bị ảnh hưởng. Các nguyên nhân khác (ví dụ độ nhạy của router với chính chiều này không được đo riêng, huấn luyện trên prefix static ở 5 vị trí rồi chạy trên prefix lệch, kích thước tập huấn luyện) vẫn còn nguyên và nằm ngoài phạm vi đo này.
