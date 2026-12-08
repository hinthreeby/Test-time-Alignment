# REPORT_task2 — CI có gộp phương sai seed (CPU, dữ liệu có sẵn)

Dữ liệu: `18_.../exploratory_phase17_reuse/internal/{generations.jsonl,reward_scores.csv,cost_scores.csv}`, chuẩn hóa `protocol_lock.json`. 5.000 lần bootstrap, seed 20260101. Mã: `task2_ci_seed.py`, `task2b_p17.py`. Kết quả: `ci_seed_variance.csv`, `phase17_R0_by_k_prompt_only_ci.csv`, `reproduction_check.json`.

## Tái tạo số cũ `[MEASURED]`
- Phase 18 interaction (R0/R2 × k16/FULL): khớp `component_k_interaction.csv` cả 3 seed (sai khác tối đa 5e-16).
- Phase 19 (STATIC, F4_K16, F4_FULL): khớp `end_to_end_metrics.csv` **chỉ khi dùng đúng 90 prompt** (tập prompt có state hoàn chỉnh ở token 16, `19/study.py:~600 used_prompts`), không phải 91. Với 91 prompt số lệch ≤0,0016 (ví dụ static MIP 0,6123 vs 0,6130). Bảng dưới báo cả hai tập.
- Phase 17 R0 theo k: **chỉ có seed 42** (`generate()` nạp `*_seed42.pt`, `17/study.py:820`), nên (b) và (c) `NOT_AVAILABLE`; chỉ tính (a).

## Định nghĩa
(a) bootstrap prompt, thống kê đã trung bình 3 seed (như `MEAN` của Phase 18). (b) mỗi lần bốc lại prompt **và** bốc lại 3 seed có hoàn lại (một lần bốc seed dùng chung cho mọi prompt), lấy trung bình. (c) SD và min–max của Δ giữa 3 seed.
**Cảnh báo:** chỉ 3 seed, ước lượng phương sai seed rất thô; đọc (b) là "CI rộng thêm bao nhiêu khi tính cả nhiễu huấn luyện", không phải CI chính xác. (c) dễ diễn giải hơn (b). Seed cũng chỉ thay đổi khởi tạo và thứ tự batch của router (audit mục E).

## Phase 19 (R0_FULL_F4 so với STATIC, trung bình 3 seed, 90 prompt) — mean [CI95]
| Đại lượng | Δ trung bình | (a) prompt | (b) prompt+seed | b/a | giữa 3 seed (min…max, SD) |
|---|---:|---|---|---:|---|
| K16 ΔMIP | +0,0113 | [−0,0003; +0,0239] | [−0,0014; +0,0244] | 1,06 | +0,0091…+0,0134, SD 0,0022 (cùng dấu dương) |
| K16 ΔHV | +0,0064 | [−0,0099; +0,0279] | [−0,0121; +0,0294] | 1,10 | −0,0003…+0,0146, SD 0,0075 (dấu không nhất quán) |
| FULL ΔMIP | +0,0072 | [−0,0091; +0,0240] | [−0,0096; +0,0246] | 1,04 | +0,0053…+0,0089, SD 0,0018 (cùng dấu dương) |
| FULL ΔHV | −0,0031 | [−0,0257; +0,0243] | [−0,0271; +0,0253] | 1,05 | −0,0050…+0,0002, SD 0,0029 (không nhất quán) |
(Tập 91 prompt: K16 ΔMIP +0,0113 [−0,0003; +0,0236] → [−0,0012; +0,0242]; FULL ΔHV −0,0038 và cùng dấu âm cả 3 seed. Xem `ci_seed_variance.csv`, hàng `P19alt91_*`.)

## Phase 18 (R0 − R2, 91 prompt) — mean [CI95]
| Đại lượng | Δ | (a) | (b) | b/a | giữa 3 seed |
|---|---:|---|---|---:|---|
| d16 MIP | +0,0018 | [−0,0043; +0,0081] | [−0,0071; +0,0108] | 1,45 | −0,0027…+0,0059 |
| dFULL MIP | +0,0014 | [−0,0055; +0,0081] | [−0,0099; +0,0121] | 1,62 | −0,0044…+0,0085 |
| interaction MIP | −0,0004 | [−0,0091; +0,0079] | [−0,0123; +0,0110] | 1,37 | −0,0021…+0,0026 |
| d16 HV | −0,0039 | [−0,0116; +0,0090] | [−0,0162; +0,0136] | 1,45 | −0,0090…+0,0043 |
| dFULL HV | +0,0072 | [−0,0068; +0,0164] | [−0,0144; +0,0224] | 1,58 | −0,0003…+0,0172 |
| **interaction HV** | **+0,0111** | [−0,0088; +0,0206] | [−0,0149; +0,0270] | 1,43 | +0,0087…+0,0130 (SD 0,0022; cùng dấu dương) |

## Phase 17 R0 theo k (seed 42, CI95 theo prompt) — `phase17_R0_by_k_prompt_only_ci.csv`
ΔMIP so với STATIC: k=1 +0,0016; 2 +0,0123; 4 +0,0104; 5 +0,0161 [+0,0018; +0,0304]; 6 +0,0100; 8 +0,0095; 12 +0,0131 [+0,0007; +0,0257]; 16 +0,0117 [−0,0023; +0,0257]; 32 +0,0185 [+0,0036; +0,0333]; FULL +0,0120 [−0,0048; +0,0291]. Chỉ k=5, 12, 32 có CI95 loại 0 ở ΔMIP (trong 10 k được xét, chưa hiệu chỉnh đa so sánh); không có k nào loại 0 ở ΔHV. Không có phương sai seed.

## Kết luận `[MEASURED]` / `[SUY LUẬN]`
1. Gộp phương sai seed làm CI rộng thêm **4–10% ở Phase 19** (seed nhất quán, SD nhỏ) và **37–62% ở Phase 18** (SD giữa seed lớn hơn so với độ lớn hiệu ứng). Mọi CI ở (a) đã chứa 0 nên không CI nào đổi từ "loại 0" sang "chứa 0"; sát biên nhất là Phase 19 K16 ΔMIP: (a) cận dưới −0,0003, (b) −0,0014.
2. `[SUY LUẬN]` "Dấu nhất quán 3 seed" mang ít bằng chứng hơn vẻ ngoài: 3 seed dùng chung 91 prompt và cùng thiết kế; nếu dấu mỗi seed là ngẫu nhiên đối xứng thì xác suất cả ba cùng dấu đã là 25%. Với **interaction HV** (+0,0087…+0,0130 cả ba dương, cờ `sign_consistent=True` trong `component_k_interaction.csv` của Phase 18), CI hai tầng là [−0,0149; +0,0270]: chứa 0.
3. Câu cần nới lại: bất kỳ phát biểu nào nói hiệu ứng tương tác HV hoặc ΔMIP của K16/FULL "ổn định/nhất quán qua 3 seed" nên đổi thành "cùng dấu ở 3 seed nhưng CI (kể cả khi tính nhiễu seed) chứa 0". Tôi không tìm thấy câu như vậy trong `20_.../REPORT.md` (`grep` seed); câu gần nhất nằm ở `18/.../component_k_interaction.csv` (`sign_consistent`) và `19/report.md` ("Training-seed spread is reported separately"). `REPORT.md` mà bạn nhắc, nếu là file khác, tôi chưa đọc nên chưa chỉ ra được dòng cụ thể.
4. Số Phase 19 trong `end_to_end_metrics.csv` tính trên 90 prompt (loại prompt có phản hồi ngắn ≤16 token ở một seed/α): loại theo kết quả nên có thể hơi lệch; ảnh hưởng ≤0,0016 ở Δ.
