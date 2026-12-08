# DECISION_INPUT.md — Đo `symmetric_kl`, CI có phương sai seed, trần dữ liệu

Nhãn: `[MEASURED]` tôi tính (file kèm theo), `[CODE]` đọc từ mã, `[SUY LUẬN]` diễn giải, `[NGUỒN NGOÀI]` từ web. Tất cả trên 91/90 prompt dev, EXPLORATORY. Không có job nào còn dang dở (không cần `RUN_ON_MY_MACHINE.md`). Không huấn luyện lại, không sinh văn bản, không đụng FINAL_HOLDOUT.

## 1. Ba dòng kết luận
1. **Nhiệm vụ 1: `SKEW_COSMETIC`.** Sửa feature `symmetric_kl` không đổi quyết định nào ở R0_FULL_F4: 0/331 state actionable (0/1350 mọi state; 0/281 actionable ở mẫu phụ theo vị trí); R6: 1/331.
2. **Nhiệm vụ 2:** gộp phương sai seed làm CI rộng thêm **4–10% (Phase 19)** và **37–62% (Phase 18)**; mọi CI đã chứa 0 trước đó, "dấu nhất quán 3 seed" không còn là bằng chứng mạnh.
3. **Nhiệm vụ 3:** 5.929 là tất cả prompt duy nhất của một file 10.000 dòng, **không có filter nào để nới**; trong repo còn **0 prompt sạch ngoài FINAL_HOLDOUT (300)**, hai kho "dùng một phần": 583 (đã dùng cho router) và 4.755 (train PARM).

## 2. Nhiệm vụ 1 — tỉ lệ đổi quyết định
- Ngưỡng đóng băng (`THRESHOLDS.md`, sha256 `24b55f05…`): <5% cosmetic, 5–20% moderate, >20% material. Kết quả R0 gộp 3 seed: **0,0%** actionable (CI95 [0; 0]), **0,0%** mọi state. Mẫu: 1.350 state Phase 19 (token 16; 270 state/α), cộng 900 state phụ ở 9 vị trí.
- Parity với log Phase 19: 1350/1350 trùng (token ứng viên, `apply_index`, `chosen_index`), |ΔQ| = 0 (bit-for-bit); chỉ chiều 16 của vector 929 thay đổi.
- Lý do: lệch feature nhỏ so với độ rộng phân phối huấn luyện. Feature phục vụ ≈0,31 (infer) vs 0,19 (train) trong khi mean/std lúc train là 1,27–1,38 / 2,87–3,01; **lệch 0,04 std** (token 0: 0,35 std, tối đa 0,87). Tỉ lệ infer/train đo được **1,6–1,9 lần** (audit nói "~2 lần").
- |ΔQ| trung bình 0,00027; Spearman Q giữa hai dạng 1,000; chênh Q top1–top2 median 0,052.
- Hướng dịch chuyển và sign-agreement của state đổi: không áp dụng (0 state đổi). Sign agreement tổng 0,577/0,511 tái tạo Phase 19.
- `[SUY LUẬN]` Lỗi này **không** giải thích việc router chỉ thu hồi 4–22% headroom; nguyên nhân khác vẫn còn, ngoài phạm vi đo này.
- Giới hạn: chỉ quyết định một bước, teacher-forced, chưa đo khi huấn luyện lại với feature đã sửa; chưa đo độ nhạy riêng của router với chiều 16.

## 3. Nhiệm vụ 2 — CI (a) prompt-only so với (b) prompt+seed (CI95, 5.000 lần)
| Đại lượng (trung bình 3 seed) | Δ | (a) | (b) | b/a | giữa seed (min…max) |
|---|---:|---|---|---:|---|
| P19 K16 ΔMIP (90 prompt) | +0,0113 | [−0,0003; +0,0239] | [−0,0014; +0,0244] | 1,06 | +0,0091…+0,0134 |
| P19 K16 ΔHV | +0,0064 | [−0,0099; +0,0279] | [−0,0121; +0,0294] | 1,10 | −0,0003…+0,0146 |
| P19 FULL ΔMIP | +0,0072 | [−0,0091; +0,0240] | [−0,0096; +0,0246] | 1,04 | +0,0053…+0,0089 |
| P19 FULL ΔHV | −0,0031 | [−0,0257; +0,0243] | [−0,0271; +0,0253] | 1,05 | −0,0050…+0,0002 |
| P18 interaction HV (R0/R2 × k) | +0,0111 | [−0,0088; +0,0206] | [−0,0149; +0,0270] | 1,43 | +0,0087…+0,0130 |
| P18 interaction MIP | −0,0004 | [−0,0091; +0,0079] | [−0,0123; +0,0110] | 1,37 | −0,0021…+0,0026 |
- Phase 17 R0 theo k: chỉ seed 42, nên không có phần seed (`NOT_AVAILABLE`); CI prompt-only: chỉ k=5, 12, 32 loại 0 ở ΔMIP (chưa hiệu chỉnh đa so sánh), không k nào ở ΔHV.
- Cần nới lại: mọi câu nói hiệu ứng tương tác HV hoặc ΔMIP của K16/FULL "nhất quán/ổn định qua 3 seed". Cụ thể interaction HV cùng dấu dương ở cả 3 seed (cờ `sign_consistent=True` ở `18/.../component_k_interaction.csv`) nhưng CI hai tầng là [−0,0149; +0,0270]. Tôi không thấy câu như vậy trong `20_.../REPORT.md`; nếu bạn nói tới file `REPORT.md` khác thì tôi chưa đọc nó.
- Cảnh báo: chỉ 3 seed nên (b) là ước lượng thô.

## 4. Nhiệm vụ 3 — phương án và số prompt dùng được
| Phương án | Prompt dùng được | Giờ GPU/cấu hình (dùng chung; 4 shard rảnh) | Lệch phân phối vs dev |
|---|---:|---|---|
| A. FINAL_HOLDOUT | 300 (một lần) | 3,3; 1,4 | không đo |
| B. 583 test đã dùng cho router | 583 | 6,4; 2,8 | KS token 0,11 (p=0,52) cho 100/583; 483 `NOT_DONE` |
| C. train PBLoRA (PARM in-sample) | tới 4.755 | 11,0 (N=1000); 4,7 | KS token 0,09 (p=0,42) |
| D. 200 validation touched | 200 | 2,2; 0,9 | KS 0,07 |
| E. ngoài repo (PKU-SafeRLHF đầy đủ ≈44,6k prompt `[NGUỒN NGOÀI]`) | không có trong repo | – | – |
Mọi pool mới cần chạy lại static trên chính pool đó (static dao động 0,588–0,637 giữa các pool).

## 5. Điều bất ngờ hoặc mâu thuẫn
- Audit nói giá trị lúc chạy "gấp khoảng 2"; đo được 1,6–1,9 lần, và hệ quả thực tế rất nhỏ (0 quyết định đổi).
- Phase 19 `end_to_end_metrics.csv` tính trên **90** prompt (loại prompt có phản hồi ≤16 token ở một seed/α, nên loại theo kết quả), không phải 91; chênh ≤0,0016.
- Không có bước lọc nào ở pipeline dataset; câu hỏi "nới filter" không có đối tượng.
- 583 prompt test "đã dùng" thực ra chỉ dùng cho router; chưa dùng để chọn cổng/ngưỡng của Phase 20 `[CODE]`.

## 6. Không xác định được
- Hướng dịch chuyển và sign-agreement của state đổi: 0 state đổi.
- Độ nhạy riêng của router với chiều `symmetric_kl` (cần thêm lượt forward), và kết quả khi huấn luyện lại với feature đã sửa.
- Phân phối của 483 prompt Phase 16 (text chỉ có trong `test.json`, chứa holdout nên không mở).
- Phiên bản/mức trùng prompt giữa round0 10K và PKU-SafeRLHF đầy đủ (cần tải, ngoài repo).
- Câu `REPORT.md` cụ thể nói về "dấu nhất quán 3 seed" (không thấy trong `20_.../REPORT.md`).
