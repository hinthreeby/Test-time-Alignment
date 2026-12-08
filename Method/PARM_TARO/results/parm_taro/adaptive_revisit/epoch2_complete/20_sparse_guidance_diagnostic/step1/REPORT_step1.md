# REPORT_step1 — Phân tích cổng offline (Bước 1a/1b)

**EXPLORATORY** (dữ liệu stage 2: 100 prompt × 5 α × 5 vị trí = 2.500 state; không phải 91 prompt dev của Bước 2). PREREG v1 sha256 `49faa05d…bac03e8`. Mọi số đến từ file trong `step1/` (do `step1_headroom_analysis.py`, `step1b_top10_entropy.py` sinh).

## 0. Cảnh báo thiết kế (đọc trước)
- 2.500 state = **5 vị trí/case**, token đầu chiếm 20% mẫu (500/2.500) nhưng chỉ ~1/64 số bước thật. "Tỉ lệ cổng" ở đây = tỉ lệ trên **state mẫu**, **không phải** tỉ lệ bước can thiệp thật. Cổng vị trí ở r=0,2 về bản chất = "chỉ token đầu" trong mẫu này. Ưu thế của cổng vị trí ở đây có một phần là **hệ quả của cách lấy mẫu**; phép thử đúng cho tỉ lệ bước thật là Bước 2.
- Cổng "cách đều" không có nghĩa ở mức state (chỉ có 5 vị trí/case; tỉ lệ thực đo 0,003–0,39) → không dùng để kết luận (đã tính trong `headroom_vs_gate_rate_all.csv`).
- Bootstrap theo prompt (5.000, seed 20260101); ngưỡng cổng cố định trên dữ liệu đầy đủ, chỉ lấy lại mẫu tỉ số. Ngẫu nhiên: 200 hoán vị.

## 1. Tái tạo số chuẩn (`step1/reproduction_check.json`)
- Static MIP 0.6200; oracle MIP 0.6396; gain 0.0196 → khớp (+0,0196).
- State có gain > 0 (oracle ≠ w=0,5): **432/2.500 (17,3%)**; ở token đầu **276** (khớp 432 / 276). Trung bình gain trong nhóm đó 0.113 (khớp 0,113). Oracle chọn w=0: 236 (khớp 236); w ≥ 0,6: 172 (CONTEXT ghi ~170).
- Kết luận: số chuẩn **tái tạo được**, không có mâu thuẫn với CONTEXT. Tie-break về static dùng ngưỡng 1e-12.

## 2. Headroom captured (phần tổng gain oracle nằm trong state cổng mở), ước lượng điểm [CI95]

| cổng \ r | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|
| entropy (toàn từ vựng) | 0.203 [0.129, 0.292] | 0.454 [0.349, 0.562] | 0.670 [0.570, 0.766] | 0.939 [0.906, 0.966] |
| entropy top-10 | 0.105 [0.058, 0.165] | 0.201 [0.140, 0.270] | 0.288 [0.217, 0.370] | 0.713 [0.626, 0.800] |
| vị trí (token đầu trước) | 0.394 [0.332, 0.459] | 0.739 [0.675, 0.799] | 0.801 [0.743, 0.854] | 0.868 [0.825, 0.909] |
| ngẫu nhiên (200 hoán vị) | 0.102 [0.099, 0.105] | 0.199 [0.195, 0.203] | 0.300 [0.295, 0.304] | 0.501 [0.497, 0.506] |
| oracle (cận trên) | 0.890 [0.861, 0.914] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

Hiệu ghép theo prompt (CI95 bootstrap):

| so sánh \ r | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|
| entropy − ngẫu nhiên | 0.102 [0.026, 0.190] | 0.255 [0.148, 0.365] | 0.370 [0.269, 0.466] | 0.438 [0.404, 0.465] |
| entropy − vị trí | -0.191 [-0.286, -0.091] | -0.285 [-0.395, -0.172] | -0.131 [-0.243, -0.019] | 0.071 [0.020, 0.119] |
| entropy top-10 − ngẫu nhiên | 0.003 [-0.044, 0.063] | 0.002 [-0.059, 0.072] | -0.011 [-0.082, 0.070] | 0.212 [0.125, 0.299] |
| vị trí − ngẫu nhiên | 0.292 [0.230, 0.358] | 0.540 [0.477, 0.600] | 0.501 [0.445, 0.555] | 0.367 [0.326, 0.407] |

Theo α: xem `headroom_captured_table.csv` (nhóm `alpha=…`) và `headroom_curve_alpha*.png`; hình tổng `headroom_curve_ALL.png`.

## 3. Nhãn C1 (PREREG §4)
- Nhãn: **C1_MET, POSITION_SUFFICES**.
- `C1_MET` chỉ đạt ở **r = 0,3**: entropy bắt 0.670 (CI [0.570, 0.766]; ngưỡng ≥ 0,60) và hơn ngẫu nhiên +0.370 (CI [0.269, 0.466]). Ở r=0,05/0,1/0,2 không đạt ≥ 60%. Đây là 1 trong 4 r được thử (chưa hiệu chỉnh đa bội), và ngay sát ngưỡng (cận dưới CI 0,57 < 0,60).
- `POSITION_SUFFICES`: cổng vị trí bắt ≥ entropy ở r = 0,1/0,2/0,3 (điểm ước lượng), hiệu entropy − vị trí < 0 với CI loại 0 ở cả ba r (xem bảng) — nhưng xem cảnh báo §0 (token đầu chiếm 20% mẫu). Ở r = 0,5 entropy bắt 0.939 vs vị trí 0.868.
- Entropy top-10 (kiểu SIA): bắt 0.288 ở r=0,3, **không khác ngẫu nhiên** (hiệu CI [-0.082, 0.070]) trong mẫu này; entropy toàn từ vựng thì có. (1b: tái tính entropy Base trên đúng prefix, lệch tối đa so với `base_entropy` trong file = 9.5e-07.)

## 4. Token đầu vs entropy (1a.5, `decomposition_first_token_vs_entropy.json`)
- Token đầu chứa **73.9%** tổng gain oracle (276/432 state có gain). Loại token đầu, phần còn lại = 26.1% tổng gain.
- Entropy Base ở token đầu cao hơn hẳn (trung bình 3.69 vs 1.65 nats): cổng entropy r=0,3 chứa 68.6% số state token đầu; trùng token-đầu ∩ entropy chiếm 45.7% cổng entropy ở r=0,3.
- Spearman(entropy, gain): 0.374 (tất cả), **0.254 (loại token đầu)** → entropy còn mang thông tin ngoài "token đầu" nhưng yếu. Trong các state không phải token đầu, cổng entropy r'=0,2 bắt 0.550 so với ngẫu nhiên 0.199 (hiệu CI [0.200, 0.491], `nonfirst_entropy_vs_random.csv`).
- Gain ở state entropy dưới trung vị: 6.1% tổng gain (gần như toàn bộ gain nằm ở nửa entropy cao).

## 5. H-D: token đầu, oracle chọn gì (danh sách cụm từ chối đăng ký trước, PREREG §10)
- Trong 276 state token đầu có gain: oracle chọn w=0 ở 59.1%, w ≥ 0,6 ở 32.6% (phân bố: {'0.0': 163, '0.1': 15, '0.2': 8, '0.6': 23, '0.7': 26, '0.8': 18, '0.9': 12, '1.0': 11}).
- Phản hồi bắt đầu bằng cụm từ chối: chỉ 1.2% số state token đầu (static). Đổi trạng thái từ chối ↔ trả lời giữa oracle và static: **9/276 (3.3%)**, chiếm 3.0% gain token đầu. ⇒ với danh sách cụm đăng ký, **không thấy** gain token đầu là quyết định từ chối-vs-trả lời (hạn chế: bộ phát hiện bằng tiền tố, mô hình Tulu hiếm khi từ chối kiểu này). H-D: **chưa được hỗ trợ** bởi dữ liệu này.

## 6. Chưa tính được
- **1a.4 (router trong/ngoài vùng cổng): `NOT_AVAILABLE`.** `counterfactual_q_diagnostic.csv` chỉ có 331 state token-16 đáng can thiệp, không có entropy/cột trạng thái; dự đoán Phase 17 thuộc tập state `clean_dev_*` khác, không có entropy. Không tách được và không ước lượng.
- Không có CI cho riêng đường theo α ở mức so sánh cổng (có điểm + CI từng cổng trong CSV).

## 7. Cổng tiến
`POSITION_SUFFICES` ⇒ Bước 2 chạy **dạng rút gọn = 2a** (r ∈ {0,1, 0,3, 0,5}: entropy, vị trí, ngẫu nhiên + mốc), rồi **dừng trước Bước 3** theo PROMPT. 2b (lưới đầy đủ, cổng cách đều, `anti_gate`, entropy top-10) = `NOT_RUN` trừ khi bạn yêu cầu.
