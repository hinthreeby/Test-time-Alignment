# NEGATIVE_RESULT_REPORT — Sparse / gated guidance cho PARM (Phase 20)

Viết cho: người dùng (sinh viên) và thầy hướng dẫn, để quyết định có tiếp tục hướng "sparse guidance" hay không. PREREG v1 sha256 `49faa05d6c7f…`. **Nhãn:** Bước 1: `C1_MET` (chỉ r=0,3) và `POSITION_SUFFICES`; Bước 2: `INCONCLUSIVE_CI_WIDE`; Bước 3: `NOT_RUN`. Tất cả kết quả trên dev là `EXPLORATORY`.

## Vì sao dừng (C3)
C3 chỉ cho chạy Bước 3 nếu C1 **và** C2 đều đạt. C1 = `C1_MET` nhưng mong manh và kèm `POSITION_SUFFICES` (Bước 1); C2 = `INCONCLUSIVE_CI_WIDE`. Theo cổng tiến của PROMPT (`POSITION_SUFFICES` ⇒ chỉ Bước 2 rút gọn, rồi dừng trước Bước 3) và C3, **Bước 3 (router + cổng, τ(α)) và 3c (CONFIRM_3) không chạy**: `NOT_RUN`. FINAL_HOLDOUT không mở.

## Đã thử gì (số thật, mọi dev đều EXPLORATORY)
- **Bước 1 (offline, 2.500 state stage 2):** headroom oracle tái tạo đúng (+0,0196 MIP; 432 state, 276 ở token đầu). Cổng entropy toàn từ vựng bắt 0.670 [0.570, 0.766] headroom ở r=0,3 (ngẫu nhiên 0.300); cổng vị trí bắt 0.801. Entropy top-10 (kiểu SIA) không khác ngẫu nhiên. Cảnh báo: mẫu 5 state/case phóng đại vai trò token đầu.
- **Bước 2a (sinh thật, 91 prompt × 5 α, 64 token, greedy):** sparse static PARM (w=0,5 khi cổng mở, w=0 khi đóng), r ∈ {0,1, 0,3, 0,5}, cổng entropy/vị trí/ngẫu nhiên(2 seed) + mốc. Static MIP lần này = 0.6123 (khớp Phase 18: 0,6123).

## Cái gì không hơn static
- Không cấu hình sparse nào có ΔMIP > 0 với CI loại 0; chỉ r=0,1 kém static rõ (CI loại 0), còn r=0,3 và r=0,5 có CI chứa 0. ΔMIP lớn nhất là entropy r=0,3 và r=0,5 ≈ −0,006 (CI chứa 0, cận dưới −0,0185 và −0,0156 — dưới ngưỡng không-kém −0,010 ở r=0,3). Entropy r=0,1: -0.0304 [-0.0486, -0.0122].
- Phép thử chính (CV lồng, r chọn trên 2 fold, áp cho fold còn lại; cả 3 fold chọn r=0,3): ΔMIP vs static -0.0061 [-0.0185, +0.0058]. Entropy − vị trí +0.0250 [+0.0081, +0.0412]; entropy − ngẫu nhiên +0.0079 [-0.0092, +0.0250] (CI chứa 0). Điều kiện đối chứng của C2 **không** thỏa ⇒ `INCONCLUSIVE_CI_WIDE`, không phải `NON_INFERIOR`.
- Về HV: ΔHV âm ở mọi r (entropy r=0,3: -0.0192 [-0.0348, -0.0003]).
- Các cổng khác, nhất là vị trí và ngẫu nhiên, kém static rõ hơn (bảng §3 của REPORT.md); `base_only` kém nhất.

## Vì sao có thể (giả thuyết, chưa kiểm chứng)
1. Gain oracle tập trung ở token đầu và state entropy cao nhưng **hẹp** (17% state), trong khi sparse tắt guidance (w=0) ở phần lớn bước còn lại → mất phần lợi của PARM trên các bước kia. Quỹ đạo Base khác quỹ đạo static: ở r=0,3 trung bình 37.8/64 token khác static, nên không thể coi là "can thiệp nhỏ".
2. Cổng entropy hơn vị trí/ngẫu nhiên ở mức bước thật nhưng không đủ để bù thiệt hại so với static.
3. Dịch trade-off về harmlessness xuất hiện khi r nhỏ (r=0,1: Δharm +0.039, Δhelp -0.063), nhất quán với 5 lần đo trước; nhưng ΔMIP âm.
(Đây là suy luận, không có thí nghiệm riêng.)

## Những gì chưa thử (không phải bằng chứng âm)
2b (không chạy theo quyết định của người dùng: thêm r=0,05/0,2 khó đổi kết luận, thêm forking paths; theo quy tắc gốc 2b đủ điều kiện) (r=0,05/0,2/0,8, cổng cách đều, `anti_gate`, entropy top-10), seed ngẫu nhiên >2, Bước 3 (router + cổng, τ phụ thuộc α), mọi tập xác nhận mới. Kết luận âm chỉ áp dụng cho sparse static PARM w=0 ↔ 0,5, cổng entropy Base, tại r ∈ {0,1, 0,3, 0,5} trên 91 prompt dev.

Thư mục: `20_sparse_guidance_diagnostic/`. Số lấy từ `step2/table_main.csv`, `step2/step2_labels.json`, `step1/*`.

## Phase 20c (H-E: `anti_gate`, PREREG_v2, post-hoc về nguồn gốc, EXPLORATORY)

PREREG_v2 sha256 `11bfe98dfcd8f2409bb2e2daa5d591f3c5b5207056ff12b899129031e42b3207`. Nhãn A1: **INCONCLUSIVE_CI_WIDE**.

Kiểm tra khớp static với 2a (token): 0/455 case lệch.

| cấu hình | MIP | ΔMIP | CI99 | CI95 | ΔHV [CI95] | Δhelp | Δharm | worst-α ΔUtility | tỉ lệ cổng thực | token khác static | ΔMIP theo fold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `anti_ent_r0.1` | 0.6011 | -0.0112 | [-0.0311, +0.0097] | [-0.0269, +0.0040] | -0.0375 [-0.0583, -0.0125] | -0.0037 | +0.0044 | -0.0535 | 0.1128 | 40.5 | -0.0126/-0.0165/-0.0045 |
| `anti_pos_m1` | 0.6175 | +0.0052 | [-0.0154, +0.0268] | [-0.0101, +0.0217] | -0.0073 [-0.0294, +0.0199] | -0.0311 | +0.0375 | -0.0214 | 0.0163 | 50.9 | +0.0264/-0.0036/-0.0079 |
| `anti_rand_r0.1_s1` | 0.6076 | -0.0047 | [-0.0171, +0.0076] | [-0.0142, +0.0046] | -0.0056 [-0.0217, +0.0107] | -0.0082 | +0.0010 | -0.0170 | 0.0988 | 21.1 | -0.0050/-0.0036/-0.0054 |
| `anti_rand_r0.1_s2` | 0.5994 | -0.0129 | [-0.0249, -0.0017] | [-0.0219, -0.0044] | -0.0351 [-0.0512, -0.0129] | -0.0099 | -0.0047 | -0.0375 | 0.1022 | 22.3 | -0.0172/-0.0039/-0.0174 |
| `anti_rand_r0.1_s3` | 0.6139 | +0.0016 | [-0.0111, +0.0134] | [-0.0080, +0.0108] | -0.0106 [-0.0251, +0.0085] | -0.0039 | +0.0073 | -0.0119 | 0.1008 | 21.2 | +0.0051/+0.0013/-0.0017 |
| `static_parm` | 0.6123 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 | +0.0000 | 1.0000 | 0.0 | +0.0000/+0.0000/+0.0000 |

Tiêu chí A1 theo từng cấu hình họ chính:

| cấu hình | ΔMIP | CI99 | (i) cận dưới>0 | (ii) 3 fold dương | (iii) hơn anti_random | A1 |
|---|---|---|---|---|---|---|
| `anti_ent_r0.1` | -0.0112 | [-0.0311, +0.0097] | False | False | False | False |
| `anti_pos_m1` | +0.0052 | [-0.0154, +0.0268] | False | False | None | False |

Hơn đối chứng `anti_random` (trung bình seed) cùng nhóm tỉ lệ, hiệu paired ΔMIP [CI99]:

- `anti_ent_r0.1` − anti_rand_r0.1 (mean of 3 seeds): -0.0059 [-0.0252, +0.0142]

Token đầu (bộ phát hiện tiền tố đã đăng ký; **thô**): xem `first_token_check.csv`.
Tổng cấu hình đã thử ở Phase 20 sau 20c: 19 (14 của 2a gồm 2 mốc + 5 mới). Latency không báo cáo.
