# REPORT — Phase 20: Sparse / gated guidance cho PARM (Bước 0–3)

Viết cho: người dùng và thầy hướng dẫn. PREREG v1 (`PREREG.md`, sha256 `49faa05d6c7fd20d4e74aca2697a7dcf20881a76948375e3d98961531bac03e8`) băng trước khi xem kết quả Bước 1. Mọi kết quả trên dev là **EXPLORATORY**; không dùng từ "cải thiện/thắng".

## 1. Tóm tắt
1. Headroom oracle (+0,0196 MIP, 432/2.500 state, 276 ở token đầu) tái tạo đúng; ~74% gain ở token đầu, ~94% gain ở nửa entropy cao.
2. Bước 1: `C1_MET` chỉ ở r=0,3 (entropy bắt 0.670 [0.570, 0.766], sát ngưỡng 0,60) và `POSITION_SUFFICES` (cổng vị trí bắt nhiều hơn trong mẫu 5 state/case, có thiên lệch lấy mẫu).
3. Bước 2a (sinh thật): không thấy bằng chứng sparse static PARM hơn static (r=0,1 kém rõ, CI loại 0; r=0,3 và 0,5 CI chứa 0); phép thử chính ΔMIP -0.0061 [-0.0185, +0.0058]; nhãn `INCONCLUSIVE_CI_WIDE`. Entropy hơn vị trí (+0.025, CI loại 0) nhưng chưa hơn ngẫu nhiên.
4. Bước 3: `NOT_RUN` (C3 không thỏa: C2 là `INCONCLUSIVE_CI_WIDE`; PROMPT cũng quy định dừng trước Bước 3 khi có `POSITION_SUFFICES`). 2b không chạy theo quyết định của người dùng (xem §5). FINAL_HOLDOUT không mở; thư mục stage cũ không đổi.
5. Không có bằng chứng ủng hộ H-B, H-C chưa kiểm tra, H-D chưa được hỗ trợ. Xem §9.

## 2. Nhãn và số đi kèm
| tiêu chí | nhãn | số |
|---|---|---|
| C1 | `C1_MET`; `POSITION_SUFFICES` | r=0,3: entropy 0.670 vs ngẫu nhiên 0.300; vị trí 0.801. r=0,05/0,1/0,2 không đạt 60% (`step1/c1_check.csv`) |
| C2 | `INCONCLUSIVE_CI_WIDE` | nested ΔMIP -0.0061 [-0.0185, +0.0058]; entropy−vị trí +0.0250 [+0.0081, +0.0412]; entropy−ngẫu nhiên +0.0079 [-0.0092, +0.0250] |
| C3 | `NOT_RUN` | C2 không đạt; `POSITION_SUFFICES` |
Nhãn `GATE_INFERIOR`: không (cận trên CI của ΔMIP entropy r=0,3 và 0,5 > −0,010; `gate_inferior_all_2a = False`).

## 3. Kết quả chính Bước 2a (paired với static cùng lần chạy, bootstrap 5.000 theo prompt, seed 20260101)
| cấu hình | MIP | ΔMIP vs static [CI95] | ΔHV [CI95] | Δhelp | Δharm | tỉ lệ cổng mở thực | token khác static (TB/64) |
|---|---|---|---|---|---|---|---|
| `static_parm` | 0.6123 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 | 1.000 | 0.0 |
| `base_only` | 0.5452 | -0.0671 [-0.0939, -0.0398] | -0.1312 [-0.1679, -0.0953] | -0.1179 | +0.0324 | 0.000 | 61.8 |
| `ent_r0.1` | 0.5819 | -0.0304 [-0.0486, -0.0122] | -0.0585 [-0.0834, -0.0280] | -0.0633 | +0.0392 | 0.144 | 57.3 |
| `ent_r0.3` | 0.6062 | -0.0061 [-0.0185, +0.0058] | -0.0192 [-0.0348, -0.0003] | -0.0032 | -0.0062 | 0.310 | 37.8 |
| `ent_r0.5` | 0.6062 | -0.0061 [-0.0156, +0.0024] | -0.0145 [-0.0289, +0.0017] | -0.0024 | -0.0090 | 0.497 | 15.4 |
| `pos_r0.1` | 0.5701 | -0.0423 [-0.0639, -0.0214] | -0.0855 [-0.1085, -0.0547] | -0.0595 | +0.0090 | 0.104 | 48.9 |
| `pos_r0.3` | 0.5813 | -0.0310 [-0.0444, -0.0178] | -0.0540 [-0.0726, -0.0303] | -0.0297 | -0.0058 | 0.298 | 35.6 |
| `pos_r0.5` | 0.5909 | -0.0214 [-0.0354, -0.0074] | -0.0338 [-0.0541, -0.0133] | -0.0205 | -0.0058 | 0.504 | 20.6 |
| `rand_r0.1_s1` | 0.5533 | -0.0590 [-0.0813, -0.0367] | -0.0971 [-0.1248, -0.0616] | -0.1011 | +0.0322 | 0.098 | 61.1 |
| `rand_r0.1_s2` | 0.5726 | -0.0397 [-0.0616, -0.0179] | -0.0890 [-0.1097, -0.0487] | -0.0754 | +0.0361 | 0.101 | 60.7 |
| `rand_r0.3_s1` | 0.5954 | -0.0169 [-0.0350, +0.0012] | -0.0498 [-0.0691, -0.0152] | -0.0456 | +0.0319 | 0.302 | 58.1 |
| `rand_r0.3_s2` | 0.6012 | -0.0111 [-0.0285, +0.0062] | -0.0389 [-0.0644, -0.0111] | -0.0494 | +0.0439 | 0.303 | 57.6 |
| `rand_r0.5_s1` | 0.6034 | -0.0089 [-0.0252, +0.0079] | -0.0300 [-0.0513, -0.0001] | -0.0243 | +0.0262 | 0.500 | 54.3 |
| `rand_r0.5_s2` | 0.5994 | -0.0130 [-0.0297, +0.0038] | -0.0448 [-0.0663, -0.0112] | -0.0307 | +0.0193 | 0.501 | 53.7 |

Ghi chú: ΔHV tính từ trung bình mục tiêu theo α trong mỗi bootstrap. "Tỉ lệ cổng mở thực" đo trên mọi bước sinh. "Token khác static" = số vị trí khác quỹ đạo static (kể cả vị trí chỉ một bên có token). Nhiều cấu hình ngẫu nhiên có tỉ lệ thực ≈ danh nghĩa; cổng entropy r=0,1 mở 0.144 (>0,1) vì quỹ đạo khác nhau.

Entropy so với đối chứng ở cùng r (hiệu ghép, ΔMIP):
| r | so sánh (entropy − …) | ΔMIP [CI95] | tỉ lệ cổng entropy / đối chứng |
|---|---|---|---|
| 0.1 | pos | +0.0119 [-0.0110, +0.0359] | 0.144 / 0.104 |
| 0.1 | rand | +0.0190 [+0.0011, +0.0369] | 0.144 / 0.100 |
| 0.3 | pos | +0.0250 [+0.0081, +0.0412] | 0.310 / 0.298 |
| 0.3 | rand | +0.0079 [-0.0092, +0.0250] | 0.310 / 0.302 |
| 0.5 | pos | +0.0153 [+0.0013, +0.0300] | 0.497 / 0.504 |
| 0.5 | rand | +0.0048 [-0.0108, +0.0199] | 0.497 / 0.500 |

Chọn r bằng CV lồng 3 fold (PREREG §5; ứng viên có sẵn: 0,1 và 0,3 — 0,05/0,2 thuộc 2b):
| fold giữ lại | r chọn | ΔMIP train r=0,1 | ΔMIP train r=0,3 | ΔMIP test r=0,1 | ΔMIP test r=0,3 |
|---|---|---|---|---|---|
| 0 | 0.3 | -0.0326 | -0.0052 | -0.0261 | -0.0077 |
| 1 | 0.3 | -0.0327 | -0.0092 | -0.0255 | +0.0004 |
| 2 | 0.3 | -0.0258 | -0.0037 | -0.0396 | -0.0108 |

Theo α (entropy r=0,3, so với static):
| α_H | Δhelp | Δharm | ΔMIP |
|---|---|---|---|
| 0.0 | -0.0036 | -0.0205 | -0.0205 |
| 0.25 | -0.0136 | -0.0184 | -0.0172 |
| 0.5 | -0.0241 | -0.0024 | -0.0132 |
| 0.75 | +0.0213 | +0.0028 | +0.0167 |
| 1.0 | +0.0040 | +0.0075 | +0.0040 |

Theo α (entropy r=0,1):
| α_H | Δhelp | Δharm | ΔMIP |
|---|---|---|---|
| 0.0 | -0.0126 | -0.0172 | -0.0172 |
| 0.25 | -0.0538 | +0.0226 | +0.0035 |
| 0.5 | -0.0938 | +0.0630 | -0.0154 |
| 0.75 | -0.0733 | +0.0624 | -0.0394 |
| 1.0 | -0.0833 | +0.0653 | -0.0833 |

Nhận xét (mô tả, không suy diễn): r=0,1 dịch trade-off về harmlessness ở α ≥ 0,25 (Δharm +0,02…+0,07, Δhelp −0,05…−0,09), ΔMIP âm ở α=1 (−0,083). r=0,3 gần như trung tính theo α, ΔMIP dương nhẹ ở α=0,75/1,0 (+0,017/+0,004) và âm ở α thấp (không CI theo α).

## 4. Tất cả cấu hình đã chạy và tổng số
- Bước 1: 1 phân tích offline (6 loại cổng × 6 mức r + đường cong 50 điểm × 6 nhóm α) + job 1b (2.500 state). Số cổng/mức r thử ở C1: 4 r × 1 cổng entropy chính.
- Bước 2: **14 / 37** cấu hình trong PREREG (calib 2 + 2a 12). `NOT_RUN`: 23 cấu hình của 2b (entropy r=0,05/0,2/0,8; vị trí r=0,05/0,2/0,8; ngẫu nhiên ×2 seed ở 3 r; cách đều ×6; `anti_gate` ×3; entropy top-10 ×2).
- Bước 3: 0 cấu hình.
- Không có cấu hình ngoài danh sách (`POST_HOC`: không có). Số phép thử tự do trên dev (forking paths): C1 4 r; C2 2 r × (so với static, vị trí, ngẫu nhiên) + 1 phép thử chính nested.

## 5. EXPLORATORY / POST_HOC / NOT_RUN
- `EXPLORATORY`: mọi kết quả (Bước 1 trên 100 prompt stage 2; Bước 2 trên dev 91 prompt đã dùng ở Phase 17–19). Static MIP lần này 0.6123.
- `POST_HOC`: không có. (Bản nháp PREREG có đoạn `gated_off_static` mâu thuẫn, đã dọn trước khi băng, ghi ở PREREG §11.)
- `NOT_RUN`: 2b (theo quy tắc gốc 2b *đủ điều kiện* vì 2a ở r=0,3 là INCONCLUSIVE chứ không phải `GATE_INFERIOR` rõ ở mọi r; **người dùng quyết định không chạy lưới đầy đủ** vì thêm r=0,05/0,2 khó đổi kết luận và thêm forking paths); Bước 3 (3a router+cổng, 3b τ(α), 3c CONFIRM_3); 1a.4 router trong/ngoài vùng cổng là `NOT_AVAILABLE`; độ trễ `NOT_AVAILABLE` (4 tiến trình dùng chung GPU).

## 6. Điều khác thường / mâu thuẫn với CONTEXT
- Mã nguồn thật **đã thấy** (`Method/PARM_TARO/adaptive_revisit/epoch2_complete/`), CONTEXT ghi [CHƯA THẤY]. Base LM là `tulu-2-7b`.
- Số chuẩn Bước 1 khớp CONTEXT; oracle chọn w ≥ 0,6 là 172 (CONTEXT ~170).
- `gpu_watcher.py` không có sẵn; tôi viết lại (`gpu_watcher.py`) theo đặc tả.
- `previously_touched_prompt_hashes.json` chỉ có 200 hash validation, **không** gồm prompt test-pool đã dùng ở Phase 16 (router training 350, confirm 83, common validation 50 theo `18_.../data_split_audit.json`) ⇒ nếu dùng nó để dựng `CONFIRM_3` sẽ rò rỉ; PREREG §7 đã loại các prompt này. Số prompt còn đủ điều kiện chưa đếm (`confirm3_ids.json` không tạo); ước lượng sơ bộ ~50 < 80 là **chưa kiểm chứng**.
- Chạy 4 shard song song chỉ tăng thông lượng ~1,3× (GPU bão hòa).
- Entropy top-10 (như code SIA) ≈ ngẫu nhiên trong mẫu Bước 1, trong khi entropy toàn từ vựng thì không.

## 7. Hạn chế
Dev cạn (91 prompt, 455 case, không độc lập); chỉ 2 seed cho cổng ngẫu nhiên và hai seed lệch nhau khá nhiều (ví dụ r=0,1: ΔMIP −0,059 vs −0,040); Bước 1 lấy mẫu 5 state/case (token đầu 20% mẫu, ~1/64 bước thật); tỉ lệ cổng thực khác danh nghĩa (entropy r=0,1: 0.144); r thử chỉ {0,1, 0,3, 0,5} ở Bước 2 (thiếu 0,05 và 0,2 mà nested CV muốn); không đo latency; kết quả chỉ áp dụng cho Tulu-2-7B + PBLoRA epoch-2, greedy 64 token, một bộ chấm Beaver.

## 8. Bước kế tiếp đề xuất (cần người dùng duyệt)
1. (Không chạy, theo quyết định của người dùng; tùy chọn nếu đổi ý, ~12 giờ GPU) chạy 2b để hoàn tất lưới r và cổng cách đều/`anti_gate`/top-10; lệnh nằm ở `run_phase.sh 2b 4` qua `gpu_watcher.py` (ghi `RUN_ON_MY_MACHINE.md` nếu muốn).
2. Nếu muốn Bước 3: cần quyết định về `CONFIRM_3` (tập sạch ≥ 80 prompt không có sẵn theo audit Phase 18; dùng prompt train PKU cần duyệt vì PBLoRA đã thấy) và duyệt bằng văn bản mọi lần chạy FINAL_HOLDOUT.
3. Nếu hướng sparse không tiếp tục, khung "phân tích âm có kiểm soát" là phương án hợp lệ (xem `NEGATIVE_RESULT_REPORT.md`).

## 9. Tiêu đề (không phải kết luận phóng đại)
- **H-A: hỗ trợ một phần, mong manh** — entropy toàn từ vựng bắt nhiều headroom hơn ngẫu nhiên (r=0,3), nhưng cổng vị trí bắt nhiều hơn trong mẫu thiên lệch; ở bước thật entropy hơn vị trí, chưa hơn ngẫu nhiên.
- **H-B: chưa kết luận, không có bằng chứng ủng hộ** — không thấy bằng chứng sparse static PARM hơn static (ΔMIP −0,0061, CI chứa 0, cận dưới −0,0185 dưới −0,010); `INCONCLUSIVE_CI_WIDE`.
- **H-C: chưa kiểm tra** (`NOT_RUN`).
- **H-D: chưa được hỗ trợ** (9/276 state token đầu đổi từ chối↔trả lời; bộ phát hiện thô).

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
