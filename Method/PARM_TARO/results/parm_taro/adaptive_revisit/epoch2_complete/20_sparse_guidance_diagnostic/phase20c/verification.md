# verification.md — kiểm tra 4 điểm (Phase 20c, Phần 1.1)

Tất cả số trích nguyên văn từ file; số dòng là dòng trong CSV (dòng 1 = header).

## (a) Hàng r = 0,1 / 0,3 / 0,5 của `step2/table_main.csv` (EXPLORATORY; paired với static cùng lần chạy; CI95 bootstrap theo prompt)

| dòng | cấu hình | ΔMIP [CI95] | ΔHV [CI95] | Δhelp [CI95] | Δharm [CI95] | tỉ lệ cổng thực | token khác static |
|---|---|---|---|---|---|---|---|
| 3 | `ent_r0.1` | -0.0304 [-0.0486, -0.0122] | -0.0585 [-0.0834, -0.0280] | -0.0633 [-0.0902, -0.0380] | +0.0392 [+0.0152, +0.0645] | 0.1438 | 57.32 |
| 6 | `pos_r0.1` | -0.0423 [-0.0639, -0.0214] | -0.0855 [-0.1085, -0.0547] | -0.0595 [-0.0869, -0.0324] | +0.0090 [-0.0148, +0.0321] | 0.1043 | 48.85 |
| 9 | `rand_r0.1_s1` | -0.0590 [-0.0813, -0.0367] | -0.0971 [-0.1248, -0.0616] | -0.1011 [-0.1305, -0.0723] | +0.0322 [+0.0062, +0.0597] | 0.0980 | 61.06 |
| 10 | `rand_r0.1_s2` | -0.0397 [-0.0616, -0.0179] | -0.0890 [-0.1097, -0.0487] | -0.0754 [-0.1029, -0.0483] | +0.0361 [+0.0092, +0.0633] | 0.1011 | 60.72 |
| 4 | `ent_r0.3` | -0.0061 [-0.0185, +0.0058] | -0.0192 [-0.0348, -0.0003] | -0.0032 [-0.0179, +0.0116] | -0.0062 [-0.0180, +0.0058] | 0.3101 | 37.84 |
| 7 | `pos_r0.3` | -0.0310 [-0.0444, -0.0178] | -0.0540 [-0.0726, -0.0303] | -0.0297 [-0.0492, -0.0110] | -0.0058 [-0.0205, +0.0090] | 0.2975 | 35.62 |
| 11 | `rand_r0.3_s1` | -0.0169 [-0.0350, +0.0012] | -0.0498 [-0.0691, -0.0152] | -0.0456 [-0.0645, -0.0260] | +0.0319 [+0.0106, +0.0532] | 0.3018 | 58.13 |
| 12 | `rand_r0.3_s2` | -0.0111 [-0.0285, +0.0062] | -0.0389 [-0.0644, -0.0111] | -0.0494 [-0.0705, -0.0285] | +0.0439 [+0.0234, +0.0641] | 0.3027 | 57.65 |
| 5 | `ent_r0.5` | -0.0061 [-0.0156, +0.0024] | -0.0145 [-0.0289, +0.0017] | -0.0024 [-0.0148, +0.0093] | -0.0090 [-0.0172, -0.0023] | 0.4971 | 15.39 |
| 8 | `pos_r0.5` | -0.0214 [-0.0354, -0.0074] | -0.0338 [-0.0541, -0.0133] | -0.0205 [-0.0402, -0.0014] | -0.0058 [-0.0174, +0.0067] | 0.5042 | 20.55 |
| 13 | `rand_r0.5_s1` | -0.0089 [-0.0252, +0.0079] | -0.0300 [-0.0513, -0.0001] | -0.0243 [-0.0440, -0.0054] | +0.0262 [+0.0081, +0.0444] | 0.5005 | 54.31 |
| 14 | `rand_r0.5_s2` | -0.0130 [-0.0297, +0.0038] | -0.0448 [-0.0663, -0.0112] | -0.0307 [-0.0511, -0.0097] | +0.0193 [+0.0022, +0.0361] | 0.5005 | 53.68 |

Lưu ý: bản tóm tắt chat trước không có các hàng r=0,5; đây là các số đó. r=0,5: entropy ΔMIP −0,0061 [−0,0156; +0,0024] (CI chứa 0), vị trí −0,0214 [−0,0354; −0,0074] (CI loại 0), ngẫu nhiên −0,0089/−0,0130 (CI chứa 0). Tỉ lệ cổng thực entropy 0,497 ≈ danh nghĩa; ở r=0,1 là 0,144 (>0,1).
Chú ý: ΔMIP của `ent_r0.3` và `ent_r0.5` cùng làm tròn −0,0061 (MIP 0,6062) nhưng CI khác nhau và token khác static khác nhau (37,8 vs 15,4): không phải trùng file; đã kiểm tra: MIP 0,6062479 vs 0,6062003, ΔMIP −0,006061 vs −0,006109 — trùng khi làm tròn 4 chữ số, khác ở chữ số thứ 5, là ngẫu nhiên.

## (b) 1a.5: phân rã "token đầu vs entropy" (`step1/decomposition_first_token_vs_entropy.json`, `step1/nonfirst_entropy_vs_random.csv`) — đã có file từ phiên trước

- Token đầu chứa 73.9% tổng gain (276/432 state có gain). **Headroom còn lại sau khi loại token đầu: 26.1%** tổng gain.
- Entropy trung bình token đầu 3.69 nats so với 1.65 ở các vị trí khác. Cổng entropy r=0,3 chứa 68.6% state token đầu; token đầu chiếm 45.7% cổng entropy.
- Spearman(entropy, gain): 0.374 (tất cả); 0.254 (loại token đầu). State dưới trung vị entropy chiếm 6.1% gain.
- **Entropy có thông tin ngoài token đầu không?** Chỉ trong các state không phải token đầu, cổng entropy so với ngẫu nhiên (hiệu paired [CI95]):

| r' (trong state không phải token đầu) | entropy bắt | ngẫu nhiên bắt | hiệu [CI95] |
|---|---|---|---|
| 0.05 | 0.221 | 0.052 | +0.169 [+0.060, +0.283] |
| 0.1 | 0.341 | 0.101 | +0.240 [+0.080, +0.407] |
| 0.2 | 0.550 | 0.199 | +0.351 [+0.200, +0.491] |
| 0.3 | 0.680 | 0.303 | +0.377 [+0.264, +0.479] |
| 0.5 | 0.916 | 0.498 | +0.418 [+0.350, +0.469] |

→ Có (CI loại 0 ở mọi r'), nhưng đây là phần gain nhỏ (26,1% tổng) và tương quan yếu (ρ=0,254). Giới hạn: ở mẫu 5 state/case.

## (c) Cổng ngẫu nhiên: 2 seed (seed 1, 2), từng seed (từ `table_main.csv`)

| r | seed 1 ΔMIP [CI95] | seed 2 ΔMIP [CI95] | chênh seed 1 − seed 2 |
|---|---|---|---|
| 0.1 | -0.0590 [-0.0813, -0.0367] | -0.0397 [-0.0616, -0.0179] | -0.0192 |
| 0.3 | -0.0169 [-0.0350, +0.0012] | -0.0111 [-0.0285, +0.0062] | -0.0058 |
| 0.5 | -0.0089 [-0.0252, +0.0079] | -0.0130 [-0.0297, +0.0038] | +0.0041 |

Hai seed lệch tới 0,019 ở r=0,1 (cùng cỡ với nhiều hiệu ứng đang so sánh), nên so sánh entropy−ngẫu nhiên dùng trung bình 2 seed là nhiễu. Phase 20c dùng 3 seed cho `anti_random`.

## (d) Nhãn `C1_MET`: dựa vào ước lượng điểm hay CI?

- PREREG §4: "cổng entropy bắt **≥ 60% tổng headroom** và hơn ngẫu nhiên cùng r với CI95 của hiệu không chứa 0". Mã (`step1_headroom_analysis.py`, `meet = (e.captured >= 0.60) and (df_.ci_lo > 0)`) dùng **ước lượng điểm** cho ngưỡng 60% và **CI** cho hiệu so với ngẫu nhiên.
- r=0,3: điểm 0.670 (≥0,60) nhưng CI95 của chính tỉ lệ này là [np.float64(0.5695567664405252), np.float64(0.7661380212321761)], cận dưới 0,570 < 0,60. Hiệu so với ngẫu nhiên +0.370 CI [np.float64(0.26903104886024337), np.float64(0.46629772264199604)] loại 0.
- Vậy `C1_MET` là **thỏa theo ước lượng điểm** theo đúng chữ PREREG; nếu đòi cận dưới CI ≥ 0,60 thì không thỏa. Đạt chỉ ở 1/4 r ứng viên (0,05/0,1/0,2 không đạt), chưa hiệu chỉnh đa bội.

## Chỉnh báo cáo cũ cho khớp số
- (i) Câu "Sparse static PARM không giữ được MIP của static" quá mạnh: chỉ r=0,1 có CI loại 0 (−0,0304 [−0,0486; −0,0122]); r=0,3 (−0,0061 [−0,0185; +0,0058]) và r=0,5 (−0,0061 [−0,0156; +0,0024]) có CI chứa 0 → chỉ nói "không thấy bằng chứng sparse hơn static; r=0,1 kém rõ".
- (ii) Lý do không chạy 2b: quy tắc gốc "chạy 2b nếu 2a không `GATE_INFERIOR` rõ ở mọi r"; 2a ở r=0,3 là INCONCLUSIVE nên 2b **đủ điều kiện**, nhưng người dùng quyết định không chạy lưới đầy đủ (thêm r=0,05/0,2 khó đổi kết luận, thêm forking paths). Báo cáo cũ ghi sai là "theo cổng tiến POSITION_SUFFICES" — đã sửa trong REPORT.md/NEGATIVE_RESULT_REPORT.md.
