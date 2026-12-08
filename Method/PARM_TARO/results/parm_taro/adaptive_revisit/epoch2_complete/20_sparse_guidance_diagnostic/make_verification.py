import pandas as pd, json
T=pd.read_csv("step2/table_main.csv"); raw=open("step2/table_main.csv").read().splitlines()
lineno={l.split(",")[0]:i+1 for i,l in enumerate(raw)}
dec=json.load(open("step1/decomposition_first_token_vvs_entropy.json".replace("vv","v"))) if False else json.load(open("step1/decomposition_first_token_vs_entropy.json"))
nf=pd.read_csv("step1/nonfirst_entropy_vs_random.csv"); c1=pd.read_csv("step1/c1_check.csv")
f=lambda x,lo,hi:f"{x:+.4f} [{lo:+.4f}, {hi:+.4f}]"
L=["# verification.md — kiểm tra 4 điểm (Phase 20c, Phần 1.1)","","Tất cả số trích nguyên văn từ file; số dòng là dòng trong CSV (dòng 1 = header).","","## (a) Hàng r = 0,1 / 0,3 / 0,5 của `step2/table_main.csv` (EXPLORATORY; paired với static cùng lần chạy; CI95 bootstrap theo prompt)","",
"| dòng | cấu hình | ΔMIP [CI95] | ΔHV [CI95] | Δhelp [CI95] | Δharm [CI95] | tỉ lệ cổng thực | token khác static |","|---|---|---|---|---|---|---|---|"]
for r in (0.1,0.3,0.5):
    for c in [f"ent_r{r}",f"pos_r{r}",f"rand_r{r}_s1",f"rand_r{r}_s2"]:
        x=T[T.config==c].iloc[0]
        L.append(f"| {lineno[c]} | `{c}` | {f(x.d_mip,x.d_mip_lo,x.d_mip_hi)} | {f(x.d_hv,x.d_hv_lo,x.d_hv_hi)} | {f(x.d_help,x.d_help_lo,x.d_help_hi)} | {f(x.d_harm,x.d_harm_lo,x.d_harm_hi)} | {x.gate_rate_measured:.4f} | {x.tokens_differ_from_static_mean:.2f} |")
L+=["","Lưu ý: bản tóm tắt chat trước không có các hàng r=0,5; đây là các số đó. r=0,5: entropy ΔMIP −0,0061 [−0,0156; +0,0024] (CI chứa 0), vị trí −0,0214 [−0,0354; −0,0074] (CI loại 0), ngẫu nhiên −0,0089/−0,0130 (CI chứa 0). Tỉ lệ cổng thực entropy 0,497 ≈ danh nghĩa; ở r=0,1 là 0,144 (>0,1).",
"Chú ý: ΔMIP của `ent_r0.3` và `ent_r0.5` cùng làm tròn −0,0061 (MIP 0,6062) nhưng CI khác nhau và token khác static khác nhau (37,8 vs 15,4): không phải trùng file; đã kiểm tra: MIP 0,6062479 vs 0,6062003, ΔMIP −0,006061 vs −0,006109 — trùng khi làm tròn 4 chữ số, khác ở chữ số thứ 5, là ngẫu nhiên.",
"","## (b) 1a.5: phân rã \"token đầu vs entropy\" (`step1/decomposition_first_token_vs_entropy.json`, `step1/nonfirst_entropy_vs_random.csv`) — đã có file từ phiên trước",""]
L+=[f"- Token đầu chứa {dec['share_gain_pos0']:.1%} tổng gain (276/432 state có gain). **Headroom còn lại sau khi loại token đầu: {dec['share_gain_after_removing_pos0']:.1%}** tổng gain.",
f"- Entropy trung bình token đầu {dec['mean_entropy_pos0']:.2f} nats so với {dec['mean_entropy_nonpos0']:.2f} ở các vị trí khác. Cổng entropy r=0,3 chứa {dec['pos0_share_inside_entropy_gate_r0.3']:.1%} state token đầu; token đầu chiếm {dec['overlap_entropy_r0.3_with_pos0']:.1%} cổng entropy.",
f"- Spearman(entropy, gain): {dec['spearman_entropy_gain_all']:.3f} (tất cả); {dec['spearman_entropy_gain_nonpos0']:.3f} (loại token đầu). State dưới trung vị entropy chiếm {dec['share_gain_in_states_below_median_entropy']:.1%} gain.",
"- **Entropy có thông tin ngoài token đầu không?** Chỉ trong các state không phải token đầu, cổng entropy so với ngẫu nhiên (hiệu paired [CI95]):","","| r' (trong state không phải token đầu) | entropy bắt | ngẫu nhiên bắt | hiệu [CI95] |","|---|---|---|---|"]
for r in nf.itertuples(): L.append(f"| {r.r_within_nonfirst} | {r.entropy_captured:.3f} | {r.random_captured:.3f} | {r.diff:+.3f} [{r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f}] |")
L+=["","→ Có (CI loại 0 ở mọi r'), nhưng đây là phần gain nhỏ (26,1% tổng) và tương quan yếu (ρ=0,254). Giới hạn: ở mẫu 5 state/case.","",
"## (c) Cổng ngẫu nhiên: 2 seed (seed 1, 2), từng seed (từ `table_main.csv`)","","| r | seed 1 ΔMIP [CI95] | seed 2 ΔMIP [CI95] | chênh seed 1 − seed 2 |","|---|---|---|---|"]
for r in (0.1,0.3,0.5):
    a=T[T.config==f"rand_r{r}_s1"].iloc[0]; b=T[T.config==f"rand_r{r}_s2"].iloc[0]
    L.append(f"| {r} | {f(a.d_mip,a.d_mip_lo,a.d_mip_hi)} | {f(b.d_mip,b.d_mip_lo,b.d_mip_hi)} | {a.d_mip-b.d_mip:+.4f} |")
L+=["","Hai seed lệch tới 0,019 ở r=0,1 (cùng cỡ với nhiều hiệu ứng đang so sánh), nên so sánh entropy−ngẫu nhiên dùng trung bình 2 seed là nhiễu. Phase 20c dùng 3 seed cho `anti_random`.",
"","## (d) Nhãn `C1_MET`: dựa vào ước lượng điểm hay CI?",""]
r3=c1[c1.r==0.3].iloc[0]
L+=["- PREREG §4: \"cổng entropy bắt **≥ 60% tổng headroom** và hơn ngẫu nhiên cùng r với CI95 của hiệu không chứa 0\". Mã (`step1_headroom_analysis.py`, `meet = (e.captured >= 0.60) and (df_.ci_lo > 0)`) dùng **ước lượng điểm** cho ngưỡng 60% và **CI** cho hiệu so với ngẫu nhiên.",
f"- r=0,3: điểm {r3.entropy_captured:.3f} (≥0,60) nhưng CI95 của chính tỉ lệ này là {r3.entropy_ci}, cận dưới 0,570 < 0,60. Hiệu so với ngẫu nhiên {r3.diff_vs_random:+.3f} CI {r3.diff_ci} loại 0.",
"- Vậy `C1_MET` là **thỏa theo ước lượng điểm** theo đúng chữ PREREG; nếu đòi cận dưới CI ≥ 0,60 thì không thỏa. Đạt chỉ ở 1/4 r ứng viên (0,05/0,1/0,2 không đạt), chưa hiệu chỉnh đa bội.","",
"## Chỉnh báo cáo cũ cho khớp số","- (i) Câu \"Sparse static PARM không giữ được MIP của static\" quá mạnh: chỉ r=0,1 có CI loại 0 (−0,0304 [−0,0486; −0,0122]); r=0,3 (−0,0061 [−0,0185; +0,0058]) và r=0,5 (−0,0061 [−0,0156; +0,0024]) có CI chứa 0 → chỉ nói \"không thấy bằng chứng sparse hơn static; r=0,1 kém rõ\".",
"- (ii) Lý do không chạy 2b: quy tắc gốc \"chạy 2b nếu 2a không `GATE_INFERIOR` rõ ở mọi r\"; 2a ở r=0,3 là INCONCLUSIVE nên 2b **đủ điều kiện**, nhưng người dùng quyết định không chạy lưới đầy đủ (thêm r=0,05/0,2 khó đổi kết luận, thêm forking paths). Báo cáo cũ ghi sai là \"theo cổng tiến POSITION_SUFFICES\" — đã sửa trong REPORT.md/NEGATIVE_RESULT_REPORT.md."]
open("phase20c/verification.md","w").write("\n".join(L)+"\n")
