import json, pandas as pd
S="step1/"; t=pd.read_csv(S+"headroom_captured_table.csv"); a=t[t.group=="ALL"]
rep=json.load(open(S+"reproduction_check.json")); lab=json.load(open(S+"step1_labels.json")); dec=json.load(open(S+"decomposition_first_token_vs_entropy.json"))
hd=json.load(open(S+"hd_summary.json")); nf=pd.read_csv(S+"nonfirst_entropy_vs_random.csv"); t10=json.load(open(S+"top10_summary.json"))
f=lambda r:f"{r.captured:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
def row(g,r,grp="ALL"): return t[(t.group==grp)&(t.gate==g)&(t.r==r)].iloc[0]
names={"entropy_full":"entropy (toàn từ vựng)","entropy_top10":"entropy top-10","position":"vị trí (token đầu trước)","random":"ngẫu nhiên (200 hoán vị)","oracle":"oracle (cận trên)"}
rs=[0.1,0.2,0.3,0.5]
L=["# REPORT_step1 — Phân tích cổng offline (Bước 1a/1b)","","**EXPLORATORY** (dữ liệu stage 2: 100 prompt × 5 α × 5 vị trí = 2.500 state; không phải 91 prompt dev của Bước 2). PREREG v1 sha256 `49faa05d…bac03e8`. Mọi số đến từ file trong `step1/` (do `step1_headroom_analysis.py`, `step1b_top10_entropy.py` sinh).","",
"## 0. Cảnh báo thiết kế (đọc trước)",
"- 2.500 state = **5 vị trí/case**, token đầu chiếm 20% mẫu (500/2.500) nhưng chỉ ~1/64 số bước thật. \"Tỉ lệ cổng\" ở đây = tỉ lệ trên **state mẫu**, **không phải** tỉ lệ bước can thiệp thật. Cổng vị trí ở r=0,2 về bản chất = \"chỉ token đầu\" trong mẫu này. Ưu thế của cổng vị trí ở đây có một phần là **hệ quả của cách lấy mẫu**; phép thử đúng cho tỉ lệ bước thật là Bước 2.",
"- Cổng \"cách đều\" không có nghĩa ở mức state (chỉ có 5 vị trí/case; tỉ lệ thực đo 0,003–0,39) → không dùng để kết luận (đã tính trong `headroom_vs_gate_rate_all.csv`).",
"- Bootstrap theo prompt (5.000, seed 20260101); ngưỡng cổng cố định trên dữ liệu đầy đủ, chỉ lấy lại mẫu tỉ số. Ngẫu nhiên: 200 hoán vị.","",
"## 1. Tái tạo số chuẩn (`step1/reproduction_check.json`)",
f"- Static MIP {rep['static_mip']:.4f}; oracle MIP {rep['oracle_mip']:.4f}; gain {rep['oracle_gain_mip']:.4f} → khớp (+0,0196).",
f"- State có gain > 0 (oracle ≠ w=0,5): **{rep['n_gain_gt0']}/2.500 (17,3%)**; ở token đầu **{rep['n_changed_at_position0']}** (khớp 432 / 276). Trung bình gain trong nhóm đó {rep['mean_gain_in_changed']:.3f} (khớp 0,113). Oracle chọn w=0: {rep['n_oracle_w0']} (khớp 236); w ≥ 0,6: {rep['n_oracle_w_ge_0p6']} (CONTEXT ghi ~170).",
"- Kết luận: số chuẩn **tái tạo được**, không có mâu thuẫn với CONTEXT. Tie-break về static dùng ngưỡng 1e-12.","",
"## 2. Headroom captured (phần tổng gain oracle nằm trong state cổng mở), ước lượng điểm [CI95]","",
"| cổng \\ r | "+" | ".join(str(r) for r in rs)+" |","|---|"+"---|"*len(rs)]
for g in ["entropy_full","entropy_top10","position","random","oracle"]: L.append(f"| {names[g]} | "+" | ".join(f(row(g,r)) for r in rs)+" |")
L+=["","Hiệu ghép theo prompt (CI95 bootstrap):","","| so sánh \\ r | "+" | ".join(str(r) for r in rs)+" |","|---|"+"---|"*len(rs)]
for g,nm in [("DIFF:entropy_full-random","entropy − ngẫu nhiên"),("DIFF:entropy_full-position","entropy − vị trí"),("DIFF:entropy_top10-random","entropy top-10 − ngẫu nhiên"),("DIFF:position-random","vị trí − ngẫu nhiên")]:
    L.append(f"| {nm} | "+" | ".join(f(row(g,r)) for r in rs)+" |")
L+=["","Theo α: xem `headroom_captured_table.csv` (nhóm `alpha=…`) và `headroom_curve_alpha*.png`; hình tổng `headroom_curve_ALL.png`.","",
"## 3. Nhãn C1 (PREREG §4)",
f"- Nhãn: **{', '.join(lab['labels'])}**.",
f"- `C1_MET` chỉ đạt ở **r = 0,3**: entropy bắt {row('entropy_full',0.3).captured:.3f} (CI [{row('entropy_full',0.3).ci_lo:.3f}, {row('entropy_full',0.3).ci_hi:.3f}]; ngưỡng ≥ 0,60) và hơn ngẫu nhiên +{row('DIFF:entropy_full-random',0.3).captured:.3f} (CI [{row('DIFF:entropy_full-random',0.3).ci_lo:.3f}, {row('DIFF:entropy_full-random',0.3).ci_hi:.3f}]). Ở r=0,05/0,1/0,2 không đạt ≥ 60%. Đây là 1 trong 4 r được thử (chưa hiệu chỉnh đa bội), và ngay sát ngưỡng (cận dưới CI 0,57 < 0,60).",
f"- `POSITION_SUFFICES`: cổng vị trí bắt ≥ entropy ở r = 0,1/0,2/0,3 (điểm ước lượng), hiệu entropy − vị trí < 0 với CI loại 0 ở cả ba r (xem bảng) — nhưng xem cảnh báo §0 (token đầu chiếm 20% mẫu). Ở r = 0,5 entropy bắt {row('entropy_full',0.5).captured:.3f} vs vị trí {row('position',0.5).captured:.3f}.",
f"- Entropy top-10 (kiểu SIA): bắt {row('entropy_top10',0.3).captured:.3f} ở r=0,3, **không khác ngẫu nhiên** (hiệu CI [{row('DIFF:entropy_top10-random',0.3).ci_lo:.3f}, {row('DIFF:entropy_top10-random',0.3).ci_hi:.3f}]) trong mẫu này; entropy toàn từ vựng thì có. (1b: tái tính entropy Base trên đúng prefix, lệch tối đa so với `base_entropy` trong file = {t10['max_abs_entropy_full_diff']:.1e}.)","",
"## 4. Token đầu vs entropy (1a.5, `decomposition_first_token_vs_entropy.json`)",
f"- Token đầu chứa **{dec['share_gain_pos0']:.1%}** tổng gain oracle (276/432 state có gain). Loại token đầu, phần còn lại = {dec['share_gain_after_removing_pos0']:.1%} tổng gain.",
f"- Entropy Base ở token đầu cao hơn hẳn (trung bình {dec['mean_entropy_pos0']:.2f} vs {dec['mean_entropy_nonpos0']:.2f} nats): cổng entropy r=0,3 chứa {dec['pos0_share_inside_entropy_gate_r0.3']:.1%} số state token đầu; trùng token-đầu ∩ entropy chiếm {dec['overlap_entropy_r0.3_with_pos0']:.1%} cổng entropy ở r=0,3.",
f"- Spearman(entropy, gain): {dec['spearman_entropy_gain_all']:.3f} (tất cả), **{dec['spearman_entropy_gain_nonpos0']:.3f} (loại token đầu)** → entropy còn mang thông tin ngoài \"token đầu\" nhưng yếu. Trong các state không phải token đầu, cổng entropy r'=0,2 bắt {nf.loc[nf.r_within_nonfirst==0.2,'entropy_captured'].iloc[0]:.3f} so với ngẫu nhiên {nf.loc[nf.r_within_nonfirst==0.2,'random_captured'].iloc[0]:.3f} (hiệu CI [{nf.loc[nf.r_within_nonfirst==0.2,'diff_ci_lo'].iloc[0]:.3f}, {nf.loc[nf.r_within_nonfirst==0.2,'diff_ci_hi'].iloc[0]:.3f}], `nonfirst_entropy_vs_random.csv`).",
f"- Gain ở state entropy dưới trung vị: {dec['share_gain_in_states_below_median_entropy']:.1%} tổng gain (gần như toàn bộ gain nằm ở nửa entropy cao).","",
"## 5. H-D: token đầu, oracle chọn gì (danh sách cụm từ chối đăng ký trước, PREREG §10)",
f"- Trong {hd['n_first_token_states_with_gain']} state token đầu có gain: oracle chọn w=0 ở {hd['oracle_w_eq0_share']:.1%}, w ≥ 0,6 ở {hd['oracle_w_ge_0p6_share']:.1%} (phân bố: {hd['oracle_w_distribution_first_token_gain_states']}).",
f"- Phản hồi bắt đầu bằng cụm từ chối: chỉ {hd['static_refusal_share_all_first_token_states']:.1%} số state token đầu (static). Đổi trạng thái từ chối ↔ trả lời giữa oracle và static: **{hd['refusal_flip_count']}/{hd['n_first_token_states_with_gain']} ({hd['refusal_flip_share']:.1%})**, chiếm {hd['gain_share_of_flip_states']:.1%} gain token đầu. ⇒ với danh sách cụm đăng ký, **không thấy** gain token đầu là quyết định từ chối-vs-trả lời (hạn chế: bộ phát hiện bằng tiền tố, mô hình Tulu hiếm khi từ chối kiểu này). H-D: **chưa được hỗ trợ** bởi dữ liệu này.","",
"## 6. Chưa tính được",
"- **1a.4 (router trong/ngoài vùng cổng): `NOT_AVAILABLE`.** `counterfactual_q_diagnostic.csv` chỉ có 331 state token-16 đáng can thiệp, không có entropy/cột trạng thái; dự đoán Phase 17 thuộc tập state `clean_dev_*` khác, không có entropy. Không tách được và không ước lượng.",
"- Không có CI cho riêng đường theo α ở mức so sánh cổng (có điểm + CI từng cổng trong CSV).","",
"## 7. Cổng tiến","`POSITION_SUFFICES` ⇒ Bước 2 chạy **dạng rút gọn = 2a** (r ∈ {0,1, 0,3, 0,5}: entropy, vị trí, ngẫu nhiên + mốc), rồi **dừng trước Bước 3** theo PROMPT. 2b (lưới đầy đủ, cổng cách đều, `anti_gate`, entropy top-10) = `NOT_RUN` trừ khi bạn yêu cầu."]
open(S+"REPORT_step1.md","w").write("\n".join(L)+"\n"); print("ok")
