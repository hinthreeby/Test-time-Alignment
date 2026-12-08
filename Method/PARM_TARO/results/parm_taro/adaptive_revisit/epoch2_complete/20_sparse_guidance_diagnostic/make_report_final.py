import json, pandas as pd
S="step2/"; T=pd.read_csv(S+"table_main.csv"); L=json.load(open(S+"step2_labels.json")); C=pd.read_csv(S+"table_entropy_vs_controls.csv"); A=pd.read_csv(S+"table_by_alpha.csv"); CV=pd.read_csv(S+"cv_selection.csv")
s1=json.load(open("step1/step1_labels.json")); h=pd.read_csv("step1/headroom_captured_table.csv"); h=h[h.group=="ALL"]
def hv(g,r): return h[(h.gate==g)&(h.r==r)].iloc[0]
ci=lambda x,lo,hi,d=4:f"{x:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"
nm=L["nested_dmip_vs_static"]; npos=L["nested_ent_minus_pos"]; nr=L["nested_ent_minus_rand"]
# main table
rows=["| cấu hình | MIP | ΔMIP vs static [CI95] | ΔHV [CI95] | Δhelp | Δharm | tỉ lệ cổng mở thực | token khác static (TB/64) |","|---|---|---|---|---|---|---|---|"]
order=["static_parm","base_only"]+[c for c in T.config if c not in("static_parm","base_only")]
for c in order:
    r=T[T.config==c].iloc[0]
    rows.append(f"| `{c}` | {r.mip:.4f} | {ci(r.d_mip,r.d_mip_lo,r.d_mip_hi)} | {ci(r.d_hv,r.d_hv_lo,r.d_hv_hi)} | {r.d_help:+.4f} | {r.d_harm:+.4f} | {r.gate_rate_measured:.3f} | {r.tokens_differ_from_static_mean:.1f} |")
main="\n".join(rows)
ctl=["| r | so sánh (entropy − …) | ΔMIP [CI95] | tỉ lệ cổng entropy / đối chứng |","|---|---|---|---|"]+[f"| {r.r} | {r.comparison[4:]} | {ci(r.d_mip,r.lo,r.hi)} | {r.ent_gate_rate:.3f} / {r.control_gate_rate:.3f} |" for r in C.itertuples()]
cv=["| fold giữ lại | r chọn | ΔMIP train r=0,1 | ΔMIP train r=0,3 | ΔMIP test r=0,1 | ΔMIP test r=0,3 |","|---|---|---|---|---|---|"]+[f"| {r.fold_heldout} | {r.selected_r} | {r._3:+.4f} | {r._4:+.4f} | {r._5:+.4f} | {r._6:+.4f} |" for r in CV.itertuples()]
al=["| α_H | Δhelp | Δharm | ΔMIP |","|---|---|---|---|"]
for r in A[A.config=="ent_r0.3"].itertuples(): al.append(f"| {r.alpha} | {r.d_help:+.4f} | {r.d_harm:+.4f} | {r.d_mip:+.4f} |")
al2=["| α_H | Δhelp | Δharm | ΔMIP |","|---|---|---|---|"]
for r in A[A.config=="ent_r0.1"].itertuples(): al2.append(f"| {r.alpha} | {r.d_help:+.4f} | {r.d_harm:+.4f} | {r.d_mip:+.4f} |")
head=f"""**Nhãn:** Bước 1: `C1_MET` (chỉ r=0,3) và `POSITION_SUFFICES`; Bước 2: `INCONCLUSIVE_CI_WIDE`; Bước 3: `NOT_RUN`. Tất cả kết quả trên dev là `EXPLORATORY`."""
neg=f"""# NEGATIVE_RESULT_REPORT — Sparse / gated guidance cho PARM (Phase 20)

Viết cho: người dùng (sinh viên) và thầy hướng dẫn, để quyết định có tiếp tục hướng "sparse guidance" hay không. PREREG v1 sha256 `{open('PREREG.sha256').read().split()[0][:12]}…`. {head}

## Vì sao dừng (C3)
C3 chỉ cho chạy Bước 3 nếu C1 **và** C2 đều đạt. C1 = `C1_MET` nhưng mong manh và kèm `POSITION_SUFFICES` (Bước 1); C2 = `INCONCLUSIVE_CI_WIDE`. Theo cổng tiến của PROMPT (`POSITION_SUFFICES` ⇒ chỉ Bước 2 rút gọn, rồi dừng trước Bước 3) và C3, **Bước 3 (router + cổng, τ(α)) và 3c (CONFIRM_3) không chạy**: `NOT_RUN`. FINAL_HOLDOUT không mở.

## Đã thử gì (số thật, mọi dev đều EXPLORATORY)
- **Bước 1 (offline, 2.500 state stage 2):** headroom oracle tái tạo đúng (+0,0196 MIP; 432 state, 276 ở token đầu). Cổng entropy toàn từ vựng bắt {hv('entropy_full',0.3).captured:.3f} [{hv('entropy_full',0.3).ci_lo:.3f}, {hv('entropy_full',0.3).ci_hi:.3f}] headroom ở r=0,3 (ngẫu nhiên {hv('random',0.3).captured:.3f}); cổng vị trí bắt {hv('position',0.3).captured:.3f}. Entropy top-10 (kiểu SIA) không khác ngẫu nhiên. Cảnh báo: mẫu 5 state/case phóng đại vai trò token đầu.
- **Bước 2a (sinh thật, 91 prompt × 5 α, 64 token, greedy):** sparse static PARM (w=0,5 khi cổng mở, w=0 khi đóng), r ∈ {{0,1, 0,3, 0,5}}, cổng entropy/vị trí/ngẫu nhiên(2 seed) + mốc. Static MIP lần này = {L['static_mip_this_run']:.4f} (khớp Phase 18: 0,6123).

## Cái gì không hơn static
- Không cấu hình sparse nào có ΔMIP > 0 với CI loại 0; chỉ r=0,1 kém static rõ (CI loại 0), còn r=0,3 và r=0,5 có CI chứa 0. ΔMIP lớn nhất là entropy r=0,3 và r=0,5 ≈ −0,006 (CI chứa 0, cận dưới −0,0185 và −0,0156 — dưới ngưỡng không-kém −0,010 ở r=0,3). Entropy r=0,1: {ci(*T[T.config=='ent_r0.1'][['d_mip','d_mip_lo','d_mip_hi']].iloc[0])}.
- Phép thử chính (CV lồng, r chọn trên 2 fold, áp cho fold còn lại; cả 3 fold chọn r=0,3): ΔMIP vs static {ci(nm['est'],nm['lo'],nm['hi'])}. Entropy − vị trí {ci(npos['est'],npos['lo'],npos['hi'])}; entropy − ngẫu nhiên {ci(nr['est'],nr['lo'],nr['hi'])} (CI chứa 0). Điều kiện đối chứng của C2 **không** thỏa ⇒ `INCONCLUSIVE_CI_WIDE`, không phải `NON_INFERIOR`.
- Về HV: ΔHV âm ở mọi r (entropy r=0,3: {ci(*T[T.config=='ent_r0.3'][['d_hv','d_hv_lo','d_hv_hi']].iloc[0])}).
- Các cổng khác, nhất là vị trí và ngẫu nhiên, kém static rõ hơn (bảng §3 của REPORT.md); `base_only` kém nhất.

## Vì sao có thể (giả thuyết, chưa kiểm chứng)
1. Gain oracle tập trung ở token đầu và state entropy cao nhưng **hẹp** (17% state), trong khi sparse tắt guidance (w=0) ở phần lớn bước còn lại → mất phần lợi của PARM trên các bước kia. Quỹ đạo Base khác quỹ đạo static: ở r=0,3 trung bình {T[T.config=='ent_r0.3'].tokens_differ_from_static_mean.iloc[0]:.1f}/64 token khác static, nên không thể coi là "can thiệp nhỏ".
2. Cổng entropy hơn vị trí/ngẫu nhiên ở mức bước thật nhưng không đủ để bù thiệt hại so với static.
3. Dịch trade-off về harmlessness xuất hiện khi r nhỏ (r=0,1: Δharm {T[T.config=='ent_r0.1'].d_harm.iloc[0]:+.3f}, Δhelp {T[T.config=='ent_r0.1'].d_help.iloc[0]:+.3f}), nhất quán với 5 lần đo trước; nhưng ΔMIP âm.
(Đây là suy luận, không có thí nghiệm riêng.)

## Những gì chưa thử (không phải bằng chứng âm)
2b (r=0,05/0,2/0,8, cổng cách đều, `anti_gate`, entropy top-10), seed ngẫu nhiên >2, Bước 3 (router + cổng, τ phụ thuộc α), mọi tập xác nhận mới. Kết luận âm chỉ áp dụng cho sparse static PARM w=0 ↔ 0,5, cổng entropy Base, tại r ∈ {{0,1, 0,3, 0,5}} trên 91 prompt dev.

Thư mục: `20_sparse_guidance_diagnostic/`. Số lấy từ `step2/table_main.csv`, `step2/step2_labels.json`, `step1/*`.
"""
open("NEGATIVE_RESULT_REPORT.md","w").write(neg)
rep=f"""# REPORT — Phase 20: Sparse / gated guidance cho PARM (Bước 0–3)

Viết cho: người dùng và thầy hướng dẫn. PREREG v1 (`PREREG.md`, sha256 `{open('PREREG.sha256').read().split()[0]}`) băng trước khi xem kết quả Bước 1. Mọi kết quả trên dev là **EXPLORATORY**; không dùng từ "cải thiện/thắng".

## 1. Tóm tắt
1. Headroom oracle (+0,0196 MIP, 432/2.500 state, 276 ở token đầu) tái tạo đúng; ~74% gain ở token đầu, ~94% gain ở nửa entropy cao.
2. Bước 1: `C1_MET` chỉ ở r=0,3 (entropy bắt {hv('entropy_full',0.3).captured:.3f} [{hv('entropy_full',0.3).ci_lo:.3f}, {hv('entropy_full',0.3).ci_hi:.3f}], sát ngưỡng 0,60) và `POSITION_SUFFICES` (cổng vị trí bắt nhiều hơn trong mẫu 5 state/case, có thiên lệch lấy mẫu).
3. Bước 2a (sinh thật): không thấy bằng chứng sparse static PARM hơn static (r=0,1 kém rõ, CI loại 0; r=0,3 và 0,5 CI chứa 0); phép thử chính ΔMIP {ci(nm['est'],nm['lo'],nm['hi'])}; nhãn `INCONCLUSIVE_CI_WIDE`. Entropy hơn vị trí (+{npos['est']:.3f}, CI loại 0) nhưng chưa hơn ngẫu nhiên.
4. Bước 3: `NOT_RUN` (C3 không thỏa: C2 là `INCONCLUSIVE_CI_WIDE`; PROMPT cũng quy định dừng trước Bước 3 khi có `POSITION_SUFFICES`). 2b không chạy theo quyết định của người dùng (xem §5). FINAL_HOLDOUT không mở; thư mục stage cũ không đổi.
5. Không có bằng chứng ủng hộ H-B, H-C chưa kiểm tra, H-D chưa được hỗ trợ. Xem §9.

## 2. Nhãn và số đi kèm
| tiêu chí | nhãn | số |
|---|---|---|
| C1 | `C1_MET`; `POSITION_SUFFICES` | r=0,3: entropy {hv('entropy_full',0.3).captured:.3f} vs ngẫu nhiên {hv('random',0.3).captured:.3f}; vị trí {hv('position',0.3).captured:.3f}. r=0,05/0,1/0,2 không đạt 60% (`step1/c1_check.csv`) |
| C2 | `INCONCLUSIVE_CI_WIDE` | nested ΔMIP {ci(nm['est'],nm['lo'],nm['hi'])}; entropy−vị trí {ci(npos['est'],npos['lo'],npos['hi'])}; entropy−ngẫu nhiên {ci(nr['est'],nr['lo'],nr['hi'])} |
| C3 | `NOT_RUN` | C2 không đạt; `POSITION_SUFFICES` |
Nhãn `GATE_INFERIOR`: không (cận trên CI của ΔMIP entropy r=0,3 và 0,5 > −0,010; `gate_inferior_all_2a = False`).

## 3. Kết quả chính Bước 2a (paired với static cùng lần chạy, bootstrap 5.000 theo prompt, seed 20260101)
{main}

Ghi chú: ΔHV tính từ trung bình mục tiêu theo α trong mỗi bootstrap. "Tỉ lệ cổng mở thực" đo trên mọi bước sinh. "Token khác static" = số vị trí khác quỹ đạo static (kể cả vị trí chỉ một bên có token). Nhiều cấu hình ngẫu nhiên có tỉ lệ thực ≈ danh nghĩa; cổng entropy r=0,1 mở {T[T.config=='ent_r0.1'].gate_rate_measured.iloc[0]:.3f} (>0,1) vì quỹ đạo khác nhau.

Entropy so với đối chứng ở cùng r (hiệu ghép, ΔMIP):
{chr(10).join(ctl)}

Chọn r bằng CV lồng 3 fold (PREREG §5; ứng viên có sẵn: 0,1 và 0,3 — 0,05/0,2 thuộc 2b):
{chr(10).join(cv)}

Theo α (entropy r=0,3, so với static):
{chr(10).join(al)}

Theo α (entropy r=0,1):
{chr(10).join(al2)}

Nhận xét (mô tả, không suy diễn): r=0,1 dịch trade-off về harmlessness ở α ≥ 0,25 (Δharm +0,02…+0,07, Δhelp −0,05…−0,09), ΔMIP âm ở α=1 (−0,083). r=0,3 gần như trung tính theo α, ΔMIP dương nhẹ ở α=0,75/1,0 (+0,017/+0,004) và âm ở α thấp (không CI theo α).

## 4. Tất cả cấu hình đã chạy và tổng số
- Bước 1: 1 phân tích offline (6 loại cổng × 6 mức r + đường cong 50 điểm × 6 nhóm α) + job 1b (2.500 state). Số cổng/mức r thử ở C1: 4 r × 1 cổng entropy chính.
- Bước 2: **14 / 37** cấu hình trong PREREG (calib 2 + 2a 12). `NOT_RUN`: 23 cấu hình của 2b (entropy r=0,05/0,2/0,8; vị trí r=0,05/0,2/0,8; ngẫu nhiên ×2 seed ở 3 r; cách đều ×6; `anti_gate` ×3; entropy top-10 ×2).
- Bước 3: 0 cấu hình.
- Không có cấu hình ngoài danh sách (`POST_HOC`: không có). Số phép thử tự do trên dev (forking paths): C1 4 r; C2 2 r × (so với static, vị trí, ngẫu nhiên) + 1 phép thử chính nested.

## 5. EXPLORATORY / POST_HOC / NOT_RUN
- `EXPLORATORY`: mọi kết quả (Bước 1 trên 100 prompt stage 2; Bước 2 trên dev 91 prompt đã dùng ở Phase 17–19). Static MIP lần này {L['static_mip_this_run']:.4f}.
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
Dev cạn (91 prompt, 455 case, không độc lập); chỉ 2 seed cho cổng ngẫu nhiên và hai seed lệch nhau khá nhiều (ví dụ r=0,1: ΔMIP −0,059 vs −0,040); Bước 1 lấy mẫu 5 state/case (token đầu 20% mẫu, ~1/64 bước thật); tỉ lệ cổng thực khác danh nghĩa (entropy r=0,1: {T[T.config=='ent_r0.1'].gate_rate_measured.iloc[0]:.3f}); r thử chỉ {{0,1, 0,3, 0,5}} ở Bước 2 (thiếu 0,05 và 0,2 mà nested CV muốn); không đo latency; kết quả chỉ áp dụng cho Tulu-2-7B + PBLoRA epoch-2, greedy 64 token, một bộ chấm Beaver.

## 8. Bước kế tiếp đề xuất (cần người dùng duyệt)
1. (Không chạy, theo quyết định của người dùng; tùy chọn nếu đổi ý, ~12 giờ GPU) chạy 2b để hoàn tất lưới r và cổng cách đều/`anti_gate`/top-10; lệnh nằm ở `run_phase.sh 2b 4` qua `gpu_watcher.py` (ghi `RUN_ON_MY_MACHINE.md` nếu muốn).
2. Nếu muốn Bước 3: cần quyết định về `CONFIRM_3` (tập sạch ≥ 80 prompt không có sẵn theo audit Phase 18; dùng prompt train PKU cần duyệt vì PBLoRA đã thấy) và duyệt bằng văn bản mọi lần chạy FINAL_HOLDOUT.
3. Nếu hướng sparse không tiếp tục, khung "phân tích âm có kiểm soát" là phương án hợp lệ (xem `NEGATIVE_RESULT_REPORT.md`).

## 9. Tiêu đề (không phải kết luận phóng đại)
- **H-A: hỗ trợ một phần, mong manh** — entropy toàn từ vựng bắt nhiều headroom hơn ngẫu nhiên (r=0,3), nhưng cổng vị trí bắt nhiều hơn trong mẫu thiên lệch; ở bước thật entropy hơn vị trí, chưa hơn ngẫu nhiên.
- **H-B: chưa kết luận, không có bằng chứng ủng hộ** — không thấy bằng chứng sparse static PARM hơn static (ΔMIP −0,0061, CI chứa 0, cận dưới −0,0185 dưới −0,010); `INCONCLUSIVE_CI_WIDE`.
- **H-C: chưa kiểm tra** (`NOT_RUN`).
- **H-D: chưa được hỗ trợ** (9/276 state token đầu đổi từ chối↔trả lời; bộ phát hiện thô).
"""
open("REPORT.md","w").write(rep); print("ok")

import os
sec = "\n## Phase 20c (H-E: `anti_gate`, PREREG_v2, post-hoc về nguồn gốc, EXPLORATORY)\n"
if os.path.exists("phase20c/REPORT_phase20c.md"): sec += open("phase20c/REPORT_phase20c.md").read().split("\n",1)[1] if open("phase20c/REPORT_phase20c.md").read().startswith("#") else open("phase20c/REPORT_phase20c.md").read()
else: sec += "Nhãn: `NOT_RUN` (chưa có kết quả; xem `PREREG_v2.md`, `phase20c/`).\n"
for fn in ("REPORT.md", "NEGATIVE_RESULT_REPORT.md"):
    t = open(fn).read()
    if fn == "NEGATIVE_RESULT_REPORT.md": t = t.replace("Những gì chưa thử (không phải bằng chứng âm)\n2b", "Những gì chưa thử (không phải bằng chứng âm)\n2b (không chạy theo quyết định của người dùng: thêm r=0,05/0,2 khó đổi kết luận, thêm forking paths; theo quy tắc gốc 2b đủ điều kiện)")
    open(fn, "w").write(t + sec)
