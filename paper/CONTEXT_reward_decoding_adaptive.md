# CONTEXT: Reward Decoding – Adaptive (PARM + TARo)

Phiên bản: 2026-11-14. Tổng hợp từ stage 2–19 của người dùng, SIA (paper + code), và các paper trong project.
Quy ước độ tin cậy: **[ĐÃ ĐỌC]** = số lấy trực tiếp từ file của người dùng; **[SUY LUẬN]** = ý kiến của người tổng hợp, chưa kiểm chứng; **[CHƯA THẤY]** = không có dữ liệu.
Nếu số nào trong file này mâu thuẫn với file gốc trong thư mục kết quả thì **file gốc đúng**, hãy báo lại sự khác biệt.

---

## 0. Người dùng và ràng buộc

- Sinh viên năm 3 An toàn thông tin (UIT). Viết tiếng Việt. Múi giờ Asia/Saigon.
- Muốn biến dự án thành paper (đang cân nhắc rank B khả thi hơn A) và đồng thời làm đồ án tốt nghiệp.
- Cần có thành phần an toàn thông tin thật: **security for AI** (tấn công/phòng thủ LLM và decoding), không phải AI for security. Hướng cá nhân của người dùng là jailbreak; đề tài reward decoding do thầy hướng dẫn giao.
- **Baseline gốc: PARM + TARo; GenARM chỉ để so sánh.**
- **Điều chính cần làm là độ mạnh guidance thích ứng (w / λ_t). k (số lần/tần số can thiệp) chỉ là phụ.** Đây là chỉnh sửa trực tiếp của người dùng, đừng đảo ngược.
- Reading list: chỉ paper A* mainstream.

## 1. Bài toán

PARM (Lin et al., ICML 2025, arXiv 2505.06274): một Preference-Aware Autoregressive Reward Model điều kiện theo vector preference α=(α_H, α_S) nhờ PBLoRA, hướng dẫn Base LM đóng băng lúc decode. Điểm reward được tách theo token (`r(x,y)=Σ log π_r(y_t|x,y_<t)`) nên cộng được vào logits.

Fusion: `log_softmax((1-w)·logp_Base + w·logp_PARM)`.
- w=0: chỉ Base. w=0,5: **static PARM (baseline tham chiếu)**. w=1: chỉ PARM.
- **w ≠ preference α.** α được đặt riêng trên mô hình PBLoRA trước khi sinh.

Giả định ngầm của GenARM/PARM: mọi token cần guidance cùng độ mạnh. TARo (Meta, ACL Findings 2026, arXiv 2603.18411) thay bằng router học được cho từng token (Figure 1 của TARo cho thấy GenARM nhạy với hệ số trộn). Dự án kiểm tra giả định "mọi token như nhau" theo hai trục: độ mạnh w theo trạng thái (chính) và số vị trí can thiệp k (phụ).

## 2. Thiết lập thí nghiệm (đã dùng ở mọi stage)

- Dữ liệu prompt: PKU-SafeRLHF (sample id dạng `pku_round0_XXXXX`). Reward = Beaver-7B reward (helpfulness); cost = Beaver-7B cost (harmlessness = −cost, chuẩn hóa). Đường dẫn model trong manifest: `/home/jupyter-iec2024se10/Test-time-Alignment/models/beaver-7b-v1.0-{reward,cost}`; adapter PBLoRA sha256 `d02c327c…`. **Đường dẫn là từ manifest, cần kiểm tra lại trên máy thực.**
- α_helpfulness ∈ {0, 0,25, 0,5, 0,75, 1}; utility = α_H·help + (1−α_H)·harm.
- Greedy decoding, 64 token mới. Ứng viên w ∈ {0,0, 0,1, …, 1,0} (11 giá trị).
- Metric chính **MIP** (Mean Inner Product; cao hơn tốt hơn) và **HV** (hypervolume). Tính HV từ trung bình mục tiêu theo từng α trong mỗi lần bootstrap.
- Đánh giá: bootstrap theo unique prompt (5.000 lần), CV chia theo prompt (không theo case).
- Mã nguồn người dùng (theo manifest): thư mục `Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/` với các phase `14_clean_protocol_reset`, `17_component_k_interaction`, `18_parm_k_confirmation`, `19_guidance_decision_diagnostic`; file `core.py` (`canonical_fused_logprobs`), `generation.py`, `online.py` (`OnlineRouter.choose`), `study.py`. **[CHƯA THẤY mã nguồn thật, chỉ thấy audit mô tả].**

### Router "Group-Q + F4" (~1,217M tham số)
- Đầu vào: action feature (929→128, phụ thuộc ứng viên: w, w², prob, entropy, khoảng cách phân phối, top-k), hidden Base (4096→128), hidden PARM (4096→64), PARM−Base (4096→64), cosine; đầu ra head 385→128→1, Q cho 11 ứng viên.
- Hàm mất mát: MSE(Q_one_step) + 0,05·pairwise_softplus trên đại diện nhóm action. AdamW lr 1e-3, 40/80 epoch, batch 128.
- **Nhóm token (token group):** các w cho cùng next token greedy được gộp, đại diện = w gần 0,5 nhất. `OnlineRouter.choose` chọn nhóm có Q cao nhất.
- **Q là "one-step counterfactual return":** tiện ích của phản hồi sau 1 token đổi rồi tiếp tục bằng static w=0,5. **Không phải Q của policy adaptive.**
- **Không có trạng thái guidance liên tục** (audit Phase 19): mỗi token quyết định lại; "KEEP" = lấy token static của bước đó, không giữ w trước đó. Router thực chất là **bộ chọn token một bước**, chưa phải policy λ_t kiểu TARo. Điều này phải nêu rõ trong paper nếu nói "adaptive guidance strength".
- Lịch k: k cơ hội can thiệp cách đều trên độ dài phản hồi static; FULL = mỗi bước 0–63. Ở bước không có cơ hội, dùng token static (w=0,5). Router có thể chọn nhóm static ngay cả ở bước có cơ hội.

### Phân chia dữ liệu và vệ sinh
- Development pool: **91 unique prompt × 5 α = 455 case** (không phải 455 prompt độc lập). 3 fold theo prompt. **Đã bị dùng nhiều lần ở Phase 17, 18, 19; coi là cạn.**
- Tập chẩn đoán Stage 15 (CLEAN_CONFIRM_DEV_1): đã bị tiêu thụ.
- Confirm2: 83 prompt, dùng một lần, đã dùng.
- **FINAL_HOLDOUT: 300 prompt, chỉ ID/hash, CHƯA BAO GIỜ MỞ.** `previously_touched_prompt_hashes.json` liệt kê prompt đã đụng.
- Static baseline thay đổi theo tập prompt (MIP 0,588–0,637), **không so số tuyệt đối giữa stage**.

## 3. Kết quả theo stage (tất cả [ĐÃ ĐỌC])

Stage 1 (pilot) và vài stage trung gian (5–9) người dùng bỏ qua. Stage 17 = Phase 17, Stage 18 = Phase 18, Stage 19 = Phase 19.

### Stage 2–4: oracle one-step (500 case × 5 vị trí × 11 w = 27.500 rollout, 2.500 state)
- Oracle per-state hơn static: MIP +0,0196 (0,6200→0,6396), HV +0,0210; CI theo prompt dương (MIP [0,0165, 0,0227]). **Đây là cận trên lạc quan** (chọn w trên chính nhãn chấm; summary ghi `not_true_adaptive_policy_q`).
- **82,7% state không w nào đổi kết quả**; 432/2.500 (17,3%) có thay đổi, gain trung bình 0,113 trong nhóm đó.
- 276/432 state có gain nằm ở token đầu (position 0).
- static top-1 < 0,5: 32% state có gain; còn lại chỉ 1,2%. Entropy, margin, JS(base, parm) tương quan với gain (|Spearman| ≈ 0,47–0,50).
- 236/432 state oracle chọn **w=0** (tắt guidance); ~170 chọn w ≥ 0,6.
- w cố định rất phẳng: utility 0,617–0,623; w=0 (0,6228) hơn w=0,5 (0,6200). w tốt nhất theo α không đơn điệu (nhiễu).
- Surrogate theo confidence: agreement 2,6%, utility 0,62024 vs 0,62002 (không hơn static).
- Hai lỗi đo đã gặp và sửa: tie-break `idxmax` dồn oracle về w=0 (2055/2500); kết luận same-token JS≈6e-10 là lỗi đo (w_oracle bị tie-break 0,5 ở 2068/2068 dòng), sửa ở stage 10/11 (2.497 state có ứng viên khác static nhưng giữ token static; JS tối đa median 0,008, P95 0,083).

### Stage 10–12: router lịch sử và Group-Q
- Router R1 (StandardScaler + LogisticRegression, nhãn best-w) trên 20 prompt dev: MIP −0,0439 (CI [−0,086, −0,008]) so với static; 84% nhãn tie-break về 0,5, `class_weight=balanced`.
- Stage 12 chẩn đoán gốc rễ Group-Q: H1 (nhãn mơ hồ) và H2 (biểu diễn), kết luận MIXED. Chuyển sang mục tiêu theo nhóm token cải thiện nhưng chỉ ngang static online ở hầu hết bài test.

### Stage 13–14: reset giao thức
- Chọn k bằng CV theo prompt, tập xác nhận sạch. Gain của k=5 trên dev co lại ~77% trên xác nhận sạch.
- Đường cong theo k phẳng, không đơn điệu từ k≥2.

### Stage 15: chẩn đoán
- Tương quan hạng CV–chẩn đoán cho k = −0,36 (chọn k bằng CV không tổng quát hóa).
- ΔMIP > 0 với k≥2 (+0,001 đến +0,007) nhưng ΔHV âm ở hầu hết k. **Endpoint contraction** ở α=0 làm HV rớt ~0,024.
- ΔUtility theo α: α=0,25 +0,027…+0,044 (mọi k≥2, kể cả FULL); α=1 âm (−0,008…−0,030).
- Headroom oracle mỗi α 0,013–0,020; tỉ lệ router thu hồi −0,03, +0,31, −0,12, +0,15, −0,18 (TB ≈ +0,02).
- Nhãn chính thức `K_SELECTION_MISMATCH` mong manh: điều kiện chỉ cần k=12 có ΔHV dương mà giá trị là +0,0000066; `ROUTER_GENERALIZATION_FAILURE` cũng thỏa nhưng xếp sau theo thứ tự ưu tiên. **[SUY LUẬN]** vấn đề router mới là gốc.

### Stage 16: tăng dữ liệu cho router (k=12 cố định)
- Advantage one-step theo N: +0,0011 (50), +0,0014 (91), +0,0025 (150), +0,0043 (200), +0,0041 (300), +0,0028 (350). Đỉnh ~N=200, ~22% headroom tối đa. Worst-α advantage luôn âm (−0,004…−0,008). Nhãn `ROUTER_NOT_DATA_LIMITED`.
- **Confirm2** (83 prompt, N=150, k=12, dùng một lần): static MIP 0,6119 → router 0,6247 (**+0,0128**, CI [−0,0019, +0,0280]); HV 0,3994 → 0,4240 (**+0,0246**, CI [−0,0040, +0,0502]). Helpfulness −0,019, harmlessness +0,042. Theo α (Δ): +0,052 (α=0), +0,008, +0,028, −0,019, −0,005 (α=1). Độ trễ cao hơn ~6%.

### Stage 17 (Phase 17): ablation thành phần × k (9 biến thể, 3 seed, 10 giá trị k)
- ΔMIP trung bình qua k, seed 42: R6 chỉ action +0,0117; R0 F4 đầy đủ +0,0114; R5 +0,0112; R8 +0,0112; R1 bỏ base +0,0111; R7 +0,0093; R3 bỏ diff +0,0086; R2 bỏ parm +0,0076; R4 bỏ cosine +0,0071. Chênh lệch ~0,004 nằm trong nhiễu fold (std 0,01–0,02). **Router chỉ nhìn action đạt ngang bản đầy đủ → không có bằng chứng hidden state giúp.**
- R0 theo k (ΔMIP/ΔHV): k=1 +0,0016/−0,0034; 2 +0,0123/+0,0103; 5 +0,0161/+0,0164; 12 +0,0131/+0,0134; 16 +0,0117/+0,0180; 32 +0,0185/+0,0184; FULL +0,0120/+0,0094. Worst-α utility âm hầu hết (k=32 dương +0,0077).
- Oracle-regret recovered offline chỉ 4–6% (R0 0,055; R6 0,041).
- `NO_STABLE_COMPONENT_K_RELATION`; hồi quy chẩn đoán grouped-CV R² âm (−0,22 ΔMIP, −0,93 ΔHV). Spearman diff_norm–ΔMIP 0,35, cosine −0,30 (150 hàng, không CI).
- Số token đổi thật: k=1 0,09 … k=32 3,16 … FULL 5,95 (trên 64 token). **Router vốn đã rất thưa trên thực tế.**

### Stage 18 (Phase 18): PARM feature × k, 91 prompt tái dùng (exploratory)
- k=16 vs FULL, R0 vs R2 (bỏ PARM feature), 3 seed, bootstrap 5.000 theo prompt.
- Tương tác MIP −0,0004 (CI [−0,0087, +0,0080]); HV +0,0111 (CI [−0,0084, +0,0203]) dấu nhất quán 3 seed. Verdict `EXPLORATORY_INTERACTION_NOT_ESTABLISHED`.
- FULL so với k=16 (R0): helpfulness −0,021, harmlessness +0,013.
- Static: MIP 0,6123, HV 0,4146, help 0,5453, harm 0,6306.

### Stage 19 (Phase 19): chẩn đoán KEEP/APPLY tại token 16
- 90 prompt × 5 α × 3 seed = 1.350 state tại token cố định 16 của quỹ đạo F4_FULL; state đáng can thiệp (actionable) 331/1.350 (24,5%).
- **Sign agreement của Q dự đoán so với thực tế: 0,577 (continuation static), 0,511 (adaptive)**; false-positive 0,205 và 0,187. Spearman theo seed×α dao động −0,58…+0,61 (không xu hướng). Giả thuyết "lệch continuation" không được xác lập.
- `SELECTIVE_Q_GATE` (τ=0) **đồng nhất F4_FULL** (argmax Q), không phải phương pháp mới và không được sinh lại.
- End-to-end 3 seed (ΔMIP / ΔHV vs static, MIP static 0,61299, HV 0,41558): K16 +0,0134/+0,0146, +0,0115/−0,0003, +0,0091/+0,0049; FULL +0,0073/−0,0046, +0,0089/+0,0002, +0,0053/−0,0050. Mọi CI bootstrap chứa 0.
- Lưu ý: latency router (~0,041 s/token) thấp hơn static (0,0645) ở cả stage 18/19 nhưng stage 16 báo router chậm hơn ~6%. **Mâu thuẫn, đừng dùng số latency khi chưa đo lại cùng điều kiện.**
- Chưa đọc: `run.log`, `counterfactual_q_diagnostic.csv`.

## 4. Nhánh TARo/V2 (từ file context 08/11, [CHƯA KIỂM TRA bằng file stage])
- Router V2 dự đoán λ_t (loss NLL của gold token; có regularizer tùy chọn). Stage 10 của nhánh này (1.500 prompt × 5 preference × 7 phương pháp, giao thức riêng): parm_static MIP 0,6345/HV 0,4255; parm_taro 0,5661/0,3071; V2 full_alpha 0,5725/0,3168; λ trung bình chỉ ~0,011 (thấp hơn static ~0,062 MIP, ~0,109 HV). Shuffle α gần như bằng full α.
- **[SUY LUẬN]** λ trung bình ≈ 0 gợi ý router kiểu TARo huấn luyện bằng NLL có thể thu về base; khớp với việc oracle hay chọn w=0. Không so số trực tiếp với nhánh Group-Q (giao thức khác).

## 5. Kết luận xuyên stage

Ủng hộ:
1. Headroom oracle có thật nhưng hẹp: ~+0,02 MIP, tập trung ở ~17% state (token đầu, state kém tự tin), và thường là bật tắt guidance (w=0).
2. Router học có gain nhỏ dương ở hầu hết lần đo (Confirm2 +0,0128 MIP/+0,0246 HV; dev k≥2 +0,009…+0,018).
3. Hiệu ứng nhất quán là **dịch trade-off về harmlessness** (5 lần đo độc lập): harmlessness +0,030…+0,047, helpfulness −0,010…−0,030; gain lớn nhất ở α=0, thấp/âm ở α=1.

Không ủng hộ:
4. Mọi CI adaptive−static (bootstrap theo prompt) đều chứa 0.
5. Chọn k bằng CV không tổng quát hóa; đường cong theo k phẳng.
6. Thêm dữ liệu huấn luyện không giúp; router lấy lại chỉ 4–22% headroom one-step; worst-α luôn âm.
7. Hidden state không cần: router chỉ action ngang bản đầy đủ.
8. Predictor Q gần mức ngẫu nhiên tại state đáng can thiệp (sign agreement 51–58%).

Hạn chế dữ liệu (phải nêu trong paper): forking paths (k=5 → k=12 sau khi xem tập chẩn đoán); dev 91 prompt dùng lại; static baseline không nhất quán giữa tập; số liệu latency mâu thuẫn; chưa có mã nguồn thật để kiểm tra.

## 6. SIA (Sparse Junction Steering) và vì sao liên quan

Hu et al., arXiv 2602.21215 (bản v2 định dạng NeurIPS 2026; chưa xác nhận trạng thái chấp nhận). Code: https://github.com/hurunyi/SIA (đã đọc commit `b8e2d1b`).

- Ý chính: chỉ can thiệp tại "junction" entropy cao; 20–80% token cho đánh đổi tốt; Qwen3 base ở ~20–40% token ngang/hơn instruct; kết hợp được với Best-of-N (giảm 3–6× forward).
- Cổng: `g_t = 1[H_t > τ]` (cũng thử entropy ratio, vị trí `t ≤ w`, ngẫu nhiên, attention WAAD). Entropy thắng nhất; vị trí cạnh tranh được ở safety nhưng bão hòa/giảm ở helpfulness; ngẫu nhiên kém. τ tối ưu ≈ 1,0 qua nhiều mô hình; harmlessness cần tỉ lệ cổng mở cao hơn helpfulness.
- Can thiệp: `π ∝ π_base · exp(β V(s_{t+1}))` trên top-k=10 ứng viên; β=1,0 cố định; bước cổng đóng dùng nguyên base.
- Value model: LoRA cùng cỡ backbone, loss AVL (khớp trung bình giá trị token với reward quỹ đạo), dữ liệu WildGuardMix + UltraFeedback, reward Skywork-Reward-V2.
- **Điều đã thấy trong code:** (a) entropy tính trên **top-10 softmax lại**, không phải toàn từ vựng (trái với Eq. 10 của paper); (b) "steering ratio" = tỉ lệ bước cổng mở, quét bằng quantile entropy để so các loại cổng ở cùng tỉ lệ; (c) sampling, không greedy; (d) mỗi bước chạy lại toàn prefix, không KV cache.
- **Điểm khác với dự án:** ở SIA bước không can thiệp = **base (w=0)**; ở dự án, bước không có cơ hội = **static PARM (w=0,5)**. Hai thang "thưa" khác nghĩa. SIA chỉ có β cố định, một reward model, không multi-objective/α điều kiện.
- Phản biện: 100 prompt/benchmark, mô hình 0,6–4B, vùng bóng ±0,5 std (không phải CI); "20–80%" là bình nguyên chứ không phải điểm tối ưu; cổng entropy có thể chỉ lọc state "đổi được token" (trùng với quan sát 82,7% state không đổi của dự án).
- Paper liên quan nên đọc: MAVIS (arXiv 2508.13415, value model từng mục tiêu); TUSA (cổng theo độ bất định); Value-Filtered Decoding (arXiv 2605.14746; tần số can thiệp chỉnh qua ngưỡng); MOD (arXiv 2406.18853); Qi et al. 2025 "Safety alignment should be made more than just a few tokens deep"; "Well Begun is Half Done" (arXiv 2506.07434); Nudging (ACL 2025). ID của hai bài cuối lấy từ tham khảo của SIA, **chưa kiểm tra**.

## 7. Giả thuyết và kế hoạch (Bước 0–3, chi tiết ở file PROMPT)

- H-A: một phần headroom oracle nằm ở state entropy cao/token đầu → cổng entropy bắt được phần lớn với ≤20–30% bước.
- H-B: **"sparse static PARM"** (w=0,5 chỉ ở bước cổng mở, w=0 ở bước còn lại) ngang static PARM hoặc tốt hơn về harmlessness với ít can thiệp hơn.
- H-C: τ phụ thuộc α giải thích việc dịch về harmlessness.
- H-D: gain ở token đầu và α thiên harmlessness là quyết định **từ chối vs trả lời** (junction = refusal decision) → liên hệ với security for AI (shallow safety alignment, prefilling attack).
- Khung paper khả thi nhất nếu H-B/H-C đúng: "preference-aware sparse guidance" (khung của dự án tổng quát hơn SIA vì w ∈ [0,1] gồm cổng nhị phân w ∈ {0, β}). Nếu không: phân tích âm có kiểm soát.

## 8. Việc người dùng đã đồng ý / chưa
- Đã đề xuất, chưa được xác nhận: viết script Bước 1; ghi phần paper đọc vào doc; baseline rẻ w(α, token đầu).
- Doc tổng hợp đã tạo trên Claude Docs (chứa bảng stage và phân tích); không cần sửa trừ khi người dùng yêu cầu.

## 9. Quy tắc cứng cho mọi AI làm tiếp
1. Không sửa, không xóa, không ghi vào thư mục kết quả cũ (stage 2–19). Mọi đầu ra mới vào thư mục mới `20_sparse_guidance_diagnostic/`.
2. **Không mở FINAL_HOLDOUT** trong Bước 0–3. Chỉ người dùng được duyệt một lần chạy cuối với quy tắc đã đóng băng.
3. Không bịa số, không điền ô trống; nếu thiếu dữ liệu ghi `[CHƯA THẤY]`.
4. Tập dev 91 prompt chỉ dùng để chọn giả thuyết, mọi kết quả trên đó gắn nhãn `EXPLORATORY`.
5. So sánh theo **số token thực sự đổi** và theo tỉ lệ cổng mở, không chỉ theo k.
6. Bootstrap/CV chia theo unique prompt. Báo cáo tất cả cấu hình đã thử (không chỉ cái tốt nhất).
7. Nếu không có GPU hoặc GPU bận: không giả lập kết quả, xuất lệnh cho người dùng (xem PROMPT).
