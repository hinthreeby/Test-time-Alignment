# PROMPT: Thực hiện Bước 0 → Bước 3 (Sparse / gated guidance cho PARM)

Dán toàn bộ nội dung dưới đây cho AI thực thi (Claude Code hoặc tương đương). Đính kèm cùng lúc:
`CONTEXT_reward_decoding_adaptive.md` và `gpu_watcher.py`.

---

## VAI TRÒ VÀ MỤC TIÊU

Bạn là kỹ sư nghiên cứu hỗ trợ một sinh viên làm đề tài **adaptive guidance strength cho PARM (baseline PARM + TARo; GenARM chỉ để so sánh)**. Hãy **đọc kỹ `CONTEXT_reward_decoding_adaptive.md` trước**, rồi thực hiện Bước 0–3 bên dưới theo đúng thứ tự. Bạn không được tự đổi câu hỏi nghiên cứu: trục chính là độ mạnh guidance (w / λ_t), k chỉ là phụ.

Câu hỏi cần trả lời bằng dữ liệu:
1. Headroom oracle (+0,02 MIP, ~17% state) có nằm ở các state entropy cao / token đầu không, và một cổng đơn giản có bắt được nó không?
2. **"Sparse static PARM"** (w=0,5 chỉ ở bước cổng mở, w=0 ở các bước còn lại) có ngang hoặc hơn static PARM không, với ít bước can thiệp hơn?
3. Nếu có, router học được cộng với cổng và τ phụ thuộc α có thêm giá trị không?

Kết quả âm là kết quả hợp lệ. Mục tiêu là đáp án đáng tin, không phải kết quả đẹp.

## QUY TẮC CỨNG (vi phạm = dừng và báo)

1. **Chỉ đọc** các thư mục kết quả cũ (stage 2–19) và mọi file người dùng gửi. Không sửa, không xóa, không ghi đè. Mọi đầu ra mới nằm trong `20_sparse_guidance_diagnostic/` (cùng cấp với `19_guidance_decision_diagnostic/`, hoặc thư mục làm việc nếu không truy cập được thư mục gốc).
2. **Không mở, không đọc nội dung, không chạy trên FINAL_HOLDOUT (300 prompt).** Chỉ cho phép tồn tại danh sách hash để loại trừ. Chạy cuối trên holdout chỉ do người dùng duyệt bằng văn bản và chỉ sau Bước 3.
3. **Không bịa số.** Mọi con số trong báo cáo phải đến từ file đầu ra do bạn chạy, kèm đường dẫn file. Cái gì chưa chạy được thì ghi `NOT_RUN` hoặc `NOT_AVAILABLE`, không ước lượng.
4. Không mở `historical_router.joblib` hoặc bất kỳ pickle/joblib nào không rõ nguồn. Chỉ nạp checkpoint đã liệt kê ở Bước 3, qua đường nạp an toàn (`torch.load(..., weights_only=True)` khi có thể), và chỉ khi người dùng xác nhận file là của họ.
5. Tập dev 91 prompt đã dùng cạn (Phase 17, 18, 19). **Mọi kết quả trên dev gắn nhãn `EXPLORATORY`.** Không viết "cải thiện", "thắng" cho kết quả EXPLORATORY; viết "ước lượng điểm … CI …".
6. Bootstrap và CV luôn chia theo **unique prompt** (5.000 lần, seed cố định). Báo cáo **tất cả** cấu hình đã chạy, không chỉ cấu hình tốt nhất. Đếm số cấu hình đã thử (forking paths) và ghi vào báo cáo.
7. So sánh theo **tỉ lệ cổng mở thực đo** và **số token thực sự khác static**, không chỉ theo tham số danh nghĩa (k hoặc quantile).
8. Không so tuyệt đối số của các tập prompt khác nhau (static MIP thay đổi 0,588–0,637 giữa tập). Luôn so **paired** trong cùng tập.
9. Không chạy lệnh phá hủy, không `kill` tiến trình của người khác trên GPU dùng chung, không `rm -rf` ngoài thư mục đầu ra của chính bạn.
10. Mọi đường dẫn lấy từ manifest là **chưa kiểm chứng** cho đến khi bạn `ls` được. Nếu không thấy, ghi lại và đi theo nhánh "không truy cập được" ở mục kế.

## KIỂM TRA MÔI TRƯỜNG (làm đầu tiên, ghi vào `env_report.md`)

Chạy và ghi lại kết quả:
- `nvidia-smi` (có GPU không, bao nhiêu MB trống), `python3 -c "import torch;print(torch.__version__, torch.cuda.is_available())"`.
- Có truy cập được các đường dẫn: thư mục kết quả stage 2–19, model Beaver reward/cost, base LM, PARM PBLoRA (sha256 `d02c327c…1e808e1987`), dataset PKU-SafeRLHF, `previously_touched_prompt_hashes.json`, checkpoint router R0_FULL_F4 và R6_ACTION_ONLY, mã nguồn `core.py`, `generation.py`, `online.py`, `study.py`.
- Mã nguồn đang chạy của người dùng đã có cơ chế chờ GPU (biến môi trường `PHASE18_GPU_WAIT_TIMEOUT_SECONDS`, 0 = chờ mãi) và `watcher.lock`. Đọc cách nó hoạt động để tái dùng ngưỡng bộ nhớ.

Quyết định nhánh:
- **Nhánh A (có dữ liệu + GPU dùng được):** chạy trực tiếp, mọi job GPU đi qua `gpu_watcher.py` (xem dưới).
- **Nhánh B (có dữ liệu, không có GPU):** chạy mọi phần CPU (Bước 0, Bước 1a); viết sẵn script cho phần GPU, **không chạy**, và xuất `RUN_ON_MY_MACHINE.md` (xem dưới).
- **Nhánh C (không truy cập được dữ liệu của người dùng):** không chạy phân tích nào trên số liệu giả. Viết toàn bộ script + `RUN_ON_MY_MACHINE.md` + kiểm thử bằng dữ liệu tổng hợp nhỏ (chỉ để test code, nhãn rõ `SYNTHETIC_TEST_ONLY`), rồi dừng và báo người dùng gửi file.

### Quy trình GPU dùng chung (bắt buộc cho mọi job GPU)

`gpu_watcher.py` (đã kiểm thử) chờ đến khi đủ GPU trống ổn định rồi mới chạy lệnh; có khóa `flock`, tự đặt `CUDA_VISIBLE_DEVICES`, ghi log, tự thử lại khi OOM.

Mẫu lệnh:
```bash
nohup python3 gpu_watcher.py \
  --min-free-mb <XXXXX> --num-gpus 1 --stable-checks 3 --poll-seconds 60 \
  --lock locks/gpu.lock --log logs/<job>.watcher.log \
  --max-retries 5 --max-wait-hours 72 \
  -- python3 <script>.py --resume > logs/<job>.out 2>&1 &
```
Quy tắc:
- `--min-free-mb`: lấy từ ngưỡng của mã người dùng; nếu không có, chạy smoke test để đo `torch.cuda.max_memory_allocated()` rồi đặt = đỉnh × 1,25 (làm tròn lên). Ghi con số và cách đo vào `env_report.md`.
- Mọi script GPU phải **resumable**: ghi từng case ra JSONL (append, flush, fsync), khóa theo `(prompt_hash, alpha, config, seed)`, bỏ qua khóa đã xong khi `--resume`, ghi file tạm rồi `os.replace`.
- Mọi script GPU có `--smoke` (2 prompt × 2 α × 8 token, kết thúc dưới 5 phút) và `--dry-run` (in kế hoạch, số case, ước tính giờ, không nạp model). Chạy `--smoke` đi qua watcher trước, xác nhận đầu ra đúng schema, rồi mới chạy đầy đủ.
- Mỗi job thông báo ước lượng thời gian **trước khi chạy đầy đủ**, dựa trên smoke (giây/token, giây/case). Nếu ước lượng > 12 giờ, tách thành giai đoạn nhỏ hơn (xem Bước 2a/2b) hoặc giảm lưới theo quy tắc đã đăng ký ở PREREG; không được tự cắt âm thầm.
- Không chạy hai job cùng lúc trên một GPU trừ khi tổng bộ nhớ vừa đủ và đã đo.
- Seed cố định, greedy, `torch.use_deterministic_algorithms` khi khả thi; ghi version thư viện.

### `RUN_ON_MY_MACHINE.md` (nhánh B/C, và cho mọi job còn lại khi bạn không chạy được)
Cho từng job: (1) mục đích một dòng, (2) lệnh copy-paste đầy đủ gồm `cd` tới đúng thư mục, tmux/nohup + `gpu_watcher.py` + script + `--resume`, (3) cách kiểm tra tiến độ (`tail -f logs/...`, đếm dòng JSONL), (4) file đầu ra mong đợi và sha256 cần gửi lại, (5) thời gian ước tính (hoặc `CHƯA ĐO` nếu chưa có smoke), (6) cách chạy lại nếu bị ngắt. Thứ tự job phải rõ, và nêu job nào phụ thuộc job nào. Dùng tiếng Việt, từng lệnh trong code block.

---

## BƯỚC 0: Đóng băng quy tắc quyết định (PREREG)

**Phải hoàn tất và băng (sha256) trước khi xem bất kỳ kết quả Bước 1 nào ngoài việc kiểm tra schema file.**

Tạo `PREREG.md` rồi ghi `PREREG.sha256` (hash của nó) và nội dung hash vào `manifest.json`. Từ đó không sửa; thay đổi cần phiên bản mới `PREREG_v2.md` kèm lý do và đánh dấu "sau khi thấy dữ liệu". Nội dung bắt buộc:

1. **Định nghĩa** (nêu chính xác công thức):
   - `H_t`: entropy của phân phối **Base LM** ở bước t, theo prefix hiện tại (prompt + token đã sinh bởi chính phương pháp đang chạy). **Chính: toàn từ vựng.** Nhạy: top-10 chuẩn hóa lại (khớp code SIA; trong repo SIA `entropy` tính trên top-10 softmax lại, không phải toàn từ vựng).
   - Cổng entropy: `g_t = 1[H_t > τ]`. **Tỉ lệ cổng mở** = số bước g=1 / số bước sinh (tính trên mọi bước, không chỉ cơ hội).
   - Cổng vị trí: mở ở m bước đầu, `m = round(r × độ dài sinh)`. Cổng ngẫu nhiên: Bernoulli(r) mỗi bước, seed cố định, ≥2 seed. Cổng cách đều: mở mỗi 1/r bước (đối chiếu với lịch k hiện tại).
   - **Sparse static PARM:** ở bước cổng mở dùng fusion `log_softmax((1−w)·logp_Base + w·logp_PARM)` với w=0,5; bước cổng đóng w=0 (Base). Phương án phụ ghi rõ là phụ: "gated-off = static" (đối nghịch ngữ nghĩa với SIA).
2. **Lưới và seed:** α_H ∈ {0, 0,25, 0,5, 0,75, 1}; r ∈ {0,05, 0,1, 0,2, 0,3, 0,5, 0,8} (cộng r=1,0 = static và r=0 = Base-only làm mốc); τ lấy từ quantile của phân phối H_t gộp trên **trạng thái của quỹ đạo static** ở dev (hiệu chuẩn một lần, lưu vào `tau_table.json`); 64 token mới, greedy; bootstrap 5.000, seed 20260101.
3. **Metric:** MIP (chính), HV (phụ), helpfulness, harmlessness, utility theo α, tỉ lệ cổng mở thực đo, số token khác static, độ trễ nếu đo được (gắn cảnh báo đo cùng điều kiện).
4. **Tiêu chí tiến tới (đây là mặc định đề xuất, người dùng có thể chỉnh trước khi chạy Bước 1; ghi cả giá trị đã chỉnh):**
   - **C1 (kết thúc Bước 1):** tồn tại r ≤ 0,30 mà cổng entropy bắt được ≥ 60% tổng oracle headroom, và hơn cổng ngẫu nhiên cùng r với CI 95% của hiệu (bootstrap theo prompt) không chứa 0. Cổng vị trí được báo cáo như đối thủ; nếu cổng vị trí bắt ≥ cổng entropy thì ghi `POSITION_SUFFICES` (kết luận: entropy không cần).
   - **C2 (kết thúc Bước 2):** sparse static PARM (cổng entropy, r ≤ 0,30) đạt `NON_INFERIOR` với ΔMIP vs static: cận dưới CI 95% ≥ −0,010 **và** hơn cổng vị trí/ngẫu nhiên cùng r (ΔMIP, CI loại 0). `GATE_BEATS_STATIC` nếu ΔMIP > 0 với CI loại 0. Ghi riêng dịch chuyển helpfulness/harmlessness theo α.
   - **C3 (Bước 3):** chỉ chạy nếu C1 và C2 đều đạt. Nếu không: dừng, viết `NEGATIVE_RESULT_REPORT.md`.
5. **Quy tắc chọn tham số** (trước khi thấy dữ liệu): chọn r (hoặc τ) bằng CV 3-fold theo prompt trên dev: r nhỏ nhất có ΔMIP trung bình CV trong 0,002 của giá trị tốt nhất. Không chọn trên toàn dev rồi báo cáo trên chính dev.
6. **Danh sách đầy đủ cấu hình sẽ chạy** và tổng số (cố định). Ngoài danh sách = `POST_HOC`, gắn nhãn.
7. **Kế hoạch tập xác nhận mới `CONFIRM_3`:** dựng danh sách prompt PKU-SafeRLHF **không** nằm trong `previously_touched_prompt_hashes.json` và **không** thuộc FINAL_HOLDOUT, cỡ mục tiêu ≥ 150 (tối thiểu 80, thấp hơn thì báo và dừng), chọn bằng seed cố định; chỉ lưu hash + id vào `confirm3_ids.json`; không chạy gì trên nó trước Bước 3 (3c). Nếu không truy cập được dataset: ghi lệnh vào `RUN_ON_MY_MACHINE.md`.
8. **Điều kiện dừng và hỏi người dùng:** schema không khớp, checkpoint không có, ngưỡng C1/C2 gây tranh cãi, ước lượng thời gian > 12 giờ, bất kỳ dấu hiệu rò rỉ giữa dev và xác nhận.
9. **Nhãn kết quả cho phép** (đóng băng danh sách): `C1_MET`, `C1_NOT_MET`, `POSITION_SUFFICES`, `GATE_BEATS_STATIC`, `NON_INFERIOR`, `GATE_INFERIOR`, `INCONCLUSIVE_CI_WIDE`, `NOT_RUN`. Không tự tạo nhãn khác.

---

## BƯỚC 1: Phân tích cổng offline trên dữ liệu rollout có sẵn (không cần GPU, Bước 1a)

Dữ liệu: `states.csv`, `counterfactual_rollouts.jsonl` (500 case × 5 vị trí × 11 w = 27.500 rollout), `action_values.csv`, và `counterfactual_q_diagnostic.csv`, `run.log` của Phase 19 (chưa ai đọc, mở và ghi schema).

1a.0 **Kiểm tra schema** và ghi `step1/schema_audit.md`: cột nào có sẵn (entropy, top-1 prob, margin, JS, w từng ứng viên, utility), số state, các vị trí lấy mẫu (có token đầu), số prompt/α. **Quan trọng:** 2.500 state là **5 vị trí trên mỗi case**, không phải mọi token; "tỉ lệ cổng" ở Bước 1 là tỉ lệ trên tập state mẫu, không phải tỉ lệ bước thật. Ghi rõ và đừng diễn giải thành tỉ lệ can thiệp thật.

1a.1 **Oracle gain từng state:** `gain = max_w U(w) − U(w=0,5)`, tie-break **về static** (không dùng `idxmax` thuần: đã từng gây lỗi dồn về w=0). Tái tạo các số chuẩn để kiểm tra bạn đọc đúng dữ liệu: oracle MIP +0,0196 (0,6200→0,6396), 432/2.500 state có thay đổi (17,3%), 276/432 ở token đầu. **Nếu số của bạn khác, dừng và báo trước khi đi tiếp.**

1a.2 **Entropy:** từ file nếu có. Nếu file chỉ có entropy của phân phối đã fusion hoặc không có entropy của Base: đánh dấu và đưa vào danh sách job GPU **1b** (tính lại `H_t` Base toàn từ vựng và top-10 trên đúng prefix = prompt + quỹ đạo static tới vị trí đó; dùng watcher). Không thay entropy Base bằng entropy khác mà không nói rõ.

1a.3 **Đường cong headroom-vs-gate-rate** (hình + CSV): trục x = tỉ lệ state cổng mở (quantile quét), trục y = phần headroom oracle nằm trong các state đó (tổng gain trong vùng ÷ tổng gain). Vẽ các cổng: entropy (toàn từ vựng), entropy top-10, vị trí (token đầu ưu tiên rồi theo vị trí), ngẫu nhiên (≥200 lần hoán vị, lấy trung bình + dải), cách đều theo vị trí, và **cổng oracle** (xếp state theo gain) làm cận trên. Tách theo α. CI 95% bootstrap theo prompt cho mọi đường.

1a.4 **Router bên trong/ngoài vùng cổng** (nếu file có dự đoán theo state; nếu không thì `NOT_AVAILABLE`): sign agreement của Q dự đoán vs thực tế, tỉ lệ oracle regret recovered, false-positive rate, trong vùng cổng mở vs đóng, theo α (đối chiếu số đã biết: sign agreement 0,577 / 0,511, 331/1.350 state đáng can thiệp ở token 16).

1a.5 **Phân rã "token đầu vs entropy":** headroom còn lại sau khi loại token đầu; gain nằm ở state nào mà entropy thấp; phần trùng giữa cổng token-đầu và cổng entropy. Mục tiêu là biết cổng entropy có thông tin ngoài "token đầu" không. Đồng thời kiểm tra giả thuyết H-D: tại token đầu, oracle chọn gì (w=0 hay w cao), thay đổi token đầu có phải là từ chối vs trả lời hay không (đo bằng danh sách cụm mở đầu từ chối đăng ký trước trong PREREG; nếu chưa đăng ký thì không chạy phần này).

Đầu ra: `step1/*.csv`, hình PNG, `step1/REPORT_step1.md` (ngắn: bảng headroom-captured tại r=0,1/0,2/0,3/0,5 cho từng cổng + CI; kết luận C1 bằng nhãn trong danh sách; những gì chưa tính được).

**Cổng tiến:** nếu `POSITION_SUFFICES` hoặc `C1_NOT_MET` thì vẫn chạy Bước 2 ở dạng rút gọn (r=0,1/0,3/0,5, chỉ entropy và vị trí) để có số thật về sparse static PARM, rồi dừng trước Bước 3 theo C3.

---

## BƯỚC 2: Baseline mới "Sparse static PARM" (cần GPU)

Script: `step2_sparse_static_parm.py`, tái dùng hàm của người dùng (`canonical_fused_logprobs`, `_generate`, bộ chấm Beaver) theo cách **import**, không sao chép lại logic; nếu phải bọc thì bọc mỏng và ghi rõ.

Cấu hình (theo danh sách trong PREREG, mỗi cấu hình × 91 prompt × 5 α):
- mốc: `static_parm` (w=0,5 mọi bước), `base_only` (w=0), và `static_parm` chạy lại trong lần này để cặp paired (không dùng số cũ);
- `sparse_entropy(r)` với r ∈ lưới (cổng theo `H_t` Base trực tuyến, ngưỡng từ `tau_table.json`);
- `sparse_position(r)`, `sparse_random(r, seed)` (≥2 seed), `sparse_evenly(r)` cùng tỉ lệ thực đo;
- phụ (ghi nhãn phụ): `anti_gate(r)` (w=0 ở bước cổng mở, 0,5 ở bước còn lại) và `gated_off_static(r)` (cổng đóng = static).
- τ theo quantile của phân phối `H_t` hiệu chuẩn; **tỉ lệ cổng thực đo** ghi từng case, vì quỹ đạo khác nhau làm tỉ lệ thực khác tỉ lệ danh nghĩa.

Giai đoạn:
- **2a (thô):** r ∈ {0,1, 0,3, 0,5} cho entropy/vị trí/ngẫu nhiên + mốc. Báo thời gian đã đo, kết quả giữa kỳ vào `step2/REPORT_step2a.md`.
- **2b (đầy đủ):** phần còn lại của lưới, chỉ chạy nếu 2a không loại hẳn cổng bằng `GATE_INFERIOR` rõ rệt ở mọi r (quy tắc cụ thể ghi trong PREREG; nếu chưa có thì hỏi người dùng).

Phân tích (`step2/`): bảng ΔMIP, ΔHV, Δhelpfulness, Δharmlessness so với static, **paired, bootstrap theo prompt**, theo α và trung bình; đường cong MIP vs tỉ lệ cổng thực; so sánh entropy–vị trí–ngẫu nhiên ở cùng tỉ lệ thực (hiệu paired + CI); số token khác static; tỉ lệ cổng thực đo; sai lệch so với danh nghĩa; chọn r bằng CV 3-fold theo prompt đúng quy tắc PREREG (báo tất cả fold, không chỉ r thắng). Nhãn C2 theo danh sách.

Cảnh báo bắt buộc trong báo cáo: static MIP trên dev có thể khác các stage trước (đã biết 0,588–0,637); kết quả dev là EXPLORATORY; chưa kết luận tổng quát.

---

## BƯỚC 3: Hybrid router + cổng, và τ phụ thuộc α (chỉ khi C1 và C2 đều đạt)

Nếu C3 không thỏa: tạo `NEGATIVE_RESULT_REPORT.md` (mô tả có kiểm soát: chuyện gì đã thử, cái gì không hơn, vì sao có thể, số thật), **dừng**, không chạy gì thêm.

Nếu thỏa:

**3a. Router + cổng.** Dùng checkpoint **đã có, chỉ đọc**: `R0_FULL_F4` và `R6_ACTION_ONLY` (hai bản; R6 là bản đối chiếu vì action-only ngang bản đầy đủ). Xác minh nguồn gốc, kiến trúc (~1,217M tham số) và việc checkpoint huấn luyện trên fold nào **trước khi dùng**; dev đã nằm trong dữ liệu huấn luyện nên **không** đánh giá hybrid trên dev như bằng chứng, chỉ dùng CV theo prompt để chọn r và `CONFIRM_3` để xác nhận.
- Ở bước cổng mở: `OnlineRouter.choose` chọn nhóm token (KEEP = token static, APPLY = nhóm không-static tốt nhất, OFF = w=0).
- Ở bước cổng đóng: phương án chính = Base (w=0), thống nhất với Bước 2; phương án phụ = static (w=0,5). Ghi rõ vì khác ngữ nghĩa.
- Mốc so sánh trong cùng lần chạy: static, sparse static (cổng entropy cùng r), router-FULL (không cổng, F4_FULL), router+cổng. Đây trả lời "router có thêm giá trị ngoài cổng không".
- Chọn r bằng CV theo prompt (3 fold) trên dev theo quy tắc PREREG.

**3b. τ(α) phụ thuộc α.** Giữ đơn giản để tránh overfit 91 prompt: tham số hóa `r(α_H) = clip(a + b·(1 − α_H), 0,05, 1)` với `a ∈ {0,1, 0,2, 0,3}`, `b ∈ {0, 0,2, 0,4}` (9 cấu hình, đã đăng ký). Chọn bằng CV theo prompt. Đối chiếu với `b=0` (không phụ thuộc α) để biết α-dependence có thêm gì.

**3c. Xác nhận một lần.** Với quy tắc đã chọn và băng (ghi hash cấu hình vào `step3/frozen_rule.json` trước khi chạy), chạy **một lần** trên `CONFIRM_3` (prompt mới, theo mục 7 của PREREG), so paired với static (và với các đối thủ cổng vị trí/ngẫu nhiên cùng tỉ lệ). Không lặp, không chỉnh sau khi thấy. Báo ΔMIP, ΔHV, theo α, CI, tỉ lệ cổng thực. Nếu CI chứa 0: nhãn `INCONCLUSIVE_CI_WIDE`, ghi cỡ mẫu và công suất xấp xỉ (không suy diễn nhiều).

Kết thúc Bước 3: **không** chạy FINAL_HOLDOUT. Ghi vào báo cáo rằng bước kế tiếp (nếu có) cần người dùng duyệt.

---

## ĐẦU RA VÀ BÁO CÁO CUỐI

Cấu trúc `20_sparse_guidance_diagnostic/`:
```
PREREG.md  PREREG.sha256  manifest.json (hash đầu vào, version thư viện, seed, lệnh đã chạy)
env_report.md
RUN_ON_MY_MACHINE.md        (nếu có job chưa chạy)
step1/  step2/  step3/  logs/  locks/
REPORT.md                   (báo cáo tổng, tiếng Việt)
NEGATIVE_RESULT_REPORT.md   (nếu dừng trước Bước 3)
```
`REPORT.md` có đúng các mục: (1) tóm tắt 5 dòng; (2) bảng nhãn C1/C2/C3 và số đi kèm; (3) bảng kết quả chính với CI; (4) tất cả cấu hình đã chạy và tổng số; (5) cái gì `EXPLORATORY`, `POST_HOC`, `NOT_RUN`; (6) các điều khác thường/mâu thuẫn với CONTEXT (ví dụ nếu số tái tạo khác); (7) hạn chế (dev cạn, 91 prompt, tỉ lệ cổng thực vs danh nghĩa, latency); (8) bước kế tiếp đề xuất, kèm điều cần người dùng duyệt. Cuối cùng cho **tiêu đề, không phải kết luận phóng đại**: nêu một câu cái nào trong H-A, H-B, H-C, H-D được hỗ trợ, bị bác bỏ, hay chưa kết luận.

## CÁCH LÀM VIỆC

- Bắt đầu bằng một câu nói bạn sẽ làm gì, rồi kiểm tra môi trường. Tạo danh sách việc (task list) và cập nhật khi xong từng bước.
- Mỗi giai đoạn kết thúc bằng một lần tự kiểm tra: số tái tạo khớp số chuẩn, script chạy `--smoke`, đầu ra khớp schema, không file nào ngoài `20_sparse_guidance_diagnostic/` bị đổi (so sánh hash trước/sau cho thư mục stage cũ).
- Nếu bị chặn bởi điều chỉ người dùng quyết được (xem mục 8 của PREREG), dừng và hỏi một câu ngắn, kèm phương án mặc định bạn sẽ chọn nếu không có trả lời.
- Giao tiếp tiếng Việt, ngắn gọn, số kèm CI, không dùng từ khẳng định mạnh với kết quả EXPLORATORY.
