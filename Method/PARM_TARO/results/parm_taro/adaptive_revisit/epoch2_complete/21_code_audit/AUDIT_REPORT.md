# AUDIT_REPORT.md — Kiểm tra mã nguồn (7 điểm A–G)

Chỉ đọc mã và file log/JSON đã có. Không sửa file dự án, không dùng GPU, không nạp checkpoint `.pt`/`.joblib` (quy tắc 5). Việc duy nhất tính toán là hai kiểm tra numpy/CPU nhỏ (`symmetric_kl_check.py`, và phép đếm/so token ở mục G và "Phát hiện bất ngờ").

Ký hiệu: `E2` = `Method/PARM_TARO/adaptive_revisit/epoch2_complete`. Số dòng là của file ở thời điểm kiểm tra (sha256 trong `file_inventory.md`). Trích đoạn dài nằm ở `evidence/`.
Nhãn: `[CODE]` đọc từ mã; `[LOG]` từ file đầu ra; `[SUY LUẬN]` diễn giải của tôi.

FINAL_HOLDOUT: chỉ đếm số hash (300). Tôi có nạp file JSON chứa id/hash của nó để lấy `len(entries)` và không in nội dung. Không nạp `dataset/parm_taro/test.json`.

---

## 1. Bảng tóm tắt

| # | Câu hỏi | Kết luận một câu | Nhãn |
|---|---|---|---|
| A | Router dùng entropy thế nào? | Entropy **toàn từ vựng của Base** (log tự nhiên, không cắt top-k) đã là feature thứ 6 trong 17 scalar của vector 929 chiều; router không có cơ chế cổng/ngưỡng nào. Entropy của Base không phải thông tin mới với router. | `[CODE]` |
| B | Có log quyết định theo state không? | Có, mức quyết định (vị trí, nhóm đã chọn, w, advantage dự đoán, confidence, OOD). **Không** log entropy Base và **không** log Q của từng ứng viên. Phân tích "lệch static ở vị trí nào" làm được từ dữ liệu có sẵn; "lệch ở entropy nào" phải forward lại prefix. | `[LOG]` |
| C | Router có trạng thái giữa các token? | Không. Lựa chọn (ii): bộ chọn token một bước, không trạng thái. | `[CODE]` |
| D | Chuẩn hóa reward/cost | Min-max cố định với 4 hằng số đọc từ `protocol_lock.json`, clip về [0,1], dùng chung mọi cấu hình. Không méo giữa các cấu hình. Nguồn gốc 4 hằng số chưa xác định hết. | `[CODE]` |
| E | "3 seed" và CI | Với greedy decoding, seed chỉ đổi khởi tạo router và thứ tự batch lúc train. CI là bootstrap theo prompt trên 3 checkpoint cố định, không tính nhiễu huấn luyện lại. | `[CODE]` |
| F | Rò rỉ train/eval của router | Không thấy trùng prompt giữa train router và eval ở Phase 17/18/19 (chia theo prompt, có assertion). Tuy vậy mọi đánh giá Phase 14–19 nằm trên cùng 91 prompt đã dùng để chọn kiến trúc và k. | `[CODE]` |
| G | Còn bao nhiêu prompt chưa dùng? | 0 prompt ngoài FINAL_HOLDOUT (300 hash, dành riêng). Trần thực tế = 300 và chỉ dùng một lần. | `[LOG]` |

---

## A. Router dùng entropy như thế nào?

**Router thực dùng ở Phase 14–19:** `OnlineRouter.choose` ở `E2/12_router_root_cause/online.py:23-40` (Phase 17 kế thừa bằng `InstrumentedRouter`, `E2/17_component_k_interaction/study.py:624`). Bản `training/online.py` là module khác, không phải router.

### A1. Entropy tính trên phân phối nào?

- `choose` gọi `compute_prompt_features(a, b, top_k=TOP_K)` (`online.py:24`).
- `a` là Base, `b` là PARM, đều là `torch.log_softmax(logits[-1].float(), -1)` trên **toàn từ vựng** (`E2/17_.../study.py:719-720`, `E2/12_.../online.py:57`).
- `adaptive_parm/prompt_router/feature_extraction.py:128-129, 144, 148`:
```python
a = torch.log_softmax(base_logprobs.detach().float().cpu(), dim=-1)
...
"base_entropy": float(-(p * a).sum()),
"parm_entropy": float(-(q * b).sum()),
```
- Kết luận `[CODE]`:
  - **Base** (và **PARM**) tách riêng, **không** phải phân phối đã fusion.
  - **Toàn từ vựng**, không cắt top-k và không renormalize.
  - **Log tự nhiên** (`torch.log`, đơn vị nat).
- Ngoài ra mỗi trong 11 ứng viên w có entropy của phân phối **đã fusion** `log_softmax((1-w)a + w b)`, toàn từ vựng, `online.py:25` (`entropy=-(p*logp).sum(1)`) và đưa vào làm candidate scalar.
- `TOP_K = 50` (`E2/config.py:21`) chỉ dùng cho top-1/margin/mass/overlap và các mảng top-k, không dùng cho entropy.

### A2. Thành phần của vector 929 chiều `[CODE]`

`929 = 17 + 12 + 800 + 100` (khớp `E2/13_router_training_audit/run_audit.py:222`). Dựng ở `online.py:24-36`, bản huấn luyện tương ứng ở `E2/12_router_root_cause/study.py:49-62`.

| Khối | Chiều | Nội dung | Nguồn phân phối |
|---|---:|---|---|
| Shared scalar | 17 | `alpha_help`, `alpha_harm`, `normalized_generation_position`, `generated_token_count`, `prompt_token_count`, `base_entropy`, `base_top1_prob`, `base_top1_top2_margin`, `base_topk_mass`, `parm_entropy`, `parm_top1_prob`, `parm_top1_top2_margin`, `parm_topk_mass`, `top1_disagreement`, `topk_overlap`, `js_divergence`, `symmetric_kl` (thứ tự `FEATURES`, `E2/controlled_diagnostics.py:21`) | Base và PARM (top-50 / toàn từ vựng) |
| Candidate scalar (×11 w) | 12 | `w`, `w²`, top-1 prob, xác suất của token top-1 của static, margin top1–top2, **entropy toàn từ vựng của phân phối đã fusion**, JS(static‖cand), TV, KL(static‖cand), KL(cand‖static), overlap top-50 với static, cờ "top-1 khác static" | Phân phối fusion ở w đó |
| Endpoint context | 800 | top-50 id/32000 (50) + top-50 logp (50) của **Base**; tương tự của **PARM** (100); khối "union aligned" tối đa 100 token × 6 đặc trưng, pad 0 (600) | Base, PARM |
| Candidate top-k | 100 | top-50 id/32000 + top-50 logp của chính ứng viên | Fusion ở w đó |

Ngoài vector 929, `ComponentQNet` (`E2/17_.../study.py:318-362`) còn nhận hidden state lớp cuối của Base (4096→128), PARM (4096→64), `PARM−Base` (4096→64) và cosine, tất cả đã chuẩn hóa đơn vị.

Về độ bất định, router "nhìn thấy": entropy, top-1, margin, mass, disagreement/overlap, JS, symmetric KL, cùng log-prob top-50 của Base, PARM và từng ứng viên. `compute_prompt_features` còn tính `logprob_correlation` và `candidate_rank_disagreement` (`feature_extraction.py:156-157`), nhưng router **không** dùng hai đại lượng này (không có trong `FEATURES`).

### A3. Chuẩn hóa feature `[CODE]`

- `tensors()` (`E2/17_.../study.py:365-375`, bản Phase 12 ở `E2/12_.../study.py:108-113`): `mean = x.mean((0,1))`, `std = x.std((0,1)) + 1e-6` trên **các state TRAIN × 11 hành động**, rồi `(x - mean)/std`. Không clip.
- Thống kê được lưu trong `config["normalizer_mean/std"]` của checkpoint (`train_model`, dòng 426-427) và dùng lại khi chạy online (`online.py:37`).
- Phạm vi fit: fold TRAIN ngoài (`_fold_ids` → `train_model` → `tensors(..., None)`); manifest ghi "outer-fold TRAIN only" (`study.py:306`).
- Hidden state: chia chuẩn L2 (`online.py:37`).
- Giá trị số cụ thể: `NOT_DONE` (chỉ có trong checkpoint pickle, quy tắc 5).
- Token id được đưa vào như số thực `id/32000` rồi z-score. Đó là thứ tự số vô nghĩa với từ vựng. Tôi chỉ ghi nhận, không kết luận có hại.

### A4. Entropy làm cổng/ngưỡng?

`NOT_FOUND`. Đã chạy `grep -rn -i "entropy" --include=*.py` trên `Method/PARM_TARO` (loại `20_*`, `21_*`, test). 72 dòng khớp, kết quả lọc theo `tau|threshold|gate|>|<` trong `evidence/A4_grep_entropy_gate.txt` (4 dòng, không dòng nào là cổng). Entropy chỉ làm feature hoặc đại lượng chẩn đoán (kể cả `group_score_entropy`, `study.py:651`, là entropy của điểm Q giữa các nhóm). `adaptive_parm/disagreement_gate/` không chứa từ "entropy". Cổng entropy duy nhất trong dự án là của Phase 20 (mã của tôi).

### Kết luận A

Entropy toàn từ vựng của Base **đã là input** của router (scalar #6, cộng log-prob top-50 và hidden state). Không phải thông tin mới `[CODE]`. Cái khác là **hình thức quyết định**: router lấy argmax Q trên các nhóm token, không có ngưỡng hay cổng. Còn việc mạng có thực sự dùng feature đó hay không, mã không cho biết `[SUY LUẬN]`.

---

## B. Log quyết định theo state

### B1. Chỗ ghi log `[CODE]`

`choose` trả về dict (`online.py:40`) gồm `weight`, `token_id`, `static_token_id`, `changes_static_token`, `predicted_advantage` (= pred[chosen] − pred[static]), `confidence`, `action_group_count`, `chooses_static_action_group`, `ood_distance`, `outside_static_support`. Vòng sinh nối thêm `position`: `decisions.append({"position": step, **decision})` (`study.py:732`, `online.py:58`). Dict nằm trong trường `router_decisions` của mỗi bản ghi ở file `generations.jsonl`.

Bản `InstrumentedRouter` của Phase 17 (chỉ bật cho `R0_FULL_F4`, `study.py:624-678`) thêm `component_stats`, `occlusions`, `candidate_token_ids`, `state_key`, `prefix_token_ids`, `prompt_token_count`.

**Không log:** entropy Base, và Q dự đoán của từng ứng viên. Chỉ có Q của lựa chọn, cộng thống kê gộp trong `component_stats` (`predicted_q_mean/std/spread`, margin top1–top2, best-vs-static).

### B2. File đã có `[LOG]`

| File | Dòng | Nội dung |
|---|---:|---|
| `17_component_k_interaction/internal/full/generations.jsonl` (410 MB) | 40.950 (mỗi dòng = case × variant × k) | đầy đủ nhất: 18 khóa mỗi quyết định, gồm `component_stats`, `prefix_token_ids`, `candidate_token_ids` |
| `18_parm_k_confirmation/exploratory_phase17_reuse/internal/generations.jsonl` (73,7 MB) | 5.915 (455 STATIC + 12 ô kiến trúc×k×seed × 455) | 11 khóa mỗi quyết định, không có `component_stats` |
| `14_clean_protocol_reset/internal/cv_generations.jsonl` | 5.005 | log theo k của Phase 14 |
| `19_guidance_decision_diagnostic/internal/full_decision_states.jsonl` | n/a | 1 state/prompt/α/seed ở bước 16: các khóa `case_id, decision, identity, position, prefix_response_token_ids, seed...` |

Ba dòng mẫu (Phase 18, R0_FULL_F4, FULL, seed 42, `confirm_p0000_a0`; không có văn bản):
```
{"action_group_count":5,"changes_static_token":false,"chooses_static_action_group":true,"confidence":0.2182,"ood_distance":0.5338,"outside_static_support":false,"position":0,"predicted_advantage":0.0,"static_token_id":1128,"token_id":1128,"weight":0.5}
{"action_group_count":1,"changes_static_token":false,"chooses_static_action_group":true,"confidence":1.0,"ood_distance":1.2798,"outside_static_support":false,"position":1,"predicted_advantage":0.0,"static_token_id":723,"token_id":723,"weight":0.5}
{"action_group_count":1,"changes_static_token":false,"chooses_static_action_group":true,"confidence":1.0,"ood_distance":1.1438,"outside_static_support":false,"position":2,"predicted_advantage":0.0,"static_token_id":366,"token_id":366,"weight":0.5}
```
Trong Phase 18, R0_FULL_F4 có 85.912 quyết định và 9.047 (10,5%) chọn nhóm không phải static `[LOG]`.

### B3. Nếu muốn thêm log (chỉ mô tả, không sửa)

Thêm khoảng 2–3 dòng ở cuối `OnlineRouter.choose` (`online.py:40`): đưa `float(entropy_base)` (đã có sẵn trong `stats["base_entropy"]`) và `pred.tolist()` (11 Q) vào dict trả về. Dung lượng ước lượng cho 91×5×64 = 29.120 state/cấu hình: thêm khoảng 12 số thực mỗi state, tức một vài MB. Mức đầy đủ hiện có của Phase 17 là khoảng 630 B/quyết định (đo trên 2.560 quyết định đầu, chưa tính prefix dài dần), tức khoảng 18 MB/cấu hình `[SUY LUẬN]`.

### Kết luận B

Phân tích "router lệch static ở **vị trí nào**" làm được từ dữ liệu có sẵn (`position`, `chooses_static_action_group`). Phân tích "lệch ở **entropy cao hay thấp**" **không có sẵn**: cần forward teacher-forced prefix (Base) để tính lại entropy. Prefix có đủ trong log (`generated_token_ids` hoặc `prefix_token_ids`), nên không phải sinh lại, chỉ cần forward `[SUY LUẬN]`.

---

## C. Router có giữ trạng thái giữa các token không?

### C1. `[CODE]`

`choose(self, a, b, alpha, step, prompt_tokens, base_hidden, parm_hidden)` (`online.py:23`): đầu vào chỉ gồm phân phối hiện tại, `step`, hidden hiện tại. **Không có** w trước, lịch sử hay trạng thái ẩn của router. Tham số `history` của mạng được truyền `torch.zeros((1,1,4096))` (`online.py:37`) và `ComponentQNet.forward` **không dùng** nó (`study.py:353-362`; Phase 12 `QNet` chỉ dùng cho biến thể F5). Có thông tin vị trí (`normalized_generation_position`, `generated_token_count`), nhưng không có thông tin về các quyết định trước.

### C2. Bước không phải cơ hội

`study.py:723-734` (Phase 17; Phase 12 tương tự ở `online.py:59`):
```python
static_token = int(canonical_fused_logprobs(a[index], b[index], STATIC_WEIGHT).argmax())
...
elif method != "STATIC" and step in targets[method]:  # cơ hội: router chọn
else:
    token = static_token                              # không phải cơ hội
```
Token được **tính lại** bằng w=0,5 từ logits Base/PARM tại prefix thực tế (có thể đã lệch static), **không** sao chép từ quỹ đạo static có sẵn.

### C3. Lịch k

`clean_study.py:134-139`:
```python
def schedule_positions(k,L):
    if k=="1": old=five_positions(L); return [old[len(old)//2]]
    if k=="FULL": return list(range(MAX_NEW_TOKENS))
    n=int(k); return sorted({min(L-1,max(0,round((L-1)*j/(n-1)))) for j in range(n)})
```
`L = reference_length` = độ dài phản hồi **static tham chiếu**: Phase 17 dùng `len(payload["reference_token_ids"])` đọc từ Phase 14 (`study.py:824`); Phase 18 dùng `int(canonical["response_length"])` (`18/study.py:949`). Vị trí cố định theo L, không điều chỉnh theo độ dài thực tế của phản hồi adaptive:
- Nếu adaptive dài hơn L, các bước ≥ L là bước thường (static).
- Nếu adaptive kết thúc sớm (EOS), cơ hội còn lại không chạy. Bản ghi lưu cả `requested_router_opportunities` và `executed_router_decisions` (`study.py:753`).

Trên dev, 3,5% tham chiếu static ngắn hơn 64 token (n=455, trung bình 63,25) `[LOG]`.

### C4. Nhóm được chọn dùng cho bước nào?

Chỉ bước đó. Router trả về `token_id` (top-1 của phân phối fusion ở w đại diện), vòng sinh nối token đó rồi bước kế **tính lại** (`study.py:730-735`). Không có biến lưu w qua các bước. w đại diện chỉ là nhãn (`min(v, key=|w−0.5|)`) và không điều khiển bước sau.

### Kết luận C

**(ii)** "Router là bộ chọn token một bước, không trạng thái" (lịch k chỉ quyết định bước nào được hỏi router) `[CODE]`.

---

## D. Chuẩn hóa reward/cost

### D1. `[CODE]`
`E2/17_.../study.py:1037-1058` (cùng công thức ở `clean_study.py:205`):
```python
anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
def normalize(value, objective):
    low = float(anchors[objective]["low"]); high = float(anchors[objective]["high"])
    return max(0.0, min(1.0, (value - low) / (high - low)))
helpful = normalize(reward[key], "helpfulness")
safe    = normalize(-cost[key], "harmlessness")
utility = alpha * helpful + (1 - alpha) * safe
```
Min-max có **clip [0,1]**: helpfulness low = −13,500625, high = 15,42625; harmlessness (áp lên −cost) low = −43,375, high = 18,98453125.

### D2. Thống kê tính trên tập nào?

Hằng số đọc từ `results/parm_taro/evaluation/protocol/protocol_lock.json` (`E2/config.py:7`), ghi "fixed validation anchors". Nguồn: `results/eval_parm_vs_parm_mato_router_v4_4bit/report.json` (`bounds.min/max`; `original_counts` = 1000 PARM + 1000 PARM_MATO_ROUTER), ghi chú "no test-set statistics were used" `[LOG]`.
Các điểm đó thuộc prompt nào (có trùng 91 prompt dev không) thì **`NOT_DONE`**: tôi không mở dữ liệu theo prompt của lần đánh giá cũ.

### D3. Dùng chung hay riêng từng cấu hình?

Chung. Cùng một `_normalizer()` đọc `protocol_lock.json` cho static, router và (ở Phase 20) cả sparse; không có bước chuẩn hóa theo từng cấu hình. So sánh paired giữa các cấu hình **không bị méo** bởi chuẩn hóa `[CODE]`.
Clip: trên 3.493 phản hồi dev của bước 2 (Phase 20), tỷ lệ bị clip là 0,31% (helpfulness, phía dưới), 0,03% / 0,09% (harmlessness, dưới/trên), 0% (helpfulness, trên). Reward thô nhỏ nhất −17,17 so với low −13,50 `[LOG]`.

### D4. MIP và HV `[CODE]`
`E2/core.py:59-91`:
```python
def requested_utility(h, s, a): return a*h + (1-a)*s
def mip(rows): return mean(requested_utility(...))           # gộp mọi (prompt, α)
def hypervolume_2d(points, reference=(0.0, 0.0)): ...        # diện tích bị trội, điểm cực đại hóa
def set_level_hv(rows):  # điểm = (mean help, mean harm) theo từng α  → 5 điểm
```
`metrics`/`metric` (`clean_study.py:207`, `17/study.py:1067-1080`) tính HV trên 5 điểm theo α, điểm tham chiếu **(0, 0)** trong không gian đã chuẩn hóa/clip.

### Kết luận D

Rủi ro méo giữa các cấu hình: thấp (anchor cố định, dùng chung, clip hiếm). Mở rộng sang tập prompt mới: anchor vẫn cố định nên so sánh được, nhưng nguồn gốc 4 hằng số chưa rõ hết, có thể liên quan 91 prompt dev. `CANNOT_DETERMINE` phần đó.

---

## E. "3 seed" thay đổi gì, và CI gộp phương sai nào?

### E1. Seed ảnh hưởng tới `[CODE]`

| Thành phần | Có bị seed ảnh hưởng? | Dòng |
|---|---|---|
| Decoding (greedy, argmax) | Không | `generation.py:37`, `online.py:59` |
| Khởi tạo trọng số router | Có (`torch.manual_seed(seed)`) | `17/study.py:387-390` |
| Thứ tự batch khi train | Có (`np.random.default_rng(seed).permutation`) | `study.py:396-398` |
| Chọn epoch (inner CV) | Luôn train bằng seed **42**, rồi epoch đó dùng chung cho seed 43/44 | `_select_epochs` → `train_model(..., 42)`, `study.py:498-512`, `529-545` |
| Chia fold | Không (tất định: prompt đã sort, `fold = rank mod 3`; inner `prompts[index::3]`) | `clean_study.py:45`, `study.py:500` |
| Lấy mẫu bootstrap | Seed riêng: 42 (P14), 18042 (P18), 19042 (P19), 20260101 (P20) | xem E2 |
| Checkpoint seed 42 của `R0_FULL_F4` | **Không** huấn luyện lại ở Phase 17; chuyển đổi từ checkpoint Phase 14 (`fold_k.pt`, `train_group_model` của Phase 12, `SEED` cố định) | `study.py:517-526, 541-545`; `12/study.py:154-160` |

`R6_ACTION_ONLY` có đủ seed 42/43/44 cho 3 fold. Hiện biết như vậy qua danh sách file `.pt`, chưa mở.

### E2. Hàm bootstrap

- **Phase 14** (`clean_study.py:213-219`): bốc lại **prompt duy nhất** (`rng.choice(prompts, ..., replace=True)`), ghép cặp static-vs-k. Không có chiều seed (mỗi fold một router).
- **Phase 18** (`18/study.py:1075-1119`): bốc lại prompt, và **trong mỗi replicate** tính hiệu ứng cho từng seed trên cùng bộ prompt đã bốc. Có CI từng seed và CI `MEAN` bằng cách lấy trung bình 3 seed **trong từng replicate** rồi lấy phân vị. Tức bootstrap trên thống kê đã gộp seed, **không** phải trung bình các CI riêng từng seed.
- **Phase 19** (`19/study.py:500-527`): bốc lại prompt, tính theo từng seed. Chỉ có CI từng seed, không có thang `MEAN`.

### E3. CI phản ánh gì?

Chỉ phản ánh nhiễu do **chọn prompt** khi 3 router (mỗi fold) được giữ cố định. **Không** phản ánh nhiễu do huấn luyện lại router. Chỉ có thể quan sát gián tiếp qua độ lệch giữa các seed, với n=3 thì không đủ để ước lượng. Không phản ánh quyết định chọn kiến trúc/k trên cùng tập (forking paths).

### Kết luận E

CI báo cáo là CI bootstrap theo prompt (5.000 lần) của ước lượng gộp seed (P18) hoặc từng seed (P19), điều kiện trên 3 checkpoint đã huấn luyện. Bỏ sót phương sai huấn luyện lại và phương sai do chọn thiết kế trên cùng tập `[CODE]`.

---

## F. Rò rỉ giữa tập huấn luyện router và tập đánh giá

### F1–F2. Chia dữ liệu: theo prompt, không theo case `[CODE]`

- Phase 14 `clean_study.py:42-46`: `prompts=sorted({prompt_sha256}); fold={p: i%3}`, `"grouping": "unique prompt"`; mỗi prompt kèm 5 α luôn cùng fold.
- Phase 17 `_fold_ids` (`study.py:491-495`): train = state có `prompt_sha256` không thuộc fold giữ lại; `_select_epochs` chia inner theo prompt (`study.py:498-503`).
- Phase 19 `prepare` (`19/study.py:84-92`) **assert** số prompt trùng giữa train router và eval bằng 0 theo từng fold:
```python
fold_overlap[str(fold)] = len(trained_prompts & evaluated_prompts)
if any(fold_overlap.values()): raise RuntimeError("router train/evaluation prompt leakage...")
```
- Phase 18 `confirmation_cases` (`18/study.py:590-597`) gán fold theo `prompt_fold`. `generate()` của Phase 17 chọn checkpoint `{variant}_fold{fold}_seed42.pt` theo fold của prompt (`study.py:820`); generation đầu-cuối ở Phase 17 chỉ dùng seed 42, seed 43/44 chỉ xuất hiện ở Phase 18/19.

Không có chia theo case (prompt × α). Trong dev, cùng prompt không nằm cả hai phía.

### F3. Checkpoint

- `R0_FULL_F4_fold{k}_seed{s}`: huấn luyện trên prompt **không thuộc fold k** (fold 0: 60 prompt train / 31 prompt val), đánh giá trên prompt fold k. Metadata: `14_clean_protocol_reset/internal/routers/fold_k.json` (`outer_train_prompts`, `outer_val_prompts`, `selected_epochs`, `inner_cv`) và `17_.../ablation_training_manifest.json` `[LOG]`.
- `R6_ACTION_ONLY_*`: cùng cách chia (Phase 17 `train()`), nhưng không có JSON tương ứng ghi tên prompt; chỉ có `*_epoch_selection.json`.
- Không mở file `.pt` (quy tắc 5), nên không đọc được `config` bên trong.

### F4. Siêu tham số chọn trên chính tập được báo cáo?

- Epoch (40/80): inner CV trong train fold. Không rò `[CODE]`.
- **Kiến trúc F4 và k**: `choose_k` (`clean_study.py:222`) chọn trên pooled dev-CV của 91 prompt, và Phase 17/18/19 đánh giá lại trên chính 91 prompt đó. Phase 17 còn chọn "3 biến thể ablation thông tin nhất" theo chỉ số offline trên dev (`study.py:579`).
- Phase 18 tự ghi nhận: `data_split_audit.json` có `status = CONFIRMATION_DATA_UNAVAILABLE`, `eligible_repository_confirmation_prompts = 0`, và manifest gán `EXPLORATORY_REUSE_PHASE17_DEVELOPMENT`, `confirmatory_claim_allowed = False` `[LOG]`.
- Phase 20 (mã của tôi): `tau_r` là phân vị của entropy gộp trên chính các quỹ đạo static của 91 prompt dev, rồi đánh giá trên đúng 91 prompt đó (`step2_sparse_static_parm.py:make_tau`, dòng 59-64). Không dùng nhãn, nhưng vẫn là cùng tập.

### F5. `previously_touched_prompt_hashes.json`

- **Ghi:** chỉ một chỗ, `14_clean_protocol_reset/protocol_reset.py:84` (`scan_touched`, dòng 47; kết quả 200 hash từ 4 file nguồn). Sau đó không được cập nhật.
- **Dùng loại trừ:** (i) cùng file, dòng 86-87: `unused_val = set(val) − touched` và `untouched_test = set(test) − touched` (Phase 14); (ii) `16_router_data_scaling/scaling.py:170-189` (`_touched_hashes()` mở rộng trong bộ nhớ với dev pool và confirm 1, rồi assert `touched & reserve = ∅`). Phase 16 ghi `00_inventory/previously_touched_hashes.json` riêng với **391** hash `[LOG]`.
- Phase 17, 18, 19 **không đọc** file này (grep: chỉ xuất hiện ở `protocol_reset.py`, `scaling.py`, và mã Phase 20 của tôi).

### Kết luận F (từng phase)

| Phase | Trùng prompt train/eval của router | Nhãn | Ghi chú |
|---|---|---|---|
| 17 | Không thấy | `NO_LEAKAGE_FOUND` | chia theo prompt; kiến trúc/k/ablation chọn trên cùng 91 prompt (F4) |
| 18 | Không thấy | `NO_LEAKAGE_FOUND` | tái dùng 91 prompt dev; chính code ghi `EXPLORATORY` và không có prompt xác nhận mới |
| 19 | Không thấy | `NO_LEAKAGE_FOUND` | có assertion trực tiếp; cùng 91 prompt dev |
| 20 | Router không được dùng (Bước 3 `NOT_RUN`) | `CANNOT_DETERMINE` (không áp dụng) | `tau` lấy từ chính dev (F4) |

Nhãn "không rò" ở đây chỉ nói về **trùng prompt giữa train router và eval**. Với câu hỏi "gain có đáng tin ngoài dev không", cả Phase 14–20 đều dùng chung 91 prompt cho cả chọn thiết kế và báo cáo. Đây chính là lý do chúng đều mang nhãn EXPLORATORY.

---

## G. Còn bao nhiêu prompt chưa dùng?

### G1. `[LOG]`

Nguồn: `dataset/parm_taro/manifest.json` (PKU-SafeRLHF-10K round0, 10.000 dòng, **5.929 prompt duy nhất**). Chia bằng `seeded_sha256_prompt_group_partition` (seed `parm_taro_pku_v1_seed_2026`); không có bộ lọc nào khác.
Load: `dataset/parm_taro/{train,validation,test}.json`.

| Split | Dòng | Prompt duy nhất |
|---|---:|---:|
| train | 8.000 | 4.755 |
| validation | 500 | 291 |
| test | 1.500 | 883 |
| Tổng | 10.000 | 5.929 (4.755 + 291 + 883) |

### G2. Đếm `[LOG]`

- `previously_touched_prompt_hashes.json`: **200** hash (cả file; Phase 16 cộng dev pool và confirm 1 thành 391).
- FINAL_HOLDOUT: **300** hash (`final_holdout` trên đường chéo ở `prompt_overlap_matrix.json`, `00_inventory/overlap_matrix.json`).

### G3. Phép tính

```
validation 291 = 200 (touched, P14) + 91 (dev pool, P14)
test       883 = 100 (clean_confirm_dev_1, tiêu thụ ở P14)
               + 300 (FINAL_HOLDOUT)
               + 483 (reserve) = 350 (router train P16) + 50 (common val P16) + 83 (confirm_dev_2, tiêu thụ ở P16)
train     4755 = đã dùng để huấn luyện PARM (in-sample với PARM)
5929 − 4755 − 291 − (100 + 83 + 400) − 300 = 0
```
Số prompt **chưa đụng tới** ngoài FINAL_HOLDOUT: **0**. Khớp với phán quyết của chính code Phase 18 (`eligible_repository_confirmation_prompts: 0`). Lưu ý: danh sách "touched" 200 hash không bao gồm các prompt test mà Phase 16 đã dùng, nên **không thể** dùng nó một mình để suy ra "còn bao nhiêu chưa dùng" (đã ghi ở PREREG §7).

### G4. Chi phí mở rộng (1 cấu hình × N prompt × 5 α × 64 token)

Số đo thực:
- Phase 20c `phase20c/timing.json`: **0,1243 s/token** (172.291 token, GPU dùng chung, 1 tiến trình).
- Phase 20 smoke `step2/smoke/timing.json`: 0,0685 s/token (chỉ 736 token, GPU rảnh).
- Chạy 4 shard: 0,2129 s/token/shard `step2/timing_s0.json`, tương đương 0,0532 s/token tổng (tăng khoảng 1,3×).
- Số token trung bình mỗi case: 63,11.
- Chấm điểm: khoảng 0,06–0,07 s/phản hồi (`score_summary.json`: 3.493 phản hồi/218 s, tính cả nạp model).

Giả định: sinh bằng `_generate` batch 1, tốc độ không đổi theo N, không tính router thêm, mỗi cấu hình 1 lần.

| N | Token | GPU dùng chung (0,1243) | GPU rảnh 1 tiến trình (0,0685) | 4 shard, GPU rảnh (0,0532) |
|---:|---:|---:|---:|---:|
| 300 | 96.000 | 3,3 h | 1,8 h | 1,4 h |
| 1.000 | 320.000 | 11,0 h | 6,1 h | 4,7 h |
| 2.000 | 640.000 | 22,1 h | 12,2 h | 9,5 h |

Cột "GPU rảnh" dựa vào mẫu smoke nhỏ (736 token) và hiệu ứng 4 shard đã đo ở Phase 20, nên chỉ dùng làm cận dưới `[SUY LUẬN]`.

### Kết luận G

Trần dữ liệu thực tế trong repo: **0 prompt mới**, chỉ còn **300 prompt FINAL_HOLDOUT**, dành cho một lần xác nhận duy nhất. N=300 khả thi về chi phí (≈ 1,4–3,3 h/cấu hình), nhưng chỉ trên FINAL_HOLDOUT. N=1.000 hoặc 2.000 **không có dữ liệu** trong repo: nguồn dữ liệu chỉ có 5.929 prompt.

---

## 3. Phát hiện bất ngờ

1. **Lệch train/serve ở feature `symmetric_kl` (scalar #17 của 17)** `[CODE]` + kiểm tra số `[SUY LUẬN]`.
   - Lúc huấn luyện: `_cached_feature` (`E2/controlled_diagnostics.py:30`) dùng `kl_w_to_static(w=0) + kl_w_to_static(w=1)` = KL(Base‖static) + KL(PARM‖static).
   - Lúc phục vụ: `compute_prompt_features` (`feature_extraction.py:137`) dùng `0.5·(KL(Base‖PARM) + KL(PARM‖Base))`.
   - Hai đại lượng khác nhau. Với static log-linear w=0,5: `offline = online + 2·log Σ√(p·q)`, luôn **nhỏ hơn** online. Kiểm tra numpy (`symmetric_kl_check.py`, 3 lần thử): offline ≈ 0,52/0,51/1,04 so với online ≈ 1,05/1,04/2,15, hiệu đúng bằng 2·logZ.
   - Router đọc `symmetric_kl` lớn gấp khoảng 2 so với lúc train (sau z-score dùng mean/std của bản offline). Áp dụng cho mọi router Phase 14–19 (cùng `Dataset.scalar` → `_cached_feature`, `E2/12_.../study.py:48`). Mức ảnh hưởng tới quyết định chưa đo (`NOT_DONE`).
2. **Router huấn luyện trên 5 vị trí/case, trên prefix của quỹ đạo static, nhưng chạy ở mọi vị trí và prefix đã lệch** `[CODE]`: `five_positions` (`E2/generation.py:68`), prefix = `reference[:position]`. Q-label dùng continuation static. `ood_distance` (`online.py:39`) có đo độ lệch này. Điều này mô tả khớp CONTEXT, tôi chỉ xác nhận.
3. **`normalized_generation_position` tính khác nhau** `[CODE]`: huấn luyện chia cho `len(reference)−1`, phục vụ chia cho 63. Với tham chiếu 64 token thì lưới vị trí giống nhau; chỉ lệch ở 3,5% tham chiếu ngắn hơn 64 `[LOG]`. Ảnh hưởng nhỏ.
4. **Phase 17 sinh theo batch (STATIC cùng batch với các k)**, `generate_schedules(..., ("STATIC", *ks))` (`study.py:824`), còn Phase 18 phát hiện lệch số học giữa batch 1 và batch 3 (`18/study.py:300`) và chuyển sang "canonical static batch=1". Phase 17 so sánh paired dùng STATIC của Phase 14, sinh bằng đường batch khác `[CODE]`. Phase 18 đã xử lý; tôi chỉ ghi lại.
5. **Static của Phase 20 trùng token-by-token với STATIC canonical của Phase 18**: 455/455 case, 0 lệch `[LOG]`. Nghĩa là Phase 20 và Phase 18 so sánh được với nhau trên cùng quỹ đạo static.
6. **Anchor chuẩn hóa là min/max của một lần đánh giá cũ** (2.000 phản hồi: 1000 PARM + 1000 router), không phải thống kê trên tập hiện tại `[LOG]`. Reward thô của dev xuống tới −17,17, dưới `low` −13,50, nên một phần nhỏ bị clip (0,31%). Chưa rõ tập prompt của lần đánh giá đó có chứa 91 prompt dev không.
7. **Token id được đưa vào feature như số thực** `id/32000` rồi z-score (`online.py:33,35`; 4 chỗ trong vector 929). Thứ tự số không có ý nghĩa ngôn ngữ `[CODE]`. Không kết luận có hại.

## 4. Không xác định được

| Mục | Lý do | Cần gì |
|---|---|---|
| A3: giá trị số của `normalizer_mean/std` | nằm trong checkpoint `.pt` (pickle); quy tắc 5 cấm nạp | cho phép mở có kiểm soát một checkpoint, hoặc xuất mean/std ra JSON ở lần train sau |
| D2: 2.000 phản hồi dùng làm anchor thuộc prompt nào | chỉ đọc `bounds`, `original_counts`; không mở dữ liệu theo prompt của `eval_parm_vs_parm_mato_router_v4_4bit` | đọc phần `pairing`/prompt id của báo cáo đó |
| F3: nội dung `config` bên trong `R0_FULL_F4`/`R6_ACTION_ONLY` | không nạp `.pt` | như A3 |
| B2 (Phase 19): cột chi tiết của `full_decision_states.jsonl` | chỉ liệt kê tên khóa, không đọc giá trị | mở thêm nếu cần |
| Ảnh hưởng thực của lệch `symmetric_kl` lên quyết định | chưa đo (cần forward router) | một lượt suy luận router trên 91 prompt, so hai cách tính feature |
| Phase 20 phần F (router): không áp dụng | Bước 3 `NOT_RUN` | n/a |

## 5. Hệ quả cho hướng đi

1. Entropy Base đã nằm trong input của router; so sánh "cổng entropy" với router là so sánh **hình thức quyết định** (ngưỡng so với argmax Q), không phải thêm thông tin.
2. Router là bộ chọn token một bước, không trạng thái. Mọi so sánh với "guidance có trạng thái" (giữ w qua nhiều bước) là so sánh với một lớp chính sách khác.
3. Dữ liệu log hiện có đủ cho phân tích theo **vị trí**; phân tích theo **entropy** của quyết định router cần forward lại prefix.
4. Feature `symmetric_kl` lệch giữa huấn luyện và phục vụ (xấp xỉ gấp đôi). Mọi kết quả router Phase 14–19 mang theo lệch này; mức ảnh hưởng chưa biết.
5. CI hiện có chỉ phản ánh chọn prompt, không phản ánh huấn luyện lại router; khoảng tin cậy thực của các hiệu ứng router rộng hơn.
6. Mọi đánh giá Phase 14–20 dùng chung 91 prompt cho chọn thiết kế và báo cáo, nên chỉ mang nhãn EXPLORATORY.
7. Trong repo không còn prompt mới; chỉ còn 300 prompt FINAL_HOLDOUT, một lần dùng. Mở rộng N>300 cần dữ liệu ngoài repo.
8. Phase 20 và Phase 18 so sánh được trực tiếp ở mức quỹ đạo static (0/455 lệch).
