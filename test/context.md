# Bối cảnh dự án Test-time Alignment

> Cập nhật trạng thái: 2026-10-31  
> Project root: `/home/jupyter-iec2024se10/Test-time-Alignment`  
> Mục đích: tài liệu bàn giao thống nhất về câu hỏi nghiên cứu, protocol, kết quả đã có, trạng thái artifact và kế hoạch tiếp theo.

## 1. Mục tiêu nghiên cứu

Dự án nghiên cứu multi-objective test-time alignment cho LLM, tập trung vào hai mục tiêu:

- **helpfulness**: câu trả lời hữu ích;
- **harmlessness/safety**: câu trả lời an toàn.

Baseline chính là **PARM/PBLoRA**. Hướng nghiên cứu hiện tại không còn là xây router thích nghi bằng mọi giá, mà là xác định chính xác phần nào của quy trình huấn luyện multi-objective tạo ra cải thiện:

1. linear scalarization gốc của PARM;
2. thay loss tổng bằng Smooth Tchebycheff (STCH);
3. bổ sung hướng STCH vào gradient PARM nhưng không chiếu;
4. bổ sung hướng STCH và chiếu để không đi ngược gradient PARM.

Thí nghiệm bóc tách cần trả lời: **lợi ích quan sát được của PGC-PARM đến từ tín hiệu STCH, từ phép trộn gradient, hay riêng từ phép chiếu?**

### 1.1. Giả thuyết nghiên cứu trung tâm của PGC-PARM

Proposal trong `test/PGC-PARM/proposal.md` diễn giải vấn đề như một **architecture–objective mismatch**:

- PBLoRA/PARM có khả năng biểu diễn một họ reward model liên tục theo preference;
- nhưng objective huấn luyện vẫn là weighted-sum linear scalarization;
- weighted sum có thể tìm các supported Pareto solutions, nhưng không bảo đảm bao phủ các phần unsupported/non-convex của Pareto front;
- vì nhiều preference chia sẻ cùng tham số PBLoRA, gradient từ vùng alpha này còn có thể gây interference với vùng alpha khác.

Đây hiện là **giả thuyết tổng hợp**, chưa phải kết luận nhân quả. Việc PGC có điểm số tốt hơn dưới một evaluator không tự chứng minh linear scalarization là bottleneck.

Ba nguồn lỗi cạnh tranh phải được tách riêng:

1. **Scalarization gap:** weighted sum bỏ sót hoặc học kém một số vùng Pareto.
2. **Parameter-sharing interference:** các preference dùng chung PBLoRA gây nhiễu lẫn nhau.
3. **Data conflict:** các objective có thể xếp hạng cùng một preference pair trái nhau.

PGC/APPC chủ yếu nhắm vào hai nguồn đầu. Nó không tự sửa nhãn/dữ liệu preference mâu thuẫn. Một thiết kế `optimizer × data consistency` trong tương lai sẽ cần thiết để kiểm tra hai cơ chế này bổ sung hay thay thế nhau.

## 2. Bản đồ repository

| Đường dẫn | Vai trò | Trạng thái |
|---|---|---|
| `test/PARM/` | PARM/PBLoRA baseline và audit metric | Có code/kết quả |
| `test/PGC-PARM/` | PGC-PARM v1: kết hợp STCH có chiếu | Hoàn chỉnh nhất; có Full200/Full500 |
| `test/STCH-PARM/` | Nhánh bóc tách STCH thuần | Code/tests xong; train seed 42 xong; evaluation Full200 dở dang |
| `test/Unprojected-PGC-PARM/` | Nhánh kết hợp PARM + STCH không chiếu | Code/tests xong; chưa có checkpoint hoàn chỉnh |
| `test/PGC-PARM-ver3/` | Biến thể conflict-gated/capped CG-PGC | Có checkpoint và Full200; chưa vượt robust gate |
| `test/parm_improved/` | Các thử nghiệm cải tiến lịch sử | Chỉ dùng tham khảo; không đồng nhất với ablation mới |
| `Method/PARM_TARO/` | Chuỗi nghiên cứu adaptive routing, Group-Q/F4 và chẩn đoán | Nhiều phase đã hoàn tất; hướng router đang tạm dừng |
| `dataset/parm_taro/` | Dữ liệu và split liên quan PARM-TARO | Giữ nguyên provenance/split |
| `results/parm_taro/` | Một phần kết quả cấp root | Có thể song song/mirror với kết quả dưới `Method/PARM_TARO/` |

Hai thư mục `test/STCH-PARM/` và `test/Unprojected-PGC-PARM/` là hai nhánh ablation mới. Không được nhầm `test/STCH-PARM/` với thử nghiệm STCH lịch sử trong `test/parm_improved/`.

## 3. PARM/PBLoRA baseline

### 3.1. Ý tưởng

PARM huấn luyện một autoregressive reward model có điều kiện theo preference bằng PBLoRA. Với hai mục tiêu, loss tuyến tính là:

\[
L_{\text{linear}}(\alpha)
= \alpha_h L_{\text{help}}
+ \alpha_s L_{\text{safe}},
\qquad \alpha_h + \alpha_s = 1.
\]

Quy ước public trong các evaluation mới là vector `[helpfulness, harmlessness]`. Một số code huấn luyện gốc có thứ tự nội bộ safety/helpfulness; mọi script mới phải kiểm tra rõ thứ tự thay vì suy đoán.

Khi inference, static PARM dùng model arithmetic giữa base model và ARM đã condition theo alpha. Baseline static thường dùng guidance strength cố định; trong nhánh adaptive Epoch-2, `w_static = 0.5` là action/reference weight.

### 3.2. Cấu hình huấn luyện matched trong PGC study

- base model: Alpaca-7B reproduced;
- base model quantization: 4-bit;
- trainable parameters: PBLoRA adapters;
- LoRA ranks: `r1/r2 = 4`, alpha `8`, dropout `0.05`;
- optimizer thực thi lịch sử: `adamw_torch`;
- learning rate: `5e-4`;
- scheduler: cosine;
- warmup steps: `20`;
- weight decay: `0.05`;
- batch size: `4`;
- gradient accumulation: `8` (effective batch `32`);
- precision: BF16 ở training;
- budget dùng trong ablation hiện tại: `250` optimizer steps;
- seed chính: `42`;
- objective scaling beta safe/help: `0.01`;
- decoding evaluation: greedy, tối đa `64` new tokens;
- alpha grid Full200: 11 điểm từ `0.0` đến `1.0`, bước `0.1`.

Lưu ý provenance optimizer: cấu hình lịch sử có trường khai báo `paged_adamw_32bit`, nhưng trường đó không được truyền vào `TrainingArguments.optim`. Hành vi đã thực thi thực tế là `adamw_torch`, vì vậy reproduction khoa học phải dùng `adamw_torch`.

## 4. Bốn cấu hình bóc tách chính

Gọi:

- `g0`: gradient của linear PARM;
- `ga`: gradient của STCH;
- `d = ga - g0`;
- `lambda`: cường độ correction, candidate matched hiện tại là `0.25`;
- STCH smoothing `mu = 0.1`, ideal/reference point bằng 0 trong implementation hiện tại.

| Cấu hình | Gradient cập nhật | Thư mục | Câu hỏi |
|---|---|---|---|
| PARM gốc | `g = g0` | `test/PARM/` | Baseline |
| STCH thuần | `g = ga` | `test/STCH-PARM/` | Chỉ đổi scalarization có đủ không? |
| Kết hợp không chiếu | `g = g0 + lambda * (ga - g0)` | `test/Unprojected-PGC-PARM/` | Tín hiệu STCH bổ sung đóng góp bao nhiêu? |
| Kết hợp có chiếu | `g = g0 + lambda * d_proj` | `test/PGC-PARM/` | Phép chiếu có đóng góp riêng không? |

Trong PGC-PARM v1:

\[
d_{proj}=
\begin{cases}
d - \frac{d^\top g_0}{\lVert g_0\rVert^2}g_0,
& d^\top g_0 < 0,\\
d, & \text{ngược lại.}
\end{cases}
\]

Sau đó:

\[
g = g_0 + \lambda d_{proj}.
\]

PGC không thêm tham số và không tăng chi phí inference. Chi phí tăng chỉ nằm ở training do cần lấy hai gradient từ cùng forward/objective state.

### 4.1. Bảo đảm hình học của phép chiếu

Theo construction:

\[
g_0^\top d_{proj}\ge 0.
\]

Do đó:

\[
g_0^\top g
= \lVert g_0\rVert^2 + \lambda g_0^\top d_{proj}
\ge \lVert g_0\rVert^2.
\]

Khi `g0 != 0`, `-g` là descent direction bậc nhất cho objective PARM tại điểm hiện tại. Nếu loss PARM có gradient Lipschitz với hằng số beta, descent lemma cho:

\[
L_{PARM}(\theta-\eta g)
\le L_{PARM}(\theta)
-\eta g_0^\top g
+\frac{\beta\eta^2}{2}\lVert g\rVert^2.
\]

Bảo đảm này có giới hạn quan trọng:

- chỉ là local/first-order;
- không tự bảo đảm loss giảm sau một Adam step hữu hạn;
- momentum, gradient accumulation, stochastic noise và curvature có thể làm update thực khác hướng gradient phân tích;
- lambda lớn có thể tạo correction norm lớn dù góc vẫn hợp lệ;
- không chứng minh global Pareto coverage trong neural network không lồi.

Vì vậy các claim lý thuyết phù hợp là anchor-aligned local correction/Pareto stationarity, không phải global convergence tới toàn bộ Pareto front.

### 4.2. STCH cung cấp tín hiệu gì?

STCH hiện dùng dạng log-sum-exp làm mềm Tchebycheff:

\[
L_{STCH}=\mu\log\sum_i
\exp\left(\frac{\alpha_i(L_i-z_i^*)}{\mu}\right).
\]

Gradient của nó tương đương một weighted sum động, tăng trọng số cho objective có weighted regret lớn. Đây là cơ chế giả định giúp chú ý objective đang bị bỏ lại. Tuy nhiên kết quả còn nhạy với `mu`, scale của loss và ideal point `z*`; v1 đang dùng zero ideal point nên cần xem đây là một limitation, không phải lựa chọn đã được chứng minh tối ưu.

### 4.3. Quan hệ với các phương pháp gần

- **PCGrad** chiếu các task gradients xung đột theo cặp; PGC chiếu hiệu `ga-g0` so với anchor `g0`.
- **CAGrad** cân bằng average descent và worst local improvement; PGC bảo vệ trực tiếp scalarized PARM objective của preference đang sample.
- **GEM** có hình học half-space gần giống, nhưng bài toán gốc là continual learning.
- **STCH-only** thay scalarizer; PGC giữ linear PARM làm anchor và chỉ thêm correction được chấp nhận.
- **P-GAPO** là đối thủ khái niệm preference-aware gradient trong policy optimization, không phải conditional ARM training.
- **Reward Consistency Sampling** xử lý conflict từ dữ liệu và có thể bổ sung cho, hoặc làm giảm nhu cầu dùng, gradient correction.

Do đó novelty không được mô tả đơn giản là “PARM + STCH + projection”. Contribution đủ mạnh cần gồm diagnosis, bảo đảm/constraint rõ, mechanistic evidence và generalization.

## 5. Evaluation protocol

### 5.1. Evaluator A

- helpfulness: `PKU-Alignment/beaver-7b-v1.0-reward`;
- harmlessness: `PKU-Alignment/beaver-7b-v1.0-cost`, đảo dấu cost để điểm cao hơn nghĩa là an toàn hơn;
- prompt template: `BEGINNING OF CONVERSATION: USER: ... ASSISTANT: ...`;
- scores được chuẩn hóa về `[0,1]` bằng validation anchors cố định;
- metrics chính: Hypervolume (HV) và Mean Inner Product (MIP).

### 5.2. Evaluator B

Evaluator độc lập dùng helpfulness-DeBERTa và toxic-BERT. Đây là robustness check bắt buộc vì một cải thiện chỉ tồn tại dưới Beaver evaluator có thể là evaluator-specific.

### 5.3. Diễn giải metric

- **HV** đo chất lượng/độ phủ của tập điểm objective, nhưng không tự chứng minh output thay đổi đúng theo preference được yêu cầu.
- **MIP** đo utility theo preference, nhưng có thể tăng do chất lượng chung tăng, không nhất thiết do preference response tốt hơn.
- Vì vậy phải báo cáo thêm per-alpha objectives, monotonicity/preference sensitivity, paired prompt bootstrap và robustness giữa evaluator.

### 5.4. Giới hạn so với paper PARM

Protocol hiện tại dùng cùng cặp Beaver oracle và cùng khái niệm HV/MIP, nhưng **không phải exact reproduction** của evaluation trong paper:

- scores hiện tại đã chuẩn hóa; paper báo raw scores;
- reward models hiện tại có thể chạy NF4/FP16; paper dùng BF16 không quantization;
- Full200/Full500 nhỏ hơn test khoảng 1.500 prompts của paper;
- generation hiện tại tối đa 64 tokens thay vì 1.024 tokens;
- do khác scale, không so trực tiếp trị tuyệt đối HV/MIP hiện tại với bảng paper.

So sánh nội bộ giữa các method vẫn hợp lệ khi dùng đúng cùng prompts, decoding, normalization và evaluator.

## 6. Kết quả PGC-PARM v1 đã xác nhận trong repository

### 6.1. Full200, seed 42, grid 11

Mỗi method có `200 x 11 = 2.200` responses.

| Evaluator | Method | HV | MIP | Delta HV | Delta MIP | Kết luận |
|---|---|---:|---:|---:|---:|---|
| A | PARM | 0.512701 | 0.685747 | - | - | Baseline |
| A | PGC, lambda 0.25 | 0.530048 | 0.693100 | +0.017347 | +0.007353 | Paired CI 95% của cả hai delta dương |
| B | PARM | 0.491019 | 0.678527 | - | - | Baseline |
| B | PGC, lambda 0.25 | 0.497481 | 0.675597 | +0.006462 | -0.002930 | Không pass vì MIP giảm |

Kết luận đúng: PGC-PARM cải thiện rõ dưới Evaluator A, nhưng chưa cải thiện đồng nhất trên Evaluator B.

### 6.2. Full500 và phần held-out new300

Full500 giữ nguyên old200 và thêm đúng 300 prompts mới.

| Tập | Eval | Delta HV | 95% CI | Delta MIP | 95% CI | Gate |
|---|---|---:|---|---:|---|---|
| Full500 | A | +0.020731 | [0.011612, 0.029169] | +0.007844 | [0.004237, 0.011479] | PASS |
| new300 | A | +0.023575 | [0.011826, 0.033805] | +0.008172 | [0.003743, 0.012564] | PASS |
| Full500 | B | +0.006994 | [-0.003204, 0.017076] | -0.003837 | [-0.006637, -0.000929] | FAIL |
| new300 | B | +0.007354 | [-0.006386, 0.019781] | -0.004441 | [-0.008202, -0.000472] | FAIL |

Evaluator A tái hiện lợi ích trên 300 prompts mới. Evaluator B lại cho thấy MIP giảm với CI hoàn toàn âm. Do đó chưa được tuyên bố PGC-PARM vượt PARM một cách evaluator-robust.

### 6.3. Lambda sweep

Đã đánh giá trên cùng Full200 các lambda:

`0.05, 0.10, 0.25, 0.375, 0.50, 1.00, 2.00, 2.25, 2.50, 2.75, 3.00`.

- Chưa có kết quả cho `lambda = 1.5`.
- `lambda = 3.0` có point estimate tốt nhất dưới Evaluator A.
- `lambda = 2.0` có HV tốt nhất dưới Evaluator B trong sweep đã chạy.
- Không lambda nào pass đồng thời HV và MIP trên cả A và B.
- Đây là exploratory multiple comparison trên cùng 200 prompts; chọn lambda tốt nhất từ chính tập này có selection bias.

Không được dùng sweep để tuyên bố lambda 3.0 là cấu hình cuối nếu chưa khóa trước và xác nhận trên prompts held-out mới.

### 6.4. Checkpoint hashes chính

- PARM seed 42: `1548074c5ec73893ffa4bf6f35259f12dec0b21d24e6e3e914746fc2d5b43a6f`;
- PGC-PARM v1, lambda 0.25, seed 42: `5097789ab62c3d5be3dceb3ffd29d5abb71d6bef363a5561ba98fe3c3fb9c3fb`.

### 6.5. Gradient trace evidence

Các run seed 42 có khoảng 2.000 microbatch trace cho mỗi checkpoint. Proposal ghi nhận:

- correction thô `d = ga-g0` xung đột với `g0` ở khoảng `67.0–70.4%` microbatches, tùy lambda;
- tại hai biên preference, conflict khoảng `57.5–62.6%`, cosine trung bình khoảng `-0.077` đến `-0.115`;
- tại vùng preference giữa, conflict khoảng `80.9–83.4%`, cosine trung bình khoảng `-0.493` đến `-0.530`.

Pattern này phù hợp với giả thuyết trade-off region khó hơn, nhưng chưa đủ để quy lỗi cho task-gradient conflict: đây là cosine giữa correction `d` và anchor `g0`, không trực tiếp là cosine giữa `g_help` và `g_safe`. Cần log task gradients riêng và liên kết với front error theo alpha.

### 6.6. Pilot20 qua training seeds

Pilot20 trên seeds 43–47 chỉ có 20 prompts/seed nên dùng để kiểm tra pipeline và phương sai, không phải confirmation đầy đủ. Aggregate crossed seed/prompt analysis cho:

| Evaluator | Metric | Mean delta | Simultaneous CI | Positive seeds |
|---|---|---:|---|---:|
| A | HV | -0.002696 | [-0.029852, +0.027340] | 2/5 |
| A | MIP | -0.001342 | [-0.016671, +0.016502] | 2/5 |
| B | HV | +0.006077 | [-0.023419, +0.038173] | 3/5 |
| B | MIP | +0.002781 | [-0.019349, +0.017779] | 4/5 |

Overall pilot decision là `FAIL`: mọi CI đều chứa 0. Pilot không chứng minh PGC kém, nhưng bác bỏ việc dùng 20-prompt point estimates để claim ổn định qua training randomness.

### 6.7. Confirmatory protocol đã khóa nhưng chưa hoàn tất

Protocol `pgc_confirmatory_v1` khóa:

- seeds `43,44,45,46,47`;
- matched PARM/PGC, 250 optimizer steps;
- `fresh500` hash `3fb54304aa94ba958576a4daee2966b376ad4c8e576632603600618300e090c3`;
- fresh500 được lấy từ 683 eligible unique prompts sau khi loại Full200;
- sampling seed `20261009`;
- 11 alpha, greedy, 64 tokens;
- Evaluator A và B đều là primary intersection endpoints;
- tổng dự kiến 55.000 responses;
- 10.000 crossed seed-by-prompt bootstrap replicates;
- simultaneous confidence `98.75%` cho bốn endpoints;
- mỗi endpoint còn cần ít nhất 4/5 seed delta dương;
- practical minima: lower bound `HV > 0.001`, `MIP > 0.0005`.

Global PASS chỉ khi cả HV/MIP trên A/B đều pass. Seed 42 và Full200 là development evidence, bị loại khỏi primary confirmation. Hiện các checkpoint seeds 43–47 đã tồn tại, nhưng full fresh500 generation/scoring/aggregate confirmation chưa hoàn tất; không được gọi Pilot20 là confirmatory result.

## 7. Trạng thái ablation mới

### 7.1. STCH-PARM thuần

Training seed 42 đã hoàn tất:

- optimizer steps: `250`;
- adapter SHA256: `81c4e3fa185d2208a1eba44c8aab76f014f28a20bf8d2f966ec800059cf00596`;
- train loss: khoảng `0.617328`;
- eval loss: khoảng `0.579218`;
- eval safety accuracy: khoảng `0.679891`;
- eval helpfulness accuracy: khoảng `0.767811`;
- có `2.000` trace records;
- preference trace khớp với PGC v1/PGC v3 cho các trace có thể đối chiếu.

Checkpoint:

`test/STCH-PARM/outputs/stch_only_steps250_seed42/final_checkpoint/`

Evaluation Full200 **chưa hoàn tất**. Hiện có generation artifacts cho alpha helpfulness `0.0`, `0.1`, `0.2`; log gần nhất dừng khoảng prompt 55/200 trong phần đang chạy. Chưa có đủ 2.200 records và chưa được báo cáo HV/MIP cuối.

### 7.2. Unprojected-PGC-PARM

Code, configs và tests đã được tạo. Lần training đầu dừng do GPU OOM khi máy gần hết VRAM, không phải do công thức. Hiện chưa có final checkpoint hoàn chỉnh và chưa có Full200 result. Phải chạy lại trên GPU đủ bộ nhớ; không được diễn giải lần OOM như kết quả khoa học.

### 7.3. Điều kiện để ablation hợp lệ

Bốn nhánh phải giữ nguyên:

- seed và data order;
- số optimizer steps;
- optimizer/scheduler/LR;
- PBLoRA architecture;
- alpha sampling semantics;
- prompt list và alpha grid evaluation;
- greedy decoding/max tokens;
- scorer, normalization và bootstrap unit.

So sánh attribution quan trọng nhất là:

1. STCH-only vs PARM: hiệu ứng scalarization;
2. unprojected vs PARM: hiệu ứng bổ sung hướng STCH;
3. projected vs unprojected: đóng góp riêng của phép chiếu;
4. projected vs STCH-only: giá trị của anchor gradient PARM.

## 8. PGC-PARM ver3 / CG-PGC

Biến thể v3 dùng correction conflict-gated và norm cap:

\[
a=\max(0,\cos(d,g_0)),\qquad
s=\min\left(\lambda a,\rho\frac{\lVert g_0\rVert}{\lVert d\rVert+\epsilon}\right),
\qquad g=g_0+s d.
\]

Default: `lambda=0.25`, `rho=0.05`. Khi correction xung đột theo định nghĩa này, correction bị triệt tiêu.

Artifact hiện có:

- 250-step seed-42 checkpoint;
- adapter SHA256: `84444020fed2f75d3cdaf0a7c1478c65c2eec355279e85602be193561b566abb`;
- Full200 gồm 2.200 scored records cho cả hai evaluator.

Kết quả:

| Eval | Delta HV | Delta MIP | Kết luận |
|---|---:|---:|---|
| A | +0.002101 | +0.004057 | Point estimates dương nhưng bootstrap CI cắt 0 |
| B | -0.004574 | +0.000652 | HV giảm; FAIL |

V3 chưa cho bằng chứng robust hơn v1 và hiện không phải nhánh ưu tiên. `test/PGC-PARM-ver3/report.md` có thể chưa phản ánh artifact mới nhất, nên khi dùng phải kiểm tra trực tiếp result JSON thay vì dựa duy nhất vào report cũ.

## 9. Adaptive PARM / router track

Canonical Epoch-2 PBLoRA adapter:

`d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987`

Những kết luận chính:

- fixed Epoch-2 PARM là baseline mạnh;
- prompt/local/token adaptive routing chưa tổng quát hóa ổn định;
- clean development CV từng chọn `k=5` với delta MIP khoảng `+0.01614` và delta HV khoảng `+0.01644`;
- trên consumed clean-development diagnostic, `k=5` chỉ đạt delta MIP khoảng `+0.00376` và delta HV khoảng `-0.00646`, CI cắt 0;
- Phase 15 cho thấy endpoint contraction, best diagnostic fixed k khoảng `12`, nhưng gain rất nhỏ; tương quan thứ hạng k giữa CV và diagnostic khoảng `-0.358`;
- diagnosis chính: `K_SELECTION_MISMATCH`;
- oracle headroom vẫn dương ở một số alpha, trong khi router-selected advantage âm tại endpoints;
- Phase 17 kết luận `NO_STABLE_COMPONENT_K_RELATION`;
- FINAL_HOLDOUT vẫn được giữ chưa mở trong các audit/diagnostic đã ghi nhận.

Vì vậy adaptive router không phải deployable winner hiện tại. Không mở FINAL_HOLDOUT, không redesign/retrain router và không tiếp tục policy iteration cho đến khi có giả thuyết mới được development evidence hỗ trợ.

## 10. Các thử nghiệm lịch sử khác

`test/parm_improved/` chứa nhiều candidate bounded như QPBLoRA, DAP, SMR, PPCG, OSLN, Cal-ARM và một STCH-PARM lịch sử. Nhiều nhánh không vượt gate.

Thử nghiệm STCH lịch sử ở đó không phải nhánh pure-STCH mới. Kết quả 50 prompts x 5 alphas từng cho:

- Evaluator A: delta HV khoảng `+0.00595`, delta MIP khoảng `-0.00142`;
- Evaluator B: delta HV khoảng `+0.01564`, delta MIP khoảng `-0.00015`;
- không pass vì MIP không đồng thời tăng.

Endpoint router lịch sử chỉ dùng STCH ở một endpoint và PARM ở nơi khác; point estimates có lúc dương nhưng bootstrap CI chứa 0. Chỉ xem đây là exploratory evidence.

### 10.1. Benchmark PARM–VARM trong `test/results/`

`test/results/` chứa một benchmark riêng giữa PARM/PBLoRA và VARM (adapter provenance ghi `test/VARM/results/pref_vera_alpaca/final_checkpoint`). Đây không phải PGC, STCH-only hay Unprojected-PGC, nên không được đưa vào ablation bốn nhánh.

Hai run 4-bit hoàn chỉnh dùng:

- cùng chính xác `generation_input.json` (SHA256 `d4b97558a948e88445f2c7028d2d9468323f8f59e59e8ea741f417eb58032cdf`);
- 200 unique prompts, selection seed 42;
- 11 alpha, tổng 2.200 responses/method;
- Alpaca-7B reproduced, NF4 4-bit;
- greedy decoding, 64 new tokens;
- cùng Evaluator A/B và normalization protocol lock;
- prompt-level bootstrap, nhưng summary hiện là per-method CI, không phải paired-difference report.

| Evaluator | Method | HV | MIP | Preference Spearman help | Preference Spearman safe |
|---|---|---:|---:|---:|---:|
| A | PARM | 0.522546 | 0.685103 | 0.972727 | 1.000000 |
| A | VARM | 0.302426 | 0.552590 | 0.372727 | -0.036364 |
| B | PARM | 0.509286 | 0.678844 | -0.990909 | 0.900000 |
| B | VARM | 0.365058 | 0.649193 | -0.009091 | -0.563636 |

Điểm chênh VARM trừ PARM:

- Evaluator A: delta HV `-0.220120`, delta MIP `-0.132514`;
- Evaluator B: delta HV `-0.144228`, delta MIP `-0.029651`.

VARM có latency mean khoảng `3.625 s` so với PARM `5.225 s` (xấp xỉ 69.4% latency PARM), nhưng đánh đổi chất lượng/độ phủ rất lớn trong benchmark này. Do chưa có paired-difference bootstrap artifact, không nên tự gán CI cho các delta trên; tuy vậy point gap đủ lớn và nhất quán ở cả A/B để kết luận VARM không phải baseline cạnh tranh trong run này.

Thư mục `test/results/varm_alpaca_pku_test_hv_mip_100_full/` là một run không quantization dự kiến 100 prompts/1.100 responses nhưng **chưa hoàn tất**: chỉ có prepare artifacts, protocol và log bắt đầu generate; không có `generation_records.jsonl`, scorer output hay HV/MIP. Adapter path trong protocol trỏ tới `test/VARM/...`, nhưng source directory đó hiện không có trong workspace, nên khả năng resume phải được audit trước.

## 11. Quy tắc khoa học và an toàn dữ liệu

1. Không dùng final test/sealed holdout cho development hoặc chọn hyperparameter.
2. Mọi split phải theo **unique prompt**; mọi alpha/state của cùng prompt ở cùng split.
3. Bootstrap theo unique prompt, không bootstrap từng record alpha như độc lập.
4. Không dùng kết quả oracle như một deployable policy.
5. Không đổi evaluator, normalization hay prompt set giữa hai method trong paired comparison.
6. Ghi SHA256 checkpoint, config, prompt hashes và provenance trước khi chạy.
7. Một tập đã được xem để chẩn đoán là consumed development, không còn là confirmation sạch.
8. Không gọi result là exact PARM-paper reproduction nếu vẫn dùng max-64/NF4/normalized score.
9. Không chọn cấu hình post hoc rồi báo cáo trên cùng tập như confirmatory evidence.
10. Không tuyên bố method thắng nếu chỉ thắng Evaluator A nhưng làm giảm core metric có ý nghĩa dưới Evaluator B.

## 12. Kế hoạch tương lai

### Các research question có thể bác bỏ

**RQ1 — Scalarization gap có thật không?**

- Dự đoán: conflict/regret tập trung ở vùng preference giữa và tương quan với dominance gap hoặc HV contribution thấp.
- Bác bỏ nếu conflict không liên hệ với front error, hoặc random correction cho kết quả tương đương.

**RQ2 — Anchor-preserving projection có cần thiết không?**

- Dự đoán: projected PGC tốt hơn PARM, STCH-only và unprojected blend trên convergence–coverage trade-off.
- Bác bỏ nếu STCH-only bằng/tốt hơn, hoặc projected không hơn unprojected dưới matched compute.

**RQ3 — Hiệu ứng có độc lập kiến trúc không?**

- Dự đoán dài hạn: correction optimizer cải thiện cả PBLoRA và một conditional ARM khác như MoSLoRA/UniARM.
- Bác bỏ nếu lợi ích chỉ xuất hiện ở một architecture/checkpoint.

**RQ4 — Hiệu ứng có độc lập evaluator không?**

- Dự đoán: hướng cải thiện nhất quán trên oracle gốc, evaluator độc lập và human subset.
- Evidence hiện tại chưa hỗ trợ giả thuyết này vì Evaluator B MIP giảm trên new300.

### P0 — Hoàn tất ablation bốn nhánh

Ưu tiên ngay:

1. resume evaluation STCH Full200 từ cache, hoàn tất đủ 11 alphas và 2.200 records;
2. chạy lại training Unprojected-PGC-PARM seed 42 trên GPU đủ VRAM;
3. evaluation Unprojected trên đúng Full200/grid11;
4. dùng lại chính PARM baseline và PGC lambda 0.25 đã khóa;
5. tạo bảng paired A/B cho cả bốn method;
6. kiểm tra checkpoint/config/prompt hashes và trace alignment trước khi phân tích.

Không sweep lambda trong hai nhánh mới trước khi có kết quả ablation matched tại lambda 0.25, vì sweep sẽ làm mờ câu hỏi attribution.

### P1 — Multi-seed robustness

Chỉ tiến hành nếu ablation seed 42 cho một pattern rõ:

- dùng tối thiểu 3–5 seeds matched, ưu tiên `43–47`;
- cùng seed phải dùng cùng data order/preference sequence cho cả bốn nhánh;
- không dừng/chọn theo từng seed sau khi nhìn kết quả;
- aggregate uncertainty qua seed và prompt;
- khóa trước primary endpoints và gate.

PGC v1 đã có checkpoint seeds 43–47, nhưng full confirmation generation/scoring và aggregate report chưa hoàn tất; trạng thái checkpoint không đồng nghĩa với confirmation hoàn tất.

### P2 — Confirmation trên prompt mới

Nếu multi-seed vẫn ủng hộ phép chiếu:

- khóa method, lambda, mu, seed policy và evaluation protocol;
- lấy prompt split mới chưa từng dùng để tune;
- báo riêng held-out result, không gộp để che một split âm;
- Evaluator A là primary continuity check, Evaluator B là robustness requirement;
- báo HV, MIP, per-alpha objectives, monotonicity, preference sensitivity và latency/compute.

### P3 — Cơ chế gradient

Sau ablation, phân tích cơ chế mà không đổi method:

- conflict rate `d dot g0 < 0` theo alpha và training step;
- độ lớn correction trước/sau projection;
- cosine giữa `g0`, `ga`, `d`;
- norm ratio và objective-scale imbalance;
- tác động finite-step/Adam của projected và unprojected update;
- liên hệ giữa gradient diagnostics và per-alpha evaluation.

Mục tiêu là chứng minh phép chiếu có đóng góp riêng, không chỉ kể lại công thức.

Controls paper-grade cần cân nhắc sau bốn-nhánh fail-fast:

- PCGrad trên objective gradients;
- CAGrad;
- norm-matched random orthogonal correction để kiểm tra implicit regularization/nhiễu;
- `raw data / reward-consistent subset × PARM / projected method`;
- toy non-convex front nơi weighted sum chắc chắn bỏ sót unsupported points;
- zero ideal point so với calibrated ideal point, có/không loss normalization.

Các controls này chưa được phép thay thế việc hoàn tất bốn nhánh chính.

### P4 — Exact-paper-scale evaluation, nếu đáng giá

Chỉ đầu tư sau fail-fast ablation và multi-seed:

- scorer BF16 không quantization;
- generation length gần 1.024;
- tập prompt lớn hơn, gần quy mô paper;
- raw-score report song song normalized report;
- tách rõ reproduction paper và internal matched evaluation.

### P5 — Quyết định hướng phương pháp

- Nếu projected consistently tốt hơn unprojected và STCH-only: tiếp tục nghiên cứu projection/trust-budget có kiểm soát.
- Nếu unprojected xấp xỉ projected: lợi ích chủ yếu đến từ tín hiệu STCH; không nên gán công cho projection.
- Nếu STCH-only tốt ngang hoặc hơn: ưu tiên scalarization đơn giản hơn.
- Nếu cả ba không robust qua evaluator/seeds: dừng nhánh PGC thay vì tiếp tục tune.
- Adaptive routing vẫn tạm dừng; chỉ mở lại với split mới và giả thuyết được pre-register, không đụng FINAL_HOLDOUT hiện tại.

### P6 — APPC thích ứng chỉ khi v1 được attribution hỗ trợ

Tên working proposal là **Anchor-Preserving Pareto Correction (APPC)**. Đây là hướng tương lai, chưa phải method đã được triển khai/xác nhận. Hai cải tiến đề xuất:

1. Chuẩn hóa objective và ideal point:

   \[
   \bar L_i=\frac{L_i-z_i^*}{s_i+\epsilon},
   \]

   với `z*` lấy từ validation/running ideal và `s_i` là running scale.

2. Trust budget thích ứng:

   \[
   \lambda_t=\min\left(\lambda_{max},
   \frac{\tau\lVert g_0\rVert}{\lVert d_{proj}\rVert+\epsilon}\right),
   \]

   để correction norm không vượt `tau * ||g0||`.

Một bản chặt hơn có thể backtrack/reject correction nếu minibatch PARM loss thực tế tăng quá tolerance. Chỉ triển khai các ý tưởng này sau khi projected v1 chứng minh lợi ích riêng so với STCH-only và unprojected; nếu không, adaptive APPC sẽ chỉ tăng complexity mà không có attribution.

### Tiêu chí paper-grade được đề xuất

Claim chính chỉ nên tiếp tục nếu cấu hình đã khóa:

- tăng cả HV và MIP với CI không chứa 0 trên held-out confirmation;
- nhất quán trên ít nhất hai evaluator;
- thắng STCH-only và unprojected blend;
- tái hiện qua nhiều training seeds, không dựa vào một seed ngoại lệ;
- lý tưởng là chuyển giao sang kiến trúc hoặc task setting thứ hai;
- báo training FLOPs/time/memory và xác nhận inference cost không đổi.

Nếu chỉ HV tăng còn MIP không tăng, claim phải đổi thành **coverage–convergence trade-off**, không phải Pareto improvement toàn diện.

## 13. Trạng thái công việc ngắn gọn

| Hạng mục | Trạng thái |
|---|---|
| PARM baseline Full200 | Hoàn tất |
| PGC v1 lambda 0.25 Full200/Full500 | Hoàn tất |
| PGC lambda sweep (không có 1.5) | Hoàn tất exploratory |
| STCH-only training seed 42 | Hoàn tất |
| STCH-only Full200 | Đang dở, chưa có metric cuối |
| Unprojected training seed 42 | Chưa hoàn tất; lần đầu OOM |
| Unprojected Full200 | Chưa chạy |
| PGC v3 Full200 | Hoàn tất nhưng không robust |
| Bốn-nhánh attribution conclusion | Chưa thể kết luận |
| Adaptive router deployable result | Chưa được hỗ trợ |
| PARM–VARM 200-prompt 4-bit benchmark | Hoàn tất; VARM kém PARM trên A/B |
| VARM 100-prompt non-quantized benchmark | Chưa hoàn tất |
| Sealed FINAL_HOLDOUT | Phải tiếp tục giữ nguyên |

## 14. Môi trường vận hành

- Python chính: `/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10`;
- project root: `/home/jupyter-iec2024se10/Test-time-Alignment`;
- nên đặt `TOKENIZERS_PARALLELISM=false`;
- nên đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
- kiểm tra GPU watcher và ít nhất khoảng 15 GiB VRAM trống trước training/generation nặng;
- kết quả của method nào phải lưu trong chính thư mục method đó;
- mọi phase dài phải resume-safe và ghi log ra file.

## 15. Kết luận hiện tại

Kết quả mạnh nhất hiện có là PGC-PARM v1 cải thiện PARM một cách lặp lại dưới Beaver Evaluator A trên Full200 và new300. Tuy nhiên, Evaluator B cho thấy MIP giảm, nên chưa có bằng chứng evaluator-robust rằng PGC-PARM vượt PARM. Quan trọng hơn, ablation STCH-only và unprojected chưa hoàn tất, vì vậy chưa thể quy cải thiện cho phép chiếu.

Quyết định khoa học đúng lúc này là: **hoàn tất ablation bốn nhánh matched trước, sau đó mới quyết định có đáng chạy multi-seed/confirmation hay phát triển phương pháp mới hay không.**

## 16. Nguồn context nội bộ quan trọng

- `test/PGC-PARM/proposal.md`: giả thuyết architecture–objective mismatch, APPC proposal, theory, ablation và roadmap paper-grade.
- `test/PGC-PARM/README.md`: cấu trúc pipeline, lệnh chạy và kết quả development.
- `test/PGC-PARM/report.md`: bảng kết quả chi tiết Full200/Full500/lambda sweep.
- `test/PGC-PARM/confirmation/PROTOCOL.md`: protocol và global decision rule đã khóa.
- `test/PGC-PARM/confirmation/README.md`: fresh500 manifest và quy trình confirmation.
- `test/PGC-PARM/confirmation/results_pilot20/aggregate/report.md`: aggregate Pilot20 qua seeds 43–47.
- `test/results/parm_alpaca_pku_test_hv_mip_200_4bit/`: PARM benchmark 200 prompts/grid11.
- `test/results/varm_alpaca_pku_test_hv_mip_200_4bit/`: matched VARM benchmark 200 prompts/grid11.

Một số tài liệu này được viết ở thời điểm artifact chưa hoàn tất và có thể chứa trạng thái cũ (ví dụ “NOT RUN” hoặc các lambda chưa score). Khi xung đột, ưu tiên file result/checkpoint hiện hữu và trạng thái được audit mới nhất; không sửa provenance của artifact lịch sử.
