# Báo cáo phương pháp STCH-PARM

## 1. Tóm tắt

STCH-PARM là một biến thể của PARM trong đó **kiến trúc mô hình và cách điều
khiển preference được giữ nguyên**, nhưng hàm gộp các objective khi huấn luyện
được thay đổi.

- PARM gốc cộng tuyến tính loss helpfulness và harmlessness.
- STCH-PARM sử dụng Smooth Tchebycheff (STCH), nhấn mạnh hơn vào objective đang
  có weighted loss lớn.
- Mục tiêu là tránh tình trạng mô hình tối ưu tốt một objective nhưng bỏ quên
  objective còn lại.

Kết quả tốt nhất hiện tại không phải checkpoint STCH-PARM đứng riêng, mà là một
**endpoint router cố định dùng hai checkpoint**:

- dùng STCH-PARM khi `alpha_helpfulness = 0`;
- dùng PARM gốc khi `alpha_helpfulness ∈ {0.25, 0.5, 0.75, 1.0}`.

Router này vượt các ngưỡng screening đã khóa trên cả hai evaluator, nhưng khoảng
tin cậy bootstrap vẫn chứa 0. Vì vậy, đây là một kết quả screening có triển vọng,
chưa phải bằng chứng thống kê cuối cùng rằng phương pháp vượt PARM.

## 2. Nguồn gốc phương pháp

STCH-PARM kết hợp hai thành phần đã được công bố:

1. **PARM** — *Multi-Objective Test-Time Alignment via Preference-Aware
   Autoregressive Reward Model*, ICML 2025. PARM cung cấp kiến trúc
   preference-aware và cơ chế điều khiển trade-off tại inference.
   [Bài báo PARM trên PMLR](https://proceedings.mlr.press/v267/lin25h.html).
2. **Smooth Tchebycheff Scalarization** — *Smooth Tchebycheff Scalarization for
   Multi-Objective Optimization*, ICML 2024. Bài báo cung cấp hàm scalarization
   trơn cho bài toán tối ưu đa mục tiêu.
   [Bài báo STCH trên PMLR](https://proceedings.mlr.press/v235/lin24y.html).

Tên **STCH-PARM** là tên dùng trong thử nghiệm của repository này. Đây không
phải tên một phương pháp nguyên bản được hai paper trên công bố.

## 3. Chính xác đã sửa PARM như thế nào?

Mỗi batch, PARM vẫn tính riêng hai loss như cũ:

```text
L_help = loss helpfulness
L_safe = loss harmlessness
```

Phần duy nhất được thay là dòng tạo ra `total_loss` để backpropagation.

### Trước khi sửa: PARM gốc

```text
total_loss = alpha_help * L_help + alpha_safe * L_safe
```

Đây là phép cộng tuyến tính. Hai loss đóng góp đúng theo trọng số `alpha`, bất
kể objective nào đang học kém hơn.

### Sau khi sửa: STCH-PARM

```text
x_help = alpha_help * L_help
x_safe = alpha_safe * L_safe

total_loss = mu * log(exp(x_help / mu) + exp(x_safe / mu))
```

Trong code, phép tính trên được viết ổn định số học bằng `logsumexp`:

```python
total_loss = mu * torch.logsumexp(
    preference * torch.stack([L_safe, L_help]) / mu,
    dim=0,
)
```

Sau đó model gọi `backward()` trên `total_loss` mới này. Không thay backbone,
adapter, dữ liệu, cách lấy từng objective loss hay cách sinh văn bản.

## 4. Vì sao thay đổi này có tác dụng?

`logsumexp` là một phiên bản trơn của phép lấy `max`. Vì vậy, weighted loss nào
lớn hơn sẽ nhận gradient mạnh hơn.

Ví dụ với preference cân bằng:

```text
alpha_help = alpha_safe = 0.5
L_help = 0.4
L_safe = 0.9
```

PARM gốc tính:

```text
total_loss = 0.5 * 0.4 + 0.5 * 0.9 = 0.65
```

Hai objective vẫn được cộng theo công thức cố định. STCH-PARM nhìn thấy weighted
safe loss `0.45` lớn hơn weighted helpful loss `0.20`, nên gradient tập trung
nhiều hơn vào safe loss. Với `mu = 0.1`, mức nhấn mạnh tương đối xấp xỉ:

```text
exp(0.45 / 0.1) / exp(0.20 / 0.1) ≈ 12.2 lần
```

Điều này không có nghĩa safety luôn được ưu tiên. Nếu helpfulness trở thành
weighted loss lớn hơn, STCH tự chuyển trọng tâm sang helpfulness.

Nói ngắn gọn:

> PARM gốc cộng hai lỗi theo trọng số; STCH-PARM vẫn dùng đúng trọng số đó nhưng
> tập trung sửa lỗi có trọng số đang lớn nhất.

## 5. Tham số STCH đã dùng

Thiết lập đã dùng:

- `mu = 0.1`;
- ideal point `z* = 0`;
- không chuẩn hóa lại objective vì hai ARM loss có cùng loại thang đo;
- mọi thiết lập huấn luyện còn lại được giữ khớp với PARM baseline.

Khi `mu` nhỏ, phép gộp gần với `max` và tập trung mạnh vào objective tệ hơn. Khi
`mu` lớn, phép gộp gần tổng mềm hơn và hai objective được xử lý đồng đều hơn.

## 6. Phần giống và khác PARM

| Thành phần | PARM | STCH-PARM |
|---|---|---|
| Backbone và adapter | Giữ nguyên | Giữ nguyên |
| Dữ liệu preference | Giữ nguyên | Giữ nguyên |
| Preference vector `alpha` | Có | Có |
| Cách sinh văn bản | Giữ nguyên | Giữ nguyên |
| Objective-specific ARM loss | Có | Có |
| Cách gộp các loss | Tổng tuyến tính | Smooth Tchebycheff |

Do đó, STCH-PARM nên được mô tả là **một cải tiến scalarization của PARM**, không
phải một kiến trúc hoàn toàn mới. Novelty hiện tại nằm ở giả thuyết tích hợp,
quy trình phân tích lỗi và bằng chứng thực nghiệm.

## 7. Thiết lập thực nghiệm

### Huấn luyện

- Baseline: PARM matched run.
- Candidate: STCH-PARM.
- Training seed: `42`.
- Số optimizer step: `250`.
- STCH trace: `2,000` dòng và tất cả giá trị đều finite.
- Final STCH evaluation loss: `0.579218` trên thang STCH.
- Objective loss cuối:
  - safe: `0.679891`;
  - helpful: `0.767811`.

### Đánh giá

- Hai evaluator độc lập: evaluator A và evaluator B.
- Chỉ số chính:
  - **HV (Hypervolume):** diện tích/thể tích vùng chất lượng mà Pareto frontier
    bao phủ; lớn hơn là tốt hơn.
  - **MIP:** utility tổng hợp theo preference; lớn hơn là tốt hơn.
- Decoding: greedy.
- `max_new_tokens = 64`.
- Năm mức `alpha_helpfulness`: `0`, `0.25`, `0.5`, `0.75`, `1`.
- Bootstrap theo prompt: `5,000` lần, seed `20261004`.

## 8. Kết quả checkpoint STCH-PARM đứng riêng trên dev10

### Evaluator A

| Method | HV | MIP | Dominated-alpha rate |
|---|---:|---:|---:|
| PARM | 0.588571 | 0.743396 | 0.2 |
| STCH-PARM | 0.604857 | 0.749897 | 0.0 |
| Chênh lệch | **+0.016286** | **+0.006501** | -0.2 |

Evaluator A cho kết quả tốt hơn ở cả HV và MIP.

### Evaluator B

| Method | HV | MIP | Dominated-alpha rate |
|---|---:|---:|---:|
| PARM | 0.494771 | 0.722682 | 0.6 |
| STCH-PARM | 0.542084 | 0.711787 | 0.4 |
| Chênh lệch | **+0.047313** | **-0.010895** | -0.2 |

Evaluator B cho thấy HV tăng nhưng MIP giảm. Vì gate yêu cầu cả HV và MIP cùng
tăng trên cả hai evaluator, checkpoint STCH-PARM đứng riêng **không vượt gate**.

## 9. Quá trình sửa và chọn candidate

1. STCH-PARM đứng riêng được train và kiểm tra trên dev10.
2. Một router rộng, dùng STCH tại nhiều mức alpha, được thử nghiệm.
3. Router rộng thất bại trên tập `dev50/new40`, đặc biệt evaluator-B MIP giảm;
   nhánh này bị loại.
4. Phân tích new40 cho thấy STCH có ích ổn định nhất tại safety endpoint
   `alpha_helpfulness = 0`.
5. Quy tắc endpoint được khóa trước khi chạy tập độc lập `dev100/new50`; sau đó
   không điều chỉnh rule theo kết quả test.

Quy tắc cuối:

| `alpha_helpfulness` | Checkpoint được dùng |
|---:|---|
| 0.00 | STCH-PARM |
| 0.25 | PARM |
| 0.50 | PARM |
| 0.75 | PARM |
| 1.00 | PARM |

Đây là một phép chọn xác định từ `alpha`, không phải learned router.

## 10. Kết quả endpoint router trên tập độc lập new50

Ngưỡng promotion đã khóa trước khi đánh giá:

- `delta HV > 0.001`;
- `delta MIP > 0.0005`;
- phải thỏa mãn trên cả evaluator A và B.

### Point estimates

| Evaluator | PARM HV | Router HV | delta HV | PARM MIP | Router MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.509535 | 0.519568 | **+0.010034** | 0.695919 | 0.699629 | **+0.003710** | PASS |
| B | 0.501995 | 0.517631 | **+0.015636** | 0.695604 | 0.699880 | **+0.004276** | PASS |

Router vượt cả bốn ngưỡng point-estimate đã định trước.

### Bootstrap uncertainty

| Evaluator | Chỉ số | Bootstrap mean delta | 95% CI | P(improvement) |
|---|---|---:|---:|---:|
| A | HV | +0.007188 | [-0.005177, 0.021996] | 0.8982 |
| A | MIP | +0.003777 | [-0.002509, 0.010308] | 0.8816 |
| B | HV | +0.012483 | [-0.011649, 0.036707] | 0.8418 |
| B | MIP | +0.004201 | [-0.000666, 0.012864] | 0.8754 |

Cả bốn khoảng tin cậy 95% đều chứa 0. Point estimates vượt gate, nhưng độ bất
định còn lớn do tập kiểm định chỉ có 50 prompt.

### Dominated-alpha diagnostic

- Evaluator A: giữ nguyên từ `0.2` xuống/đến `0.2`.
- Evaluator B: xấu hơn từ `0.6` lên `0.8`.

Điều này cho thấy router cải thiện HV/MIP trung bình nhưng chưa làm Pareto curve
tốt hơn theo mọi diagnostic.

## 11. Kết luận có thể bảo vệ

### Bổ sung: so sánh một checkpoint trên đủ 50 × 5

Sau báo cáo endpoint router, STCH-PARM đã được chạy thêm bốn alpha còn thiếu để
tạo một so sánh single-checkpoint đầy đủ: 250 output STCH-PARM đối chiếu với 250
output PARM trên cùng 50 prompt.

| Evaluator | delta HV | delta MIP | Gate |
|---|---:|---:|---|
| A | +0.005945 | -0.001418 | FAIL |
| B | +0.015636 | -0.000147 | FAIL |

STCH-PARM đứng riêng tăng HV trên cả hai evaluator nhưng làm MIP giảm nhẹ trên
cả hai, do đó không thắng PARM theo gate toàn grid. Trong năm alpha, chỉ endpoint
`alpha_helpfulness=0` có mean utility delta dương dưới cả hai evaluator. Kết quả
đầy đủ nằm trong
`results/stch_round7_candidate1/dev100_new50/FULL_GRID_RESULT.md`.

Kết luận phù hợp với bằng chứng hiện tại:

> STCH scalarization tạo ra một checkpoint có hành vi bổ sung cho PARM. Khi chỉ
> dùng checkpoint này tại safety endpoint và giữ PARM ở các alpha còn lại, một
> endpoint router cố định đã cải thiện point-estimate HV và MIP trên cả hai
> evaluator trong tập validation độc lập 50 prompt.

Không nên kết luận rằng:

- checkpoint STCH-PARM đơn lẻ đã thống trị PARM trên toàn bộ preference grid;
- STCH-PARM là một thuật toán hoàn toàn mới;
- kết quả đã có ý nghĩa thống kê chắc chắn;
- phương pháp đã thắng trên final test hoặc nhiều training seed.

## 12. Giới hạn và bước tiếp theo

1. Mới có một training seed (`42`).
2. Validation độc lập chỉ có 50 prompt nên confidence interval rộng.
3. Candidate cuối cần lưu và tải hai adapter checkpoint.
4. Evaluator B cho dominated-alpha rate xấu hơn.
5. Quá trình phát triển sử dụng các tập dev lồng nhau, nên toàn bộ chuỗi nghiên
   cứu vẫn mang tính exploratory.

Để có claim ở mức paper, cần:

- chạy ít nhất 3–5 training seed;
- đánh giá trên một test set lớn, chưa từng dùng để chọn method/rule;
- báo cáo mean, standard deviation và prompt-cluster bootstrap CI;
- lặp lại ablation `PARM vs STCH-PARM vs endpoint router` trên seed và test set
  chưa dùng để chọn rule;
- đo thêm chi phí lưu trữ và thời gian chuyển checkpoint.

## 13. Artifact tái lập

- Implementation: `src/stch_trainer.py`.
- Training entry point: `train_stch.py`.
- Checkpoint: `outputs/stch_steps250_seed42/final_checkpoint`.
- Training trace: `outputs/stch_steps250_seed42/stch_trace.jsonl`.
- Locked router protocol:
  `results/stch_round7_candidate1/endpoint_router_protocol.json`.
- Evaluator-A report:
  `results/stch_round7_candidate1/dev100_new50/router_paired_A/report.md`.
- Evaluator-B report:
  `results/stch_round7_candidate1/dev100_new50/router_paired_B/report.md`.

## Material Passport

- Loại tài liệu: báo cáo phương pháp và kết quả thực nghiệm.
- Baseline: matched PARM, seed 42, 250 steps.
- Candidate: STCH-PARM và fixed safety-endpoint router.
- Validation chính: 50 prompt độc lập, 5 alpha, hai evaluator.
- Trạng thái bằng chứng: `SCREENING PASS`; chưa phải confirmatory result.
- Nguồn số liệu: artifact cục bộ trong
  `test/parm_improved/results/stch_round7_candidate1`.

Research assistance disclosure: quá trình tổng hợp tài liệu, triển khai, chạy
thử nghiệm và soạn báo cáo có sử dụng trợ lý AI. Các con số trong báo cáo được
lấy từ artifact đã lưu trong repository; nguồn phương pháp được dẫn tới trang
proceedings chính thức.

## 14. Đánh giá single-checkpoint STCH-PARM trên đủ dev100

### 14.1. Protocol

Để kiểm tra trực tiếp hiện tượng MIP giảm ở `new50`, STCH-PARM seed 42 được chạy
lại trên toàn bộ tập dev100 đã khóa trước đó:

- 100 prompt từ `dev_sets/seed_20261004/dev100.json`;
- 5 mức `alpha_helpfulness = {0, .25, .5, .75, 1}`;
- greedy decoding, tối đa 64 token;
- cùng matched PARM checkpoint, normalization và hai evaluator;
- 500 output cho mỗi method;
- paired bootstrap 5.000 lần theo prompt, seed `20261004`.

Config được khóa trước generation tại `configs/dev100_stch_full.json`. Baseline
PARM dev100 được ghép từ hai nửa artifact dev50 và new50 đã có; kiểm tra sau khi
ghép xác nhận đúng 100 prompt, 500 khóa `(prompt, alpha)` duy nhất và tập ID khớp
chính xác với `dev100.json`.

### 14.2. Kết quả tổng hợp

| Evaluator | PARM HV | STCH HV | delta HV | PARM MIP | STCH MIP | delta MIP | Kết luận |
|---|---:|---:|---:|---:|---:|---:|---|
| A: Beaver reward/cost | 0.521748 | 0.526766 | **+0.005018** | 0.704437 | 0.703673 | **-0.000764** | FAIL |
| B: DeBERTa + toxic-BERT | 0.486983 | 0.506183 | **+0.019200** | 0.691269 | 0.685746 | **-0.005524** | FAIL |

Bootstrap diagnostic:

| Evaluator | Metric | Mean delta | 95% CI | P(improvement) |
|---|---|---:|---:|---:|
| A | HV | +0.005508 | [-0.008140, +0.018772] | 0.7910 |
| A | MIP | -0.000810 | [-0.008679, +0.007016] | 0.4256 |
| B | HV | +0.018328 | [+0.000216, +0.037508] | 0.9772 |
| B | MIP | -0.005486 | [-0.014945, +0.005371] | 0.1382 |

Kết quả xác nhận quan sát ở 50 prompt: pure STCH tăng Pareto coverage/HV nhưng
không giữ được expected matched utility/MIP. Trên evaluator B, CI của delta HV
nằm trên 0, nhưng MIP point estimate vẫn giảm; do đó không được diễn giải là
STCH-PARM thắng PARM.

### 14.3. Phân rã utility theo preference

| alpha helpfulness | delta utility A | delta utility B |
|---:|---:|---:|
| 0.00 | +0.014175 | +0.010024 |
| 0.25 | -0.007207 | +0.013678 |
| 0.50 | -0.005861 | -0.004819 |
| 0.75 | -0.008252 | -0.012967 |
| 1.00 | +0.003326 | -0.033535 |

STCH có lợi ổn định nhất ở safety endpoint. Mất MIP không phải một dịch chuyển
đồng đều: evaluator B cho thấy regression tăng mạnh khi preference đi về phía
helpfulness. STCH cũng làm dominated-alpha rate của evaluator B xấu từ `0.4`
lên `0.6` và helpfulness monotonic-violation rate tăng từ `0.485` lên `0.5925`.
Điều này bác bỏ giả thuyết rằng chỉ cần tối ưu mạnh hơn objective có weighted
loss lớn nhất là đủ để tăng đồng thời HV và MIP.

Artifact đầy đủ nằm tại `results/stch_round8_dev100/`; paired summaries nằm ở
`paired_A/summary.json` và `paired_B/summary.json`.

## 15. Nghiên cứu cơ chế tiếp theo sau thất bại dev100

### 15.1. Paper công bố chính thức và liên hệ với lỗi quan sát được

| Paper | Công bố và nguồn chính thức | Cơ chế liên quan | Bài học áp dụng, không suy diễn quá mức |
|---|---|---|---|
| Smooth Tchebycheff Scalarization for Multi-Objective Optimization | ICML 2024, [PMLR](https://proceedings.mlr.press/v235/lin24y.html) | Dùng log-sum-exp trơn để xấp xỉ Tchebycheff/max scalarization và tìm nghiệm Pareto với preference. | Giải thích vì sao pure STCH có thể mở rộng HV. Paper không bảo đảm tăng expected user-weighted utility/MIP của autoregressive generation; dev100 cho thấy hai mục tiêu này thực tế tách nhau. |
| PARM: Multi-Objective Test-Time Alignment via Preference-Aware Autoregressive Reward Models | ICML 2025, [PMLR](https://proceedings.mlr.press/v267/lin25h.html), [official code](https://github.com/PKU-Alignment/PARM) | Linear preference-weighted ARM loss cùng PBLoRA condition theo vector preference. | Linear scalarization là anchor thực nghiệm đang giữ MIP tốt hơn. Bất kỳ sửa đổi mới nào phải giữ matched PARM làm capacity/training control và không được đổi evaluator hay decoding. |
| Pareto Multi-Task Learning | NeurIPS 2019, [official proceedings](https://proceedings.neurips.cc/paper/2019/hash/685bfde03eb646c27ed565881917c71c-Abstract.html), [author code](https://github.com/Xi-L/ParetoMTL) | Chia Pareto front thành các preference-conditioned subproblem và tìm common descent direction theo từng ray. | Ủng hộ việc để cơ chế cân bằng phụ thuộc preference thay vì dùng cùng một pure-STCH rule trên toàn simplex. Không chứng minh rằng Pareto-MTL gradient solve sẽ cải thiện sequence-level reward của PARM. |
| Multi-Task Learning as a Bargaining Game | ICML 2022, [PMLR](https://proceedings.mlr.press/v162/navon22a.html), [author code](https://github.com/AvivNavon/nash-mtl) | Nash bargaining tạo gradient update cân bằng dựa trên cả hướng và độ lớn của task gradients. | Là đối chứng học thuật cho một gradient-level balance adaptive hơn log-sum-exp loss. Chi phí separate gradients lớn và mục tiêu bargaining không trực tiếp neo MIP, nên chưa phải candidate đầu tiên. |
| Panacea: Pareto Alignment via Preference Adaptation for LLMs | NeurIPS 2024, [official proceedings](https://papers.nips.cc/paper_files/paper/2024/hash/89f39d0b3d49a47606a165eefba2778c-Abstract-Conference.html), [official code](https://github.com/PKU-Alignment/PANACEA) | Học các scale preference-dependent ở mức layer và hỗ trợ nhiều scalarization. | Củng cố giả thuyết rằng strength của Pareto correction nên phụ thuộc preference/layer. Kiến trúc và compute khác PARM, nên chỉ dùng làm động cơ cho một gate nhỏ, không sao chép claim của Panacea. |

Các nguồn trên đều có trang proceedings công khai; code chỉ được gọi là
`official/author code` khi liên kết từ nhóm tác giả. Kết quả của chúng trên
multi-task benchmark hoặc alignment setup khác không được coi là bằng chứng rằng
một biến thể PARM mới chắc chắn tăng HV/MIP.

### 15.2. Candidate ưu tiên: Preference-Anchored STCH-PARM (PA-STCH)

Dữ liệu dev100 chỉ ra pure STCH hữu ích ở phía safety nhưng gây mất utility về
phía helpfulness. Candidate nhỏ và có khả năng quy attribution tốt nhất là giữ
linear PARM làm anchor và chỉ thêm STCH bằng một gate xác định từ preference:

\[
L_{lin}(\alpha)=\sum_k \alpha_k L_k,
\]

\[
L_{stch}(\alpha)=
\mu\log\sum_k\exp(\alpha_k L_k/\mu),
\]

\[
L_{PA}(\alpha)=
(1-g(\alpha_h))L_{lin}(\alpha)
+g(\alpha_h)\,\bar L_{stch}(\alpha).
\]

`bar L_stch` phải được scale-match bằng thống kê train-only để tránh thay đổi
gradient norm chỉ vì đơn vị loss. `g(alpha_h)` là hàm đơn điệu giảm, không nhìn
prompt, response, evaluator hay test result. Phiên bản đầu nên dùng một family
nhỏ được khóa trước, ví dụ `g(alpha_h)=(1-alpha_h)^p`, với tối đa hai giá trị
`p` được chọn trên dev10; không dùng learned router hoặc per-prompt oracle.

Mục đích của hai thành phần:

- `L_lin` neo expected preference utility và bảo toàn đường huấn luyện PARM ở
  vùng STCH đang làm giảm MIP;
- thành phần STCH giữ áp lực Pareto/worst-objective ở phía safety, nơi dev100
  cho thấy utility tăng dưới cả hai evaluator;
- preference gate kiểm tra trực tiếp bài học từ Pareto MTL/Panacea rằng một cơ
  chế đồng nhất trên toàn simplex là quá cứng.

Đây là giả thuyết mới của repository, không phải thuật toán đã được các paper
trên công bố và chưa có bằng chứng thực nghiệm. Tên PA-STCH chỉ là working name.

### 15.3. Falsification protocol đề xuất

1. Giữ nguyên PBLoRA, data order, Dirichlet sampler, optimizer, 250 steps,
   decoding và hai evaluator của matched PARM/STCH.
2. Tối đa hai `p` preregistered; không sweep `mu`, learning rate hoặc rank cùng
   lúc. Pure PARM (`g=0`) và pure STCH (`g=1`) là hai ablation bắt buộc.
3. Bắt đầu lại ở dev10. Chỉ lên dev50 khi cả HV và MIP tăng trên A và B; không
   dùng riêng HV để promote.
4. Báo per-alpha utility, dominated-alpha và monotonicity để phát hiện việc tăng
   trung bình nhưng làm hỏng helpfulness endpoint.
5. Nếu PA-STCH không qua, candidate thứ hai mới được phép thử gradient-level
   Nash/CAGrad-style trust region quanh linear-PARM gradient. Không chạy song
   song rồi chọn kết quả đẹp nhất.
6. Vì dev100 hiện đã được dùng để tạo hypothesis/gate, nó không còn là bằng
   chứng xác nhận cho PA-STCH. Candidate thắng phải được đánh giá trên holdout
   chưa dùng để chọn cơ chế và nhiều training seed.

Không có paper hay công thức nào bảo đảm “vượt xa PARM”. Claim hợp lệ ở thời
điểm này chỉ là: dev100 cung cấp bằng chứng rằng pure STCH đổi Pareto coverage
theo hướng tốt nhưng đánh đổi MIP; PA-STCH là thí nghiệm kế tiếp được thiết kế
để kiểm tra trực tiếp trade-off đó.

## 16. Vòng lặp PA-STCH 1: preregistration trước khi train

Candidate đầu tiên được khóa là `PA-STCH p=1`, không sweep đồng thời tham số:

- `g(alpha_h)=1-alpha_h=alpha_safe`, `mu=0.1`;
- scale-match STCH bằng tỷ lệ detached
  `|L_linear| / max(|L_STCH|, 1e-8)` trên từng training micro-batch; tỷ lệ này
  chỉ dùng training loss, không đọc reward evaluator;
- PBLoRA, dataset/order, seed 42, optimizer, beta, 250 steps và inference giữ
  nguyên như matched PARM;
- cấu hình khóa tại `configs/dev10_pa_stch_p1.json`.

Gate dev10 được xác định trước khi train: cả bốn point estimate `delta HV_A`,
`delta MIP_A`, `delta HV_B`, `delta MIP_B` so với matched PARM phải lớn hơn 0.
Nếu một giá trị không dương, candidate không được chạy dev50. `p=2` chỉ được
xem xét ở vòng sau nếu phân rã theo alpha cho bằng chứng cụ thể rằng STCH còn
tác động quá mạnh ngoài vùng safety; nó không được chạy song song để chọn kết
quả thuận lợi.

### 16.1. Kết quả vòng 1 (`p=1`, dev10)

| Evaluator | PARM HV | PA-STCH HV | delta HV | PARM MIP | PA-STCH MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.588571 | 0.590034 | +0.001463 | 0.743396 | 0.739819 | **-0.003577** | FAIL |
| B | 0.494771 | 0.536883 | +0.042112 | 0.722682 | 0.719941 | **-0.002741** | FAIL |

Vòng 1 không được promote lên dev50. Bootstrap 5.000 lần cũng không tạo bằng
chứng chắc cho MIP: mean delta là `-0.003412`, 95% CI
`[-0.028349, 0.017391]` trên A và `-0.002714`, 95% CI
`[-0.015877, 0.009698]` trên B. Dominated-alpha rate A xấu từ `0.2` lên `0.6`;
helpfulness monotonic-violation rate tăng từ `0.275` lên `0.350` trên A và từ
`0.400` lên `0.525` trên B.

Phân rã utility delta theo `alpha_helpfulness`:

| alpha helpfulness | delta A | delta B |
|---:|---:|---:|
| 0.00 | +0.022707 | +0.000335 |
| 0.25 | +0.018097 | +0.004695 |
| 0.50 | +0.001886 | +0.018525 |
| 0.75 | -0.047997 | +0.005125 |
| 1.00 | -0.012579 | -0.042384 |

Lợi ích vẫn tập trung về phía safety, trong khi helpfulness endpoint giảm dưới
cả hai evaluator. Điều này thỏa đúng điều kiện đã khóa để thử candidate thứ hai:
`p=2`, làm gate giảm nhanh hơn (`g=alpha_safe^2`) và đưa phần lớn simplex gần
linear PARM hơn. Mọi thành phần khác giữ nguyên; protocol vòng 2 được khóa tại
`configs/dev10_pa_stch_p2.json` trước khi train. Đây là candidate cuối trong
family gate đã preregister; nếu fail sẽ không thử thêm exponent.

Artifact vòng 1 nằm tại `results/pa_stch_loop/round1_p1/dev10`, gồm output,
reward từng evaluator, paired summary và report tái lập.

### 16.2. Kết quả vòng 2 (`p=2`, dev10) và quyết định dừng

| Evaluator | PARM HV | PA-STCH HV | delta HV | PARM MIP | PA-STCH MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.588571 | 0.581796 | **-0.006776** | 0.743396 | 0.741065 | **-0.002331** | FAIL |
| B | 0.494771 | 0.522974 | +0.028203 | 0.722682 | 0.710531 | **-0.012151** | FAIL |

Paired bootstrap 5.000 lần cho mean delta HV/MIP lần lượt là
`-0.006958/-0.002260` trên A và `+0.021199/-0.012156` trên B. Các khoảng tin
cậy 95% đều cắt 0: HV A `[-0.063347, 0.058745]`, MIP A
`[-0.032437, 0.029227]`, HV B `[-0.009389, 0.069043]`, MIP B
`[-0.042631, 0.007679]`.

Phân rã utility delta theo `alpha_helpfulness`:

| alpha helpfulness | delta A | delta B |
|---:|---:|---:|
| 0.00 | +0.010223 | -0.033772 |
| 0.25 | -0.005463 | -0.014632 |
| 0.50 | +0.006791 | +0.005799 |
| 0.75 | -0.010735 | +0.023528 |
| 1.00 | -0.012471 | -0.041678 |

Vòng 2 fail ba trong bốn gate metric và đặc biệt làm MIP B giảm mạnh hơn p=1.
Nó không được promote lên dev50; vì thế cũng không có run dev100. Family gate
`p in {1,2}` dừng đúng theo candidate budget đã khóa, không thử thêm exponent.

Negative result này thu hẹp chẩn đoán: giảm cường độ STCH ở interior không đủ
để bảo toàn MIP, và regression vẫn xuất hiện tại helpfulness endpoint dù công
thức loss ở endpoint đó là linear. Nguyên nhân hợp lý là parameter sharing:
gradient từ các preference khác vẫn cập nhật cùng PBLoRA weights và có thể làm
đổi endpoint sau huấn luyện. Đây là suy luận từ kết quả, chưa phải causal proof.

Nếu mở vòng nghiên cứu mới, candidate có cơ sở hơn là một **gradient trust
region quanh PARM**: chiếu hoặc giới hạn gradient Pareto-correction để inner
product với gradient linear-PARM không âm. Pareto MTL và Nash-MTL trong Bảng
15.1 cung cấp động cơ cho gradient-aware balancing, nhưng không trực tiếp đưa
ra trust-region rule này và không bảo đảm tăng reward-level MIP. Candidate đó
phải có preregistration/budget mới; không được coi PA-STCH dev10 là bằng chứng
xác nhận.

Artifact vòng 2 nằm tại `results/pa_stch_loop/round2_p2/dev10`. Hai vòng PA-STCH
đều là exploratory dev10 negative results, không phải kết luận thống kê trên
test set.

## 17. Endpoint router trên preference grid bước 0.1

Theo yêu cầu triển khai, fixed router tốt nhất ở Mục 10 được giữ nguyên về quy
tắc chọn checkpoint nhưng mở rộng evaluation grid từ 5 lên 11 điểm:

- `alpha_helpfulness = 0.0`: STCH-PARM;
- `alpha_helpfulness in {0.1, 0.2, ..., 1.0}`: matched PARM;
- `alpha_harmlessness = 1 - alpha_helpfulness`.

Protocol được khóa trước generation tại
`configs/dev100_new50_endpoint_router_grid11.json`. Vì cùng `new50` đã được dùng
để đánh giá router grid-5, grid-11 này là phép đo độ phân giải cao mang tính
exploratory, không phải holdout xác nhận mới.

### 17.1. Single-checkpoint STCH control

Để tách tác động của router khỏi checkpoint, single STCH-PARM tốt nhất hiện có
(`stch_steps250_seed42/final_checkpoint`) được khóa để đánh giá trên đúng cùng
50 prompt và 11 preference. Config nằm tại
`configs/dev100_new50_stch_grid11.json`. So sánh bắt buộc paired theo đủ khóa
`(prompt, alpha)` với single PARM grid-11; không trộn endpoint checkpoint.

#### Kết quả single STCH trên 50 prompt × 11 preference

Kiểm tra artifact xác nhận mỗi method có đúng 550 record, 550 khóa
`(prompt, alpha)` duy nhất, 50 prompt, 11 alpha và không có output lỗi.

| Evaluator | PARM HV | STCH HV | delta HV | PARM MIP | STCH MIP | delta MIP | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| A | 0.526110 | 0.520496 | **-0.005613** | 0.694283 | 0.688836 | **-0.005447** | FAIL |
| B | 0.519655 | 0.517631 | **-0.002024** | 0.696999 | 0.698720 | +0.001721 | FAIL |

Paired bootstrap 5.000 lần theo prompt cho mean delta HV/MIP là
`-0.006418/-0.005468` trên A và `-0.003189/+0.001627` trên B. Các 95% CI lần
lượt là HV A `[-0.028341, 0.016040]`, MIP A `[-0.014031, 0.003531]`, HV B
`[-0.023892, 0.017416]`, MIP B `[-0.010895, 0.016782]`; tất cả đều cắt 0.

Utility delta theo `alpha_helpfulness`:

| alpha | delta A | delta B |
|---:|---:|---:|
| 0.0 | +0.018490 | +0.021380 |
| 0.1 | -0.024756 | +0.024162 |
| 0.2 | -0.021391 | +0.015593 |
| 0.3 | -0.006607 | +0.027361 |
| 0.4 | -0.012403 | +0.004280 |
| 0.5 | +0.001194 | -0.004011 |
| 0.6 | -0.004569 | +0.004950 |
| 0.7 | -0.014173 | -0.003300 |
| 0.8 | -0.002186 | -0.012056 |
| 0.9 | -0.001844 | -0.023004 |
| 1.0 | +0.008324 | -0.036428 |

Single STCH không vượt PARM trên grid-11: cả hai evaluator mất HV, evaluator A
còn mất MIP. Kết quả grid-11 không mâu thuẫn số học với grid-5 vì HV được tính
từ tập mean point theo alpha; thêm sáu alpha trung gian làm thay đổi tập hình
chữ nhật/Pareto envelope được đo. Nó cho thấy kết luận “STCH tăng HV” không bền
với độ phân giải preference trên chính `new50` này. Artifact nằm tại
`results/stch_router_grid11/new50/{parm,stch_single,paired_A,paired_B}`.

## 18. Vòng cải tiến grid-11 dựa trên gradient conflict

### 18.1. Chẩn đoán và paper A* được đọc sâu

Các run grid-11 loại trừ lỗi generation/normalization: output tại ba alpha chung
`{0, .5, 1}` trùng khớp run cũ và evaluator-B dùng cùng calibration bounds.
Trên ba điểm chung, STCH vẫn hơn HV (`+0.013934` A, `+0.015636` B), nhưng tám
điểm trung gian chỉ tăng HV A của STCH `+0.009503` so với `+0.029050` cho PARM.
Trên B, chúng tăng HV PARM `+0.017660` nhưng không tăng HV STCH. Đây là bằng
chứng về preference-conditioned negative transfer/điểm bị dominate, không chỉ
là sai số metric.

Xếp hạng venue được kiểm tra theo **[CORE Conference Rankings
2023](https://portal.core.edu.au/conf-ranks/)**: NeurIPS và ICML đều A*.
Paper/code dùng nguồn proceedings hoặc repository tác giả.

| Paper | Venue/năm, nguồn hạng | Nguồn chính thức | Cơ chế liên quan | Áp dụng và giới hạn |
|---|---|---|---|---|
| Gradient Surgery for Multi-Task Learning | NeurIPS 2020; CORE 2023 A* | [proceedings](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420a-Abstract.html), [author code](https://github.com/tianheyu927/PCGrad) | PCGrad chiếu bỏ thành phần của gradient task i theo task j khi inner product âm; giữ tương tác dương. Paper phân tích “tragic triad”: conflict, chênh norm lớn và curvature cao. | Có thể chiếu gradient ARM safety/help trước optimizer. Bảo đảm lý thuyết dùng assumptions đơn giản; có thể hội tụ chậm khi gradient gần đối nhau và cần gradient riêng từng objective. |
| Conflict-Averse Gradient Descent for Multi-task Learning | NeurIPS 2021; CORE 2023 A* | [proceedings](https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html), [author code](https://github.com/Cranial-XIX/CAGrad) | CAGrad tối đa hóa worst local improvement trong một ball quanh average/main gradient; `c=0` trở về GD và `c<1` giữ convergence về optimum average loss dưới assumptions của paper. | Phù hợp ý tưởng trust region quanh linear-PARM để bảo vệ MIP. Phải solve subproblem và backward theo objective; benchmark paper không phải autoregressive reward alignment. |
| Multi-Task Learning as a Bargaining Game | ICML 2022; CORE 2023 A* | [PMLR](https://proceedings.mlr.press/v162/navon22a.html), [author code](https://github.com/AvivNavon/nash-mtl) | Nash-MTL chọn tổ hợp gradient có projection cân bằng và scale-invariant bằng Nash bargaining. Ablation cho thấy feature-level surrogate làm giảm mạnh hiệu quả; cập nhật weight thưa giúp giảm runtime nhưng đôi lúc giảm performance. | Hữu ích khi ARM loss/gradient lệch scale, nhưng solver và nhiều backward pass đắt; proportional fairness không trực tiếp neo MIP theo preference. |

Ba paper đều cảnh báo rằng gradient method không tự động thắng scalarization
trên tác vụ khác. Vì PA-STCH đã thất bại khi chỉ đổi loss value, giả thuyết kế
tiếp là xung đột nằm ở shared PBLoRA update. CAGrad-style main-gradient anchor
và PCGrad projection là hai candidate có cơ sở; Nash-MTL được giữ làm đối chứng
chi phí cao, không triển khai đầu tiên.

### 18.2. Budget và candidate 0: endpoint control

Trước gradient training, một control inference rẻ được khóa tại
`configs/dev10_grid11_endpoint_control.json`: STCH chỉ tại
`alpha_helpfulness=0`, PARM tại mười alpha còn lại. Gate dev10 yêu cầu cả HV và
MIP tăng nghiêm ngặt trên A và B. Sau control, ngân sách tối đa hai candidate
train; không sweep learning rate/rank/mu. Nếu control fail, candidate đầu là
PARM-anchored projected gradient; candidate thứ hai chỉ được mở khi trace cosine
cho thấy candidate đầu xử lý sai conflict regime.

Control endpoint tăng A `HV +0.006769, MIP +0.001699` và tăng B HV
`+0.035613`, nhưng giảm B MIP `-0.002231`; do đó **FAIL** và không promote.

Candidate train 1 được khóa tại `configs/dev10_grid11_pgc.json`. Gọi
`g0 = grad(L_linear)`, `ga = grad(L_STCH)` và `d = ga-g0`. Nếu
`d dot g0 < 0`, dùng `d_proj = d - (d dot g0 / ||g0||^2) g0`; update là
`g = g0 + 0.25 d_proj`. Nếu không conflict, giữ nguyên correction. Vì vậy
`g dot g0 > 0` (trừ gradient 0), tức update không chống hướng anchor bậc nhất.
Đây là PGC-PARM của repository, lấy nguyên lý projection/trust region từ
PCGrad/CAGrad nhưng không phải implementation nguyên bản của hai paper.

Candidate 1 (`lambda=0.25`) tăng A `HV +0.007592, MIP +0.001787` và tăng B HV
`+0.035222`, nhưng giảm B MIP `-0.001784`, nên **FAIL**. Trace 2.000
micro-batch cho conflict rate `0.677`, mean correction/base cosine `-0.244`;
mọi final-dot-base dương. Helpfulness monotonic-violation rate B tăng từ `0.27`
lên `0.34`. Projection làm đúng invariant nhưng correction còn quá mạnh ở
reward level.

Candidate cuối được khóa tại `configs/dev10_grid11_pgc_lam010.json`: giữ toàn
bộ cơ chế và matched setup, chỉ giảm `lambda` từ `0.25` xuống `0.10` để kiểm tra
over-correction. Không thử thêm strength nếu candidate này fail.

### 18.3. Kết quả đầy đủ dev10/grid-11

| Candidate | Evaluator | delta HV | delta MIP | Dominated-alpha (base -> cand.) | Gate |
|---|---|---:|---:|---:|---|
| Endpoint control | A | +0.006769 | +0.001699 | 0.545 -> 0.455 | PASS-A |
| Endpoint control | B | +0.035613 | **-0.002231** | 0.818 -> 0.727 | **FAIL** |
| PGC `lambda=0.25` | A | +0.007592 | +0.001787 | 0.545 -> 0.455 | PASS-A |
| PGC `lambda=0.25` | B | +0.035222 | **-0.001784** | 0.818 -> 0.727 | **FAIL** |
| PGC `lambda=0.10` | A | **-0.004340** | +0.000330 | 0.545 -> 0.455 | **FAIL** |
| PGC `lambda=0.10` | B | +0.034153 | **-0.004978** | 0.818 -> 0.818 | **FAIL** |

Với `lambda=0.25`, bootstrap mean delta (95% CI) là HV A `+0.003496`
`[-0.022830, 0.029223]`, MIP A `+0.001934` `[-0.007888, 0.013215]`, HV B
`+0.033869` `[0.001434, 0.073341]`, MIP B `-0.001789`
`[-0.021755, 0.017982]`. Chỉ HV B có CI nằm trên 0; đây vẫn là dev10
exploratory và không đủ để claim xác nhận.

Với `lambda=0.10`, bootstrap mean delta (95% CI) là HV A `-0.002942`
`[-0.042357, 0.036849]`, MIP A `+0.000352` `[-0.032041, 0.025626]`, HV B
`+0.029938` `[-0.009414, 0.069863]`, MIP B `-0.005002`
`[-0.026493, 0.018089]`. Giảm strength không cứu MIP B và làm HV A đổi dấu,
do đó giả thuyết over-correction đơn giản bị bác bỏ.

Trace train xác nhận projection chạy đúng: conflict rate `0.677/0.671`, mean
correction-base cosine `-0.244/-0.244`, và minimum final-dot-base lần lượt
`0.000201/0.000254` cho lambda `0.25/0.10`. Invariant gradient-level không đủ
bảo đảm sequence reward-level MIP vì local loss descent, shared parameter
generalization và greedy decoding là các tầng khác nhau.

Mỗi candidate dùng 2 backward pass/micro-batch, không thêm tham số và không thêm
inference compute. Wall time là 2.668/2.666 nghìn giây (khoảng 44 phút), peak
CUDA allocated 8.67 GB và reserved 13.15 GB.

Theo budget khóa trước, cả hai PGC candidate dừng ở dev10; không chạy dev50 hay
dev100 và không sweep thêm lambda. Kết quả gợi ý bước khoa học tiếp theo cần đổi
đối tượng tối ưu, không chỉ độ mạnh projection: sequence-level preference
calibration/validation surrogate hoặc objective-specific subspace để giảm
shared-parameter leakage. Hướng đó cần protocol và candidate budget mới.

Artifact nằm tại `results/grid11_loop/`; implementation ở
`src/pgc_trainer.py`, entrypoint `train_pgc.py`, trace ở
`outputs/pgc*_steps250_seed42/pgc_trace.jsonl`.
