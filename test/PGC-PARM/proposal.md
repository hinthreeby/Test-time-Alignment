# Research proposal: Anchor-Preserving Pareto Correction cho Preference-Conditioned ARM

> Trạng thái: đề xuất nghiên cứu, cập nhật ngày 2026-10-16. Các kết quả hiện có là bằng chứng thăm dò của PGC-PARM v1, chưa phải kết luận xác nhận hay bằng chứng rằng phương pháp đã đạt chuẩn A*.

## Tóm tắt đề xuất

PARM giải quyết tốt **bài toán biểu diễn**: PBLoRA cho phép một autoregressive reward model (ARM) thay đổi theo vector preference và xấp xỉ nhiều nghiệm Pareto chỉ bằng một mô hình. Tuy nhiên, PARM vẫn giải **bài toán tối ưu** bằng linear scalarization

$$
L_{\mathrm{PARM}}(\theta;\alpha)=\sum_{i=1}^{m}\alpha_iL_i(\theta;\alpha).
$$

Weighted sum có thể tìm các nghiệm Pareto được hỗ trợ bởi bao lồi, nhưng không bảo đảm bao phủ các phần không lồi của Pareto front. Trong mô hình dùng chung tham số cho nhiều preference, nó còn tạo ra interference giữa các vùng $\alpha$. Vì vậy, giả thuyết trung tâm của proposal là:

> **PARM có expressive preference-conditioned architecture nhưng tín hiệu tối ưu hóa chưa đủ để học trọn Pareto set. Đây là architecture–objective mismatch.**

PGC-PARM v1 cho thấy một cách sửa khả thi: dùng Smooth Tchebycheff (STCH) để tạo tín hiệu “Pareto-completing”, nhưng chỉ thêm phần gradient không chống lại mục tiêu PARM gốc. Hướng paper đề xuất được đặt tên tạm thời là **Anchor-Preserving Pareto Correction (APPC)**. Đóng góp cần hướng tới không phải “ghép PARM + STCH”, mà là: (1) chẩn đoán scalarization gap trong preference-conditioned ARM; (2) một nguyên lý gradient correction bất đối xứng có bảo đảm; (3) bản adaptive, ít hyperparameter hơn; và (4) bằng chứng cơ chế, khả năng chuyển giao qua nhiều kiến trúc và evaluator.

## 1. Gap thực sự của PARM

### 1.1 Điểm mạnh cần giữ nguyên

PARM/PBLoRA có ba ưu điểm quan trọng:

- học ánh xạ liên tục từ preference $\alpha$ sang reward model tương ứng;
- chia sẻ tham số giữa các mục tiêu nhưng vẫn có nhánh phụ thuộc preference;
- không cần train lại reward model khi đổi preference ở test time.

Do đó, vấn đề chính không phải PBLoRA “không đủ mạnh”. Vấn đề đáng nghiên cứu là liệu objective hiện tại có cung cấp đúng tín hiệu để khai thác hết khả năng biểu diễn đó hay không.

### 1.2 Linear scalarization bảo đảm tính Pareto, nhưng không bảo đảm độ phủ Pareto

PARM Eq. (10) lấy kỳ vọng theo $\alpha$ của tổng loss có trọng số. Với từng $\alpha$, nghiệm tối ưu của weighted sum có thể là Pareto-optimal dưới các điều kiện quen thuộc. Tuy nhiên, điều này **không đồng nghĩa** mọi điểm Pareto đều có thể được tìm thấy. Linear scalarization nói chung bỏ sót các nghiệm “unsupported” trên phần không lồi của Pareto front. STCH chỉ ra trực tiếp hạn chế này và chứng minh Tchebycheff làm tốt hơn về khả năng tìm toàn bộ Pareto solutions dưới các giả thiết thích hợp.

Với PARM, tình hình còn khó hơn bài toán scalarization độc lập: các nghiệm cho mọi $\alpha$ dùng chung tham số PBLoRA và được tối ưu bằng minibatch ngẫu nhiên. Do đó, gradient của một vùng preference có thể làm xấu vùng preference khác. Đây là suy luận từ objective và kiến trúc, chưa phải kết luận nhân quả; proposal phải kiểm tra nó bằng trace và ablation.

### 1.3 Weighted sum không phản ứng đủ mạnh với mục tiêu đang bị bỏ lại

Gradient PARM là

$$
g_0=\nabla_\theta L_{\mathrm{PARM}}=\sum_i\alpha_i\nabla_\theta L_i.
$$

Nếu một loss có quy mô nhỏ hoặc gradient bị triệt tiêu bởi objective còn lại, weighted sum không có cơ chế riêng để ưu tiên objective đang tệ nhất sau khi đã xét preference. Ngược lại, STCH

$$
L_{\mathrm{STCH}}=\mu\log\sum_i
\exp\left(\frac{\alpha_i(L_i-z_i^*)}{\mu}\right)
$$

có gradient tương đương một weighted sum động với trọng số softmax, nên tăng trọng số cho objective có weighted regret lớn. Đây là lý do cơ chế hợp lý để STCH cải thiện độ cong và độ phủ của Pareto front, thay vì chỉ là thêm một loss ngẫu nhiên.

### 1.4 Ba nguồn lỗi phải được tách riêng

Một story đáng tin không nên quy mọi lỗi cho linear scalarization. Có ít nhất ba cơ chế cạnh tranh:

1. **Scalarization gap:** weighted sum bỏ sót unsupported Pareto solutions.
2. **Parameter-sharing interference:** nhiều preference dùng chung PBLoRA nên update ở vùng $\alpha$ này ảnh hưởng vùng khác.
3. **Data conflict:** cùng cặp response có thể được các objective xếp hạng trái nhau. Reward Consistency Sampling (ACL Findings 2026) chỉ ra đây là một nguồn conflict riêng và đề xuất sửa từ dữ liệu.

PGC/APPC chủ yếu nhắm vào (1) và (2), không tự sửa nhãn preference mâu thuẫn trong (3). Thí nghiệm paper nên dùng thiết kế nhân tố `optimizer × data consistency` để đo hai hướng bổ sung hay thay thế nhau. Nếu lọc data conflict làm lợi ích APPC biến mất, story phải chuyển từ “scalarization gap” sang “optimizer đang bù cho dữ liệu nhiễu”.

### 1.5 Khoảng trống thực nghiệm của PARM

HV và MIP tóm tắt chất lượng toàn front nhưng không cho biết:

- vùng preference nào bị yếu;
- điểm nào được cải thiện do convergence, diversity hay chỉ do evaluator;
- gradient conflict xuất hiện ở đâu trên simplex;
- kết quả có bền qua training seed, prompt seed, architecture và evaluator hay không.

Đây là khoảng trống có thể biến thành đóng góp: **đo và giải thích trường gradient trên preference simplex**, sau đó thiết kế optimizer trực tiếp từ chẩn đoán đó.

## 2. Các method khác bổ sung điều gì cho PARM?

| Thành phần | Giải quyết vấn đề gì? | Vai trò trong story | Không nên tuyên bố quá mức |
|---|---|---|---|
| PBLoRA/PARM | Biểu diễn một họ ARM phụ thuộc $\alpha$ | Backbone và mục tiêu neo | Không tự bảo đảm full Pareto coverage |
| STCH | Thay max-Tchebycheff không trơn bằng log-sum-exp; chú ý objective có weighted regret lớn | Tín hiệu Pareto-completing | Trong deep non-convex learning chỉ kỳ vọng Pareto stationarity; nhạy với $\mu$, scale và ideal point |
| PCGrad | Loại thành phần gradient xung đột theo cặp task | Baseline gradient surgery quan trọng | Đối xứng giữa task gradients; không bảo toàn riêng semantics của PARM scalarization |
| CAGrad | Cân bằng average descent và worst local improvement | Baseline conflict-aware mạnh | Cần giải subproblem; không được thiết kế riêng cho một continuum preference-conditioned model |
| GEM | Chiếu update vào half-space để không làm tăng loss đã bảo vệ | Tiền lệ hình học gần nhất cho ràng buộc “không chống anchor” | Bài toán gốc là continual learning, không phải Pareto-set learning |
| P-GAPO | Dùng multiple-gradient descent và preference để điều chỉnh policy update | Đối thủ khái niệm trực tiếp cho adaptive preference-aware gradient | Tối ưu policy/RLHF, không phải huấn luyện conditional ARM cho test-time guidance |
| Reward Consistency Sampling | Giảm conflict từ khâu tạo dữ liệu | Phép kiểm tra xem lỗi đến từ data hay optimizer | Bổ sung cho APPC, không thay thế bài toán Pareto scalarization |
| PGC/APPC | Dùng PARM làm anchor, STCH làm auxiliary; chỉ nhận correction không đối nghịch anchor | Cầu nối giữa giữ preference semantics và mở rộng Pareto coverage | Bản v1 fixed-$\lambda$ vẫn là prototype, chưa đủ novelty nếu đứng một mình |

Điểm phân biệt cần nhấn mạnh:

- PCGrad chiếu các task gradient xung đột với nhau; APPC chiếu **hiệu giữa auxiliary gradient và anchor gradient**.
- CAGrad bảo vệ average loss trong một local neighborhood; APPC bảo vệ đúng scalarized PARM objective của preference đang được sample.
- GEM có hình học half-space tương tự, nhưng APPC áp dụng nó để kết hợp hai scalarizer trong conditional Pareto-set learning.
- STCH thuần có thể đổi semantics của preference hoặc hy sinh convergence đã học tốt bởi PARM; APPC giữ PARM làm mốc thay vì thay objective hoàn toàn.

## 3. PGC-PARM v1 đang làm gì?

Đặt

$$
g_0=\nabla L_{\mathrm{PARM}},\qquad
g_a=\nabla L_{\mathrm{STCH}},\qquad
d=g_a-g_0.
$$

Correction được chiếu như sau:

$$
\tilde d=
\begin{cases}
d-\dfrac{g_0^\top d}{\lVert g_0\rVert^2}g_0,
& g_0^\top d<0,\\
d,&g_0^\top d\ge 0,
\end{cases}
$$

và gradient cuối cùng là

$$
g=g_0+\lambda\tilde d,\qquad \lambda\ge0.
$$

Đây là implementation hiện tại trong [`src/pgc_trainer.py`](src/pgc_trainer.py). Nó dùng cùng một forward pass, tính hai gradient và không làm tăng chi phí inference.

### Bảo đảm cốt lõi

Theo định nghĩa phép chiếu, $g_0^\top\tilde d\ge0$. Vì vậy

$$
g_0^\top g=\lVert g_0\rVert^2+lambda g_0^\top\tilde d
\ge\lVert g_0\rVert^2.
$$

Khi $g_0\ne0$, $-g$ là một descent direction bậc nhất của objective PARM tại điểm hiện tại. Nói cách khác, auxiliary signal chỉ được thêm nếu nó không chống lại anchor theo xấp xỉ bậc nhất.

Nếu $L_{\mathrm{PARM}}$ có gradient $\beta$-Lipschitz, descent lemma còn cho

$$
L_{\mathrm{PARM}}(\theta-\eta g)
\le L_{\mathrm{PARM}}(\theta)
-\eta g_0^\top g+\frac{\beta\eta^2}{2}\lVert g\rVert^2.
$$

Vì vậy update giảm anchor loss khi
$0<\eta<2g_0^\top g/(\beta\lVert g\rVert^2)$. Đây là hướng để nâng bảo đảm từ “góc gradient” thành một finite-step bound; vẫn cần phát biểu cẩn thận khi dùng stochastic gradients và Adam.

Giới hạn của bảo đảm này:

- nó là local/first-order, không bảo đảm loss sau một optimizer step hữu hạn sẽ giảm;
- momentum, Adam, gradient accumulation và curvature có thể làm lệch update thực;
- $\lambda>1$ có thể tạo correction lớn dù góc với anchor vẫn hợp lệ;
- nó không tự chứng minh Pareto coverage tốt hơn trong neural network không lồi.

## 4. Bằng chứng hiện có ủng hộ hypothesis đến đâu?

### 4.1 Trace cho thấy xung đột tập trung ở vùng trade-off

Trên các run seed 42, mỗi checkpoint có 2.000 microbatches. Tùy $\lambda$, correction thô xung đột với gradient PARM ở khoảng **67.0–70.4%** microbatches. Đáng chú ý hơn:

- ở hai biên preference ($\alpha_{safe}<0.2$ hoặc $>0.8$), conflict khoảng **57.5–62.6%**, cosine trung bình khoảng **−0.077 đến −0.115**;
- ở vùng giữa, conflict khoảng **80.9–83.4%**, cosine trung bình khoảng **−0.493 đến −0.530**.

Mẫu này phù hợp với giả thuyết rằng scalarizer bất đồng mạnh nhất tại vùng cần trade-off thực sự. Tuy nhiên, đây là thống kê của $d=g_a-g_0$ so với $g_0$, không phải bằng chứng trực tiếp rằng task gradients gây ra mọi lỗi của front.

### 4.2 Lambda sweep trên Full200 — Evaluator A

Đã train 11 mức $\lambda\in\{0.05,0.10,0.25,0.375,0.50,1.00,2.00,2.25,2.50,2.75,3.00\}$. Tám mức đến $2.25$ đã có paired evaluation đầy đủ trên 200 prompts, grid 11. Ba mức $2.50,2.75,3.00$ đã có checkpoint và generate đủ `200 × 11` outputs, nhưng scoring/paired evaluation chưa hoàn tất nên chưa có số HV/MIP hợp lệ.

Evaluator A có PARM baseline HV `0.512701`, MIP `0.685747`. Phần trăm thay đổi được tính trực tiếp từ aggregate score: $(\mathrm{PGC}/\mathrm{PARM}-1)\times100\%$.

| $\lambda$ | HV-A | Thay đổi HV | MIP-A | Thay đổi MIP | Gate A |
|---:|---:|---:|---:|---:|:---:|
| 0.05 | 0.510293 | −0.47% | 0.685270 | −0.07% | FAIL |
| 0.10 | 0.531152 | +3.60% | 0.693225 | +1.09% | PASS |
| 0.25 | 0.530048 | +3.38% | 0.693100 | +1.07% | PASS |
| 0.375 | 0.534066 | +4.17% | 0.694752 | +1.31% | PASS |
| 0.50 | 0.522013 | +1.82% | 0.689608 | +0.56% | FAIL |
| 1.00 | 0.531274 | +3.62% | 0.690257 | +0.66% | FAIL |
| **2.00** | **0.540961** | **+5.51%** | 0.694260 | +1.24% | **PASS** |
| **2.25** | 0.536516 | +4.65% | **0.696031** | **+1.50%** | **PASS** |

Các gate dùng paired CI 95%, không chỉ phần trăm của point estimate; CI đầy đủ nằm trong [`report.md`](report.md). Evaluator A pass ở $\lambda\in\{0.10,0.25,0.375,2.00,2.25\}$. $\lambda=2.00$ tăng HV nhiều nhất, còn $\lambda=2.25$ tăng MIP nhiều nhất trong tám mức đã eval.

Vì nhiều $\lambda$ được thử trên cùng tập 200 prompts, đây là model selection trên development set và có multiple-comparison bias. Kết quả này chưa đủ để khẳng định một $\lambda$ đã chọn sẽ tổng quát sang dữ liệu mới.

### 4.3 Full500 và 300 prompts mới — Evaluator A

Với PGC-PARM v1 $\lambda=0.25$, checkpoint seed 42 được mở rộng từ 200 lên 500 prompts trên cùng grid 11. `new300` là đúng 300 prompts được nối thêm; đây là prompt generalization trên cùng checkpoint, không phải một training seed mới.

| Tập | PARM HV | PGC HV | Tăng HV | PARM MIP | PGC MIP | Tăng MIP | Gate A |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Full500 | 0.507960 | 0.528691 | +4.08% | 0.681440 | 0.689284 | +1.15% | PASS |
| new300 | 0.504671 | 0.528246 | +4.67% | 0.678569 | 0.686740 | +1.20% | PASS |

Theo Evaluator A, cải thiện tái hiện trên 300 prompts mới chứ không chỉ ở 200 prompts ban đầu. Full500 và new300 đều có paired CI 95% dương cho cả HV và MIP.

### 4.4 Pilot20 theo từng training seed — Evaluator A

Seed 42 là pilot mới riêng; năm seed confirmatory là 43–47. Mỗi seed chỉ dùng 20 prompts, vì vậy bảng dưới đây chỉ là point estimate:

| Seed | Thay đổi HV-A | Thay đổi MIP-A | Hướng chung |
|---:|---:|---:|---|
| 42 | +1.83% | −0.35% | Mixed |
| 43 | +1.39% | +0.56% | Tăng cả hai |
| 44 | +5.03% | +2.05% | Tăng cả hai |
| 45 | −4.27% | −1.51% | Giảm cả hai |
| 46 | −2.69% | −0.51% | Giảm cả hai |
| 47 | −1.69% | −1.50% | Giảm cả hai |

Ngoại trừ seed 42, dấu của HV và MIP nhất quán trong từng seed. Tuy nhiên, các endpoint Evaluator A riêng lẻ đều chưa vượt statistical gate; không nên đếm dấu dương như bằng chứng xác nhận.

Phân tích phân cấp trên đúng năm seed 43–47:

| Metric | Mean delta | Mean relative change | Simultaneous CI | Seed có delta dương |
|---|---:|---:|---:|---:|
| HV-A | −0.002696 | −0.45% | [−0.029852, +0.027340] | 2/5 |
| MIP-A | −0.001342 | −0.18% | [−0.016671, +0.016502] | 2/5 |

Tất cả simultaneous CI đều chứa 0 và overall decision là `FAIL`. Pilot20 không chứng minh method kém vì độ bất định rất cao, nhưng cũng chưa hỗ trợ claim rằng improvement ổn định qua training randomness.

### 4.5 Tổng hợp trạng thái bằng chứng

- **Đã được hỗ trợ trên Evaluator A:** improvement tái hiện từ old200 sang new300 trên checkpoint seed 42; Full500 tăng HV `4.08%` và MIP `1.15%`, còn new300 tăng HV `4.67%` và MIP `1.20%`.
- **Chưa xác định:** độ bền qua training seed; Pilot20 chỉ có 20 prompts và chỉ 2/5 seed 43–47 tăng HV/MIP theo Evaluator A.
- **Chưa chứng minh:** PGC sửa đúng scalarization gap; vẫn thiếu STCH-only, unprojected và random-correction controls.
- **Đang chờ:** scoring và paired evaluation của $\lambda\in\{2.50,2.75,3.00\}$.

Proposal chọn Evaluator A làm primary evaluator vì đây là đúng cặp Beaver reward/cost oracle dùng trong thiết lập PARM. Kết quả Evaluator B vẫn được lưu trong [`report.md`](report.md) và phải được công khai như robustness limitation nếu viết paper; nó không được dùng cho claim chính ở đây.

Nguồn máy đọc được: [`Full500/A`](results/grid11_full500/paired_A/report.md), [`new300/A`](results/grid11_full500/new300_paired_A/report.md) và [`Pilot20 aggregate`](confirmation/results_pilot20/aggregate/report.md).

## 5. Method paper-grade đề xuất: Adaptive APPC

Bản paper nên thay fixed-$\lambda$ PGC bằng một phương pháp có nguyên lý rõ và ít tuning hơn.

### 5.1 Chuẩn hóa objective và ideal point có hiệu chỉnh

Dùng

$$
\bar L_i=\frac{L_i-z_i^*}{s_i+\epsilon},
$$

trong đó $z_i^*$ là ideal loss ước lượng từ validation hoặc exponential moving minimum, còn $s_i$ là running scale/dispersion. Điều này ngăn một objective thống trị STCH chỉ vì đơn vị hoặc độ lớn loss.

### 5.2 Anchor-preserving correction

Giữ phép chiếu half-space của v1 vì nó tạo ra invariant dễ giải thích:

$$
g_0^\top\tilde d\ge0.
$$

Đây nên là đóng góp thuật toán cốt lõi, kèm định lý descent direction và phân tích trường hợp optimizer step hữu hạn dưới giả thiết smoothness.

### 5.3 Trust budget thích ứng thay cho quét $\lambda$

Đề xuất hệ số theo tỷ lệ norm:

$$
\lambda_t=
\min\left(\lambda_{max},
\frac{\tau\lVert g_0\rVert}
{\lVert\tilde d\rVert+\epsilon}\right).
$$

Khi đó $\lVert\lambda_t\tilde d\rVert\le\tau\lVert g_0\rVert$, nghĩa là auxiliary correction có một trust budget tương đối so với anchor. Có thể đặt $\tau$ theo góc update tối đa hoặc điều chỉnh bằng validation; đây là một hyperparameter có semantics ổn định hơn $\lambda$ tuyệt đối.

Một bản mạnh hơn dùng backtracking trên minibatch để chỉ nhận correction nếu loss PARM thực tế không tăng quá tolerance. Bản này tốn compute hơn nhưng biến bảo đảm first-order thành kiểm tra finite-step thực dụng.

### 5.4 Vì sao đây có thể tổng quát hơn PARM?

UniARM (preprint 2026) thay PBLoRA bằng MoSLoRA và thêm global preference loss, nhưng local loss vẫn là $\sum_i\alpha_iL_i$. Vì APPC sửa optimizer thay vì module LoRA, có thể kiểm tra nó trên cả PBLoRA và MoSLoRA. Nếu cùng một optimizer cải thiện độ phủ trên hai kiến trúc, đóng góp sẽ mạnh hơn đáng kể so với một patch riêng cho PARM.

## 6. Research questions và giả thuyết có thể bác bỏ

**RQ1 — Scalarization gap có thật không?** Ở cùng kiến trúc và budget, linear scalarization có tạo vùng Pareto kém hơn STCH tại các preference có conflict cao không?

- H1: conflict và regret tập trung ở vùng preference trung tâm, và tương quan với dominance gap/HV contribution thấp.
- Bác bỏ H1 nếu conflict không liên hệ với lỗi front hoặc random correction cho kết quả tương đương.

**RQ2 — Anchor-preserving correction có cần thiết không?**

- H2: APPC tốt hơn cả PARM, STCH-only và unprojected blend trên convergence–coverage trade-off.
- Bác bỏ H2 nếu pure STCH đạt kết quả bằng hoặc tốt hơn với cùng compute, hoặc projection không tạo khác biệt.

**RQ3 — Lợi ích có độc lập kiến trúc không?**

- H3: adaptive APPC cải thiện cả PBLoRA và MoSLoRA/UniARM.
- Bác bỏ H3 nếu lợi ích chỉ xuất hiện ở một checkpoint/architecture.

**RQ4 — Lợi ích có độc lập evaluator không?**

- H4: hướng cải thiện nhất quán trên oracle gốc, evaluator độc lập và một tập human preference nhỏ.
- Bác bỏ H4 nếu chỉ Evaluator A tăng còn evaluator độc lập/human không tăng.

## 7. Thiết kế thực nghiệm cần thiết cho một paper mạnh

### 7.1 Ablation tối thiểu

Giữ nguyên data, architecture, train steps và decoding; chỉ đổi optimizer/objective:

1. PARM linear scalarization;
2. STCH-only;
3. unprojected interpolation $g_0+\lambda(g_a-g_0)$;
4. PCGrad trên objective gradients;
5. CAGrad;
6. fixed-$\lambda$ PGC v1;
7. normalized + adaptive APPC;
8. norm-matched random orthogonal correction.

Baseline 8 rất quan trọng: nó kiểm tra improvement có đến từ đúng Pareto signal hay chỉ từ việc thêm nhiễu/regularization vào gradient.

Ngoài ra cần một thiết kế nhân tố nhỏ gồm `raw data / reward-consistent subset` × `PARM / APPC`. Nó phân biệt data conflict với optimization conflict và kiểm tra APPC có bổ sung cho phương pháp data-centric hay không.

### 7.2 Thí nghiệm cơ chế

- Heatmap theo $\alpha$: conflict rate, cosine, norm ratio, per-objective regret và HV contribution.
- Tách edge/interior, easy/hard prompts và safety categories.
- Đo correlation giữa conflict lúc train và lỗi preference-control lúc test.
- Visualize front ở toy problem không lồi, nơi weighted sum chắc chắn bỏ sót unsupported points.
- So sánh zero ideal point với calibrated $z^*$ và có/không loss normalization.
- Báo FLOPs/thời gian train, bộ nhớ và xác nhận inference cost không đổi.

### 7.3 Generalization

- Ít nhất hai architecture: PBLoRA/PARM và MoSLoRA/UniARM hoặc một conditional ARM khác.
- Ít nhất hai model scale nếu tài nguyên cho phép.
- Hai mục tiêu safety–helpfulness và một setting khác như helpfulness–humor; thêm setting 3 mục tiêu để chứng minh phương pháp không chỉ hoạt động trên một đoạn thẳng 2D.
- Tối thiểu 5 training seeds cho cấu hình đã khóa; không dùng grid $\lambda$ trên test xác nhận.

### 7.4 Protocol thống kê

- Chia development và confirmation trước khi chọn method/hyperparameter.
- Dùng cùng prompt IDs và decoding seeds giữa methods để paired comparison.
- Primary endpoints: $\Delta$HV và $\Delta$MIP; báo effect size và paired 95% CI, không chỉ p-value.
- Bootstrap phân cấp qua training seed và prompt; nếu chỉ bootstrap prompt thì không được kết luận độ bền qua training randomness.
- Hiệu chỉnh multiple comparisons, ví dụ Holm, hoặc preregister một cấu hình và một joint gate.
- Báo cả mean, median, worst seed, tỷ lệ seed thắng và front plots; không chỉ trung bình.
- Dùng evaluator ensemble và human validation trên subset mù tên method.

### 7.5 Tiêu chí quyết định trước

Tiếp tục claim chính chỉ khi adaptive APPC:

- tăng cả HV và MIP với CI 95% không chứa 0 trên confirmation set đã khóa;
- hướng cải thiện nhất quán trên ít nhất hai evaluator, không chỉ oracle cùng họ với training/evaluation gốc;
- thắng ablation STCH-only và unprojected blend;
- tái hiện trên ít nhất hai architecture hoặc hai task settings;
- không dựa vào một seed ngoại lệ.

Nếu chỉ HV tăng nhưng MIP không tăng, paper phải đổi claim thành **coverage–convergence trade-off** thay vì “Pareto improvement toàn diện”. Nếu Evaluator B/human tiếp tục không xác nhận, cần xem đây là evaluator overfitting chứ không phải thành công của method.

## 8. Novelty và mức đủ cho A*

### Trạng thái v1 hiện tại

PGC-PARM v1 có ý tưởng hợp lý và tín hiệu thực nghiệm đáng tiếp tục, nhưng **chưa đủ mạnh nếu contribution chỉ là “PARM + STCH + projection”**:

- STCH, gradient surgery và half-space projection đều đã có tiền lệ;
- P-GAPO đã đưa preference-aware multiple-gradient descent vào policy alignment, nên novelty không thể chỉ là “gradient thích ứng cho multi-objective alignment”;
- fixed $\lambda$ cần grid search và kết quả không đơn điệu;
- evidence chủ yếu ở seed 42/development set;
- Evaluator B chưa xác nhận MIP;
- chưa có pure-STCH, PCGrad/CAGrad và random-correction controls đầy đủ.

### Package có khả năng thành contribution mạnh

1. **Diagnosis mới:** architecture–objective mismatch trong preference-conditioned ARM; biểu diễn được cả Pareto set nhưng scalarizer không bảo đảm cung cấp tín hiệu bao phủ nó.
2. **Method mới:** adaptive anchor-preserving correction, có normalization, calibrated ideal point và trust budget.
3. **Theory:** descent-direction guarantee cho anchor; finite-step bound dưới smoothness; phân tích ảnh hưởng của trust budget.
4. **Mechanistic evidence:** preference-conflict field giải thích vùng nào yếu và vì sao method sửa được.
5. **Generality:** cùng optimizer cải thiện PBLoRA và MoSLoRA, 2D và 3D objectives.
6. **Robust validation:** held-out prompts, nhiều training seeds, paired hierarchical CI, evaluator độc lập và human subset.

Story paper ngắn gọn:

> Existing preference-conditioned ARMs improve how a continuum of reward models is represented, but retain incomplete linear scalarization during training. We expose the resulting preference-dependent gradient conflict, then introduce an anchor-preserving Pareto correction that injects Pareto-completing directions without sacrificing the original scalarized objective. The method is architecture-agnostic, theoretically controlled, and empirically improves Pareto coverage across models and evaluators.

## 9. Roadmap ưu tiên

### P0 — Xác nhận diagnosis trước khi train lớn

1. Thêm per-step task-gradient cosine, không chỉ correction cosine.
2. Liên kết trace với từng vùng $\alpha$ và per-point front error.
3. Chạy toy non-convex front để kiểm tra linear/STCH/APPC đúng như theory.
4. Chạy bốn ablation rẻ: PARM, STCH-only, unprojected, projected.

### P1 — Biến prototype thành method

1. Thêm loss normalization và calibrated ideal point.
2. Thêm trust-ratio adaptive $\lambda_t$.
3. Log update angle, norm budget, anchor-loss change trước/sau step.
4. Khóa một cấu hình trên development set.

### P2 — Confirmation

1. Tạo prompts held-out mới.
2. Chạy tối thiểu 5 training seeds cho PARM và APPC.
3. Chấm bằng Evaluator A, B và human subset.
4. Bootstrap phân cấp seed × prompt và hiệu chỉnh multiplicity.

### P3 — Mở rộng contribution

1. Áp dụng optimizer lên MoSLoRA/UniARM.
2. Thêm setting 3 objectives.
3. So sánh PCGrad, CAGrad và random orthogonal correction.
4. Viết theory và reproducibility checklist song song với experiment.

## 10. Các rủi ro phải công khai

- Kết quả hiện tại có thể là selection bias do quét nhiều $\lambda$ trên cùng prompts.
- Zero ideal point trong v1 có thể sai scale và khiến STCH ưu tiên sai objective.
- First-order alignment không bảo đảm finite-step improvement với Adam.
- Improvement có thể đến từ implicit regularization, không phải Pareto completion; random control sẽ kiểm tra điều này.
- Conflict có thể bắt nguồn từ dữ liệu preference; optimizer không thể thay thế hoàn toàn data curation/Reward Consistency.
- HV phụ thuộc reference point, MIP phụ thuộc cách chuẩn hóa và cả hai phụ thuộc evaluator.
- Các định lý global của STCH không chuyển nguyên vẹn sang neural network không lồi; claim phù hợp là Pareto stationarity/empirical coverage.
- UniARM là đối thủ trực tiếp mới và hiện là preprint; paper cần so sánh hoặc chứng minh APPC bổ sung cho nó.
- Hai backward-gradient computations làm tăng training cost dù inference cost không đổi.

## 11. Tên paper gợi ý

- **Beyond Linear Scalarization: Anchor-Preserving Pareto Correction for Preference-Conditioned Reward Models**
- **Completing the Pareto Front of Preference-Aware Autoregressive Reward Models**
- **When Preference Conditioning Is Not Enough: Conflict-Aware Optimization for Multi-Objective Test-Time Alignment**

Tên đầu tiên phản ánh đúng contribution dự kiến nhất và tránh khóa method vào riêng PARM.

## 12. Tài liệu tham khảo chính

1. Lin et al. [PARM: Multi-Objective Test-Time Alignment via Preference-Aware Autoregressive Reward Model](https://proceedings.mlr.press/v267/lin25h.html). ICML 2025.
2. Lin et al. [Smooth Tchebycheff Scalarization for Multi-Objective Optimization](https://proceedings.mlr.press/v235/lin24y.html). ICML 2024.
3. Sener and Koltun. [Multi-Task Learning as Multi-Objective Optimization](https://proceedings.neurips.cc/paper_files/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html). NeurIPS 2018.
4. Yu et al. [Gradient Surgery for Multi-Task Learning](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html). NeurIPS 2020.
5. Liu et al. [Conflict-Averse Gradient Descent for Multi-task Learning](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html). NeurIPS 2021.
6. Lopez-Paz and Ranzato. [Gradient Episodic Memory for Continual Learning](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html). NeurIPS 2017.
7. Lin et al. [Pareto Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2019/hash/685bfde03eb646c27ed565881917c71c-Abstract.html). NeurIPS 2019.
8. Mahapatra and Rajan. [Multi-Task Learning with User Preferences: Gradient Descent with Controlled Ascent in Pareto Optimization](https://proceedings.mlr.press/v119/mahapatra20a.html). ICML 2020.
9. Navon et al. [Multi-Task Learning as a Bargaining Game](https://proceedings.mlr.press/v162/navon22a.html). ICML 2022.
10. Zhou et al. [Beyond One-Preference-Fits-All Alignment: Multi-Objective Direct Preference Optimization](https://aclanthology.org/2024.findings-acl.630/). Findings of ACL 2024.
11. Li et al. [Self-Improvement Towards Pareto Optimality: Mitigating Preference Conflicts in Multi-Objective Alignment](https://aclanthology.org/2025.findings-acl.574/). Findings of ACL 2025.
12. Li et al. [Gradient-Adaptive Policy Optimization: Towards Multi-Objective Alignment of Large Language Models](https://aclanthology.org/2025.acl-long.549/). ACL 2025.
13. Xu et al. [Understanding Conflicts in Multi-Objective Alignment through Reward Consistency](https://aclanthology.org/2026.findings-acl.269/). Findings of ACL 2026.
14. Yang et al. [Preference Controllable Reinforcement Learning with Advanced Multi-Objective Optimization](https://proceedings.mlr.press/v267/yang25ax.html). ICML 2025.
15. [UniARM: Towards a Unified Autoregressive Reward Model for Multi-Objective Test-Time Alignment](https://arxiv.org/abs/2602.09538). arXiv preprint, 2026; trạng thái chưa peer-reviewed tại thời điểm viết proposal.

## 13. Ghi chú về bằng chứng và tính toàn vẹn

- Phần mô tả PARM/STCH dựa trên paper gốc và source code local của PARM/PGC-PARM.
- Các thống kê trace và benchmark lấy từ artifact hiện có trong thư mục `test/PGC-PARM`; chúng là exploratory evidence.
- “Architecture–objective mismatch” là giả thuyết tổng hợp của proposal, không phải kết luận đã được PARM hoặc STCH paper công bố.
- Proposal và tổng hợp tài liệu có hỗ trợ của AI; mọi định lý, số liệu và citation cần được tác giả kiểm tra lại trước khi đưa vào manuscript.
