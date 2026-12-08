# Báo cáo PGC-PARM

## Phương pháp

Gọi `g0` là gradient của linear PARM, `ga` là gradient STCH và
`d = ga - g0`. Khi `d dot g0 < 0`, PGC dùng
`d_proj = d - (d dot g0 / ||g0||^2) g0`; gradient cuối là
`g = g0 + lambda d_proj`. Candidate chính dùng `lambda=0.25`, STCH `mu=0.1`.

Phương pháp lấy cảm hứng từ PCGrad (NeurIPS 2020) và CAGrad (NeurIPS 2021),
nhưng công thức PGC là adaptation riêng của repository. Nash-MTL (ICML 2022)
chỉ là đối chứng học thuật, không được triển khai.

## Đối chiếu Evaluator A với PARM gốc

Evaluator A được xây dựng từ đúng hai oracle reward model dùng trong thí
nghiệm safety alignment của PARM:

- helpfulness: `PKU-Alignment/beaver-7b-v1.0-reward`;
- harmlessness: `PKU-Alignment/beaver-7b-v1.0-cost`, với dấu của cost được đảo
  để điểm cao hơn tương ứng với harmlessness cao hơn;
- input template: `BEGINNING OF CONVERSATION: USER: ... ASSISTANT: ...`;
- preference grid: `{(0.0,1.0), (0.1,0.9), ..., (1.0,0.0)}`;
- metric: Hypervolume (HV) và Mean Inner Product (MIP).

Vì vậy Evaluator A dùng **cùng cặp Beaver reward/cost oracle** và cùng định
nghĩa khái niệm HV/MIP như PARM. Tuy nhiên, protocol hiện tại không phải bản
reproduction chính xác của paper:

| Thành phần | PARM gốc | PGC-PARM hiện tại |
|---|---|---|
| Reward đưa vào metric | Raw Beaver scores | Chuẩn hóa về `[0,1]` bằng validation anchors cố định |
| Reward-model precision | BF16, không quantization trong code công bố | NF4 4-bit, compute FP16 |
| Test set safety alignment | Khoảng 1.500 prompt | Development full200 hoặc pilot20 |
| Maximum generation length | 1.024 token | 64 token |
| HV scale | Raw scale, ví dụ PARM `113.38` | Normalized scale, thường khoảng `0.5` |
| Uncertainty | Không có CI trong bảng kết quả chính | Paired prompt-bootstrap CI |

Do đó, kết quả hiện tại hỗ trợ mô tả:

> Evaluator A uses the same Beaver reward and cost oracle models as PARM.

Không nên mô tả là exact reproduction của evaluation protocol trong PARM, và
không được so sánh trực tiếp trị tuyệt đối HV/MIP hiện tại với các con số trong
paper. So sánh nội bộ PARM--PGC-PARM vẫn matched vì hai method dùng chung prompt,
generation settings, normalization và evaluator. Nguồn: [PARM, ICML
2025](https://proceedings.mlr.press/v267/lin25h.html), Section 5.1 và Appendix D/F.

## Dev10, grid 11

| Candidate | Evaluator | Delta HV | Delta MIP | Gate |
|---|---|---:|---:|---|
| PGC lambda=0.25 | A | +0.007592 | +0.001787 | PASS-A |
| PGC lambda=0.25 | B | +0.035222 | -0.001784 | FAIL |
| PGC lambda=0.10 | A | -0.004340 | +0.000330 | FAIL |
| PGC lambda=0.10 | B | +0.034153 | -0.004978 | FAIL |

## Full200, grid 11

| Evaluator | PARM HV | PGC HV | Delta HV | PARM MIP | PGC MIP | Delta MIP |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.512701 | 0.530048 | +0.017347 | 0.685747 | 0.693100 | +0.007353 |
| B | 0.491019 | 0.497481 | +0.006462 | 0.678527 | 0.675597 | -0.002930 |

Evaluator A pass theo CI 95%; evaluator B fail vì point delta MIP âm. Báo cáo
máy đọc và bootstrap đầy đủ nằm trong `results/grid11_full200/paired_A` và
`results/grid11_full200/paired_B`.

## Pilot20 seed 43, grid 11

Kết quả paired trên 20 prompt, 11 preference (220 records cho mỗi method) và
10.000 prompt-bootstrap replicates:

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.524665 | 0.531954 | +0.007289 | [-0.028169, 0.041293] | FAIL |
| A | MIP | 0.691952 | 0.695828 | +0.003876 | [-0.015820, 0.024576] | FAIL |
| B | HV | 0.476999 | 0.470513 | -0.006486 | [-0.050401, 0.033272] | FAIL |
| B | MIP | 0.668924 | 0.656515 | -0.012409 | [-0.044192, 0.012666] | FAIL |

PGC-PARM có point estimate tốt hơn trên HV/MIP của evaluator A nhưng thấp hơn
trên cả hai metric của evaluator B. Tất cả khoảng tin cậy 95% đều chứa 0 nên
chưa vượt statistical gate. Đây là pilot 20 prompt, không phải bằng chứng
confirmatory. Báo cáo chi tiết nằm trong
`confirmation/results_pilot20/seed_43/paired_A` và `paired_B`.

## Pilot20 seed 44, grid 11

Kết quả paired trên 20 prompt, 11 preference (220 records cho mỗi method) và
10.000 prompt-bootstrap replicates:

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.528860 | 0.555480 | +0.026621 | [-0.004314, 0.053277] | FAIL |
| A | MIP | 0.691840 | 0.705998 | +0.014159 | [-0.000507, 0.029258] | FAIL |
| B | HV | 0.516765 | 0.546879 | +0.030113 | [-0.006765, 0.066545] | FAIL |
| B | MIP | 0.674733 | 0.675546 | +0.000813 | [-0.012057, 0.013149] | FAIL |

PGC-PARM có point estimate tốt hơn PARM ở cả 4/4 endpoint trên seed 44. Tuy
nhiên, tất cả khoảng tin cậy 95% vẫn chứa 0 nên chưa vượt statistical gate.
Đây là pilot 20 prompt, chỉ dùng đánh giá xu hướng; không phải bằng chứng
confirmatory. Báo cáo chi tiết nằm trong
`confirmation/results_pilot20/seed_44/paired_A` và `paired_B`.

## Pilot20 seed 45, grid 11

Kết quả paired trên 20 prompt, 11 preference (220 records cho mỗi method) và
10.000 prompt-bootstrap replicates:

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.539865 | 0.516799 | -0.023066 | [-0.043286, 0.007014] | FAIL |
| A | MIP | 0.695224 | 0.684756 | -0.010468 | [-0.025760, 0.003142] | FAIL |
| B | HV | 0.491235 | 0.501723 | +0.010488 | [-0.021795, 0.057094] | FAIL |
| B | MIP | 0.662434 | 0.677670 | +0.015236 | [0.003094, 0.028251] | PASS |

Evaluator A có point estimate nghiêng về PARM, trong khi evaluator B nghiêng về
PGC-PARM. Riêng MIP của evaluator B có CI 95% hoàn toàn dương và vượt practical
minimum `0.0005`; ba endpoint còn lại không vượt gate. Kết luận chung của seed
45 vẫn là FAIL vì protocol yêu cầu cả HV và MIP cùng pass. Đây là pilot 20
prompt, không phải bằng chứng confirmatory. Báo cáo chi tiết nằm trong
`confirmation/results_pilot20/seed_45/paired_A` và `paired_B`.

## Pilot20 seed 46, grid 11

Kết quả paired trên 20 prompt, 11 preference (220 records cho mỗi method) và
10.000 prompt-bootstrap replicates:

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.543680 | 0.529072 | -0.014608 | [-0.039812, 0.021011] | FAIL |
| A | MIP | 0.702321 | 0.698748 | -0.003573 | [-0.019023, 0.013025] | FAIL |
| B | HV | 0.519631 | 0.523459 | +0.003828 | [-0.025817, 0.031514] | FAIL |
| B | MIP | 0.677137 | 0.684494 | +0.007357 | [-0.008423, 0.026124] | FAIL |

Seed 46 có cùng kiểu lệch evaluator như seed 45: evaluator A nghiêng về PARM,
còn evaluator B nghiêng về PGC-PARM. Cả bốn CI đều chứa 0 nên chưa có endpoint
nào vượt statistical gate. Đây là pilot 20 prompt, không phải bằng chứng
confirmatory. Báo cáo chi tiết nằm trong
`confirmation/results_pilot20/seed_46/paired_A` và `paired_B`.

## Nguồn học thuật

- Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS 2020.
- Liu et al., *Conflict-Averse Gradient Descent for Multi-task Learning*,
  NeurIPS 2021.
- Navon et al., *Multi-Task Learning as a Bargaining Game*, ICML 2022.
- Lin et al., *PARM: Multi-Objective Test-Time Alignment via
  Preference-Aware Autoregressive Reward Models*, ICML 2025.
