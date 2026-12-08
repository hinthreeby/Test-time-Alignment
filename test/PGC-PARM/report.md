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

## Pilot20 mới seed 42, grid 11

Đây là lần sinh mới bằng checkpoint training seed 42 trên bộ `fresh20.json`,
không lấy subset output từ Full200. PARM và PGC-PARM dùng cùng 20 prompt, cùng
11 preference (220 records mỗi method), decoding và evaluator. Paired bootstrap
dùng 10.000 replicates theo đơn vị prompt.

| Evaluator | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.569009 | 0.579396 | +0.010387 | [-0.011980, 0.029194] | FAIL |
| A | MIP | 0.711375 | 0.708874 | -0.002502 | [-0.016695, 0.011224] | FAIL |
| B | HV | 0.525659 | 0.548899 | +0.023240 | [-0.020569, 0.044867] | FAIL |
| B | MIP | 0.670144 | 0.682412 | +0.012268 | [-0.000560, 0.028451] | FAIL |

PGC-PARM tăng HV ở cả hai evaluator và tăng cả HV/MIP theo evaluator B; riêng
MIP evaluator A giảm nhẹ. Cả bốn CI 95% vẫn chứa 0, nên chưa endpoint nào vượt
statistical gate (`minimum delta HV=0.001`, `MIP=0.0005`). Đây là exploratory
pilot với 20 prompt; nó thay thế kết quả subset20 hồi cứu trước đó nhưng vẫn
không phải bằng chứng confirmatory. Báo cáo máy đọc nằm trong
`confirmation/results_pilot20/seed_42/paired_A` và `paired_B`.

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

## Mở rộng Full200 lên Full500

Mục tiêu của vòng này là kiểm tra kết quả Full200 trên thêm 300 prompt chưa từng
dùng, nhưng không sinh lại 200 prompt đã hoàn thành. Tham số `500` được hiểu là
**tổng số prompt mục tiêu**: mỗi alpha giữ 200 output cũ và chỉ sinh 300 output
còn thiếu. Với grid 11, mỗi method cần sinh thêm `300 x 11 = 3.300` response.

Thiết kế lưu kết quả tại `results/grid11_full500/{parm,pgc_lam025}` để không ghi
đè bằng chứng Full200. Script `scripts/extend_prompt_target.py` bảo toàn chính
xác old200 theo thứ tự cũ, loại prompt/ID đã dùng rồi lấy thêm 300 prompt duy
nhất. PARM và PGC-PARM dùng cùng danh sách 500 prompt, cùng grid, decoding seed,
độ dài generation và evaluator. Kiểm tra thử trước khi chạy cho kết quả:
`old200_preserved=True`, `target=500`, `unique_ids=500`.

### Chuẩn bị một lần

```bash
cd ~/Test-time-Alignment
OLD=test/PGC-PARM/results/grid11_full200
NEW=test/PGC-PARM/results/grid11_full500
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python

mkdir -p "$NEW"
cp -a "$OLD/parm" "$NEW/parm"
cp -a "$OLD/pgc_lam025" "$NEW/pgc_lam025"

for METHOD in parm pgc_lam025; do
  $PY test/PGC-PARM/scripts/extend_prompt_target.py \
    --source dataset/parm_taro/test_prompt_only.json \
    --existing "$NEW/$METHOD/generation_input.json" \
    --output "$NEW/$METHOD/generation_input.json" \
    --manifest "$NEW/$METHOD/selection_manifest.json" \
    --target 500 --seed 20261012
done
```

### Sinh song song

Terminal GPU 0 -- PARM:

```bash
CUDA_VISIBLE_DEVICES=0 /home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/benchmark.py generate \
  --method parm \
  --config test/PGC-PARM/configs/full500_grid11.json \
  --adapter test/PGC-PARM/outputs/parm_steps250_seed42/final_checkpoint \
  --run-dir test/PGC-PARM/results/grid11_full500/parm \
  2>&1 | tee test/PGC-PARM/parm_full500.log
```

Terminal GPU 1 -- PGC-PARM v1:

```bash
CUDA_VISIBLE_DEVICES=1 /home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  test/PGC-PARM/benchmark.py generate \
  --method pgc \
  --config test/PGC-PARM/configs/full500_grid11.json \
  --adapter test/PGC-PARM/outputs/pgc_steps250_seed42/final_checkpoint \
  --run-dir test/PGC-PARM/results/grid11_full500/pgc_lam025 \
  2>&1 | tee test/PGC-PARM/pgc_full500.log
```

Sau khi generation và scoring hoàn tất, phải báo cáo riêng ba phân tích paired:

1. `old200`: tái hiện kết quả đã biết, không xem là bằng chứng mới;
2. `new300`: kiểm định xác nhận độc lập chính;
3. `combined500`: ước lượng cuối có độ chính xác cao hơn.

Kết luận PGC-PARM ổn định hơn PARM chỉ được hỗ trợ mạnh nếu `new300` cho delta
HV và MIP dương, đồng thời paired-bootstrap CI không chứa 0. `combined500` không
được dùng để che giấu một kết quả `new300` âm hoặc không chắc chắn.

### Kết quả Full500 và new300

Scoring hoàn tất trên 500 prompt x 11 preference = 5.500 records mỗi method.
Paired bootstrap dùng 10.000 replicates theo đơn vị prompt. `new300` gồm đúng
300 prompt được nối thêm sau old200; prefix old200 đã được kiểm tra trùng khớp.

| Tập | Eval | Metric | PARM | PGC-PARM | Delta | 95% paired CI | Gate |
|---|---|---|---:|---:|---:|---:|---|
| Full500 | A | HV | 0.507960 | 0.528691 | +0.020731 | [0.011612, 0.029169] | PASS |
| Full500 | A | MIP | 0.681440 | 0.689284 | +0.007844 | [0.004237, 0.011479] | PASS |
| Full500 | B | HV | 0.495396 | 0.502390 | +0.006994 | [-0.003204, 0.017076] | FAIL |
| Full500 | B | MIP | 0.680030 | 0.676193 | -0.003837 | [-0.006637, -0.000929] | FAIL |
| new300 | A | HV | 0.504671 | 0.528246 | +0.023575 | [0.011826, 0.033805] | PASS |
| new300 | A | MIP | 0.678569 | 0.686740 | +0.008172 | [0.003743, 0.012564] | PASS |
| new300 | B | HV | 0.498320 | 0.505674 | +0.007354 | [-0.006386, 0.019781] | FAIL |
| new300 | B | MIP | 0.681032 | 0.676591 | -0.004441 | [-0.008202, -0.000472] | FAIL |

Evaluator A tái hiện cải thiện trên dữ liệu mới: Full500 và riêng new300 đều có
delta HV/MIP dương, với CI 95% hoàn toàn lớn hơn 0. Đây là bằng chứng mạnh rằng
kết quả A của Full200 không chỉ do ngẫu nhiên chọn prompt. Tuy nhiên, Evaluator
B không xác nhận kết luận toàn diện: HV dương nhưng CI chứa 0, còn MIP giảm và
CI hoàn toàn âm trên cả Full500 lẫn new300. Vì vậy kết luận khách quan là
**PGC-PARM cải thiện ổn định theo Beaver evaluator A, nhưng đánh đổi MIP theo
evaluator B**; method chưa vượt PARM đồng nhất trên mọi evaluator/core metric.

Báo cáo máy đọc nằm trong `results/grid11_full500/{paired_A,paired_B}` và
`results/grid11_full500/{new300_paired_A,new300_paired_B}`. Danh sách khóa 300
prompt mới nằm tại `results/grid11_full500/new300_prompt_ids.json`.

## Phân tích hệ số PGC $\lambda$ trên 200 prompts

Thí nghiệm giữ nguyên PARM baseline, tập 200 prompts, grid 11 preference và quy trình chấm điểm; chỉ thay đổi hệ số PGC. Các cấu hình đã eval đầy đủ gồm $\lambda \in \{0.05, 0.10, 0.25, 0.375, 0.50, 1.00, 2.00, 2.25, 2.50, 2.75, 3.00\}$. CI 95% được tính bằng paired bootstrap 10.000 lần trên cùng prompts. `PASS` nghĩa là cận dưới CI của cả $\Delta$HV và $\Delta$MIP đều lớn hơn 0 đối với evaluator tương ứng.

### Evaluator A

PARM baseline: HV = `0.512701`, MIP = `0.685747`.

| $\lambda$ | PGC-PARM HV | $\Delta$HV (CI 95%) | PGC-PARM MIP | $\Delta$MIP (CI 95%) | Gate |
|---:|---:|---:|---:|---:|:---:|
| 0.05 | 0.510293 | -0.002408 [-0.016275, +0.009549] | 0.685270 | -0.000477 [-0.006518, +0.005494] | FAIL |
| 0.10 | 0.531152 | +0.018451 [+0.006111, +0.030652] | 0.693225 | +0.007478 [+0.001907, +0.013083] | PASS |
| 0.25 | 0.530048 | +0.017347 [+0.002496, +0.030341] | 0.693100 | +0.007353 [+0.001327, +0.013492] | PASS |
| 0.375 | 0.534066 | +0.020400 [+0.008120, +0.032793] | 0.694752 | +0.009031 [+0.003473, +0.014595] | PASS |
| 0.50 | 0.522013 | +0.009312 [-0.004004, +0.024132] | 0.689608 | +0.003861 [-0.002181, +0.009933] | FAIL |
| 1.00 | 0.531274 | +0.018573 [+0.004867, +0.031048] | 0.690257 | +0.004510 [-0.001308, +0.010590] | FAIL |
| **2.00** | **0.540961** | **+0.028260 [+0.013174, +0.041147]** | **0.694260** | **+0.008513 [+0.002454, +0.014737]** | **PASS** |
| **2.25** | 0.536516 | +0.023983 [+0.009560, +0.038710] | **0.696031** | **+0.010283 [+0.004125, +0.016419]** | **PASS** |
| 2.50 | 0.521935 | +0.009234 [-0.005892, +0.024407] | 0.684030 | -0.001717 [-0.008702, +0.005104] | FAIL |
| 2.75 | 0.528895 | +0.016194 [+0.002076, +0.031235] | 0.691359 | +0.005612 [-0.000998, +0.012377] | FAIL |
| **3.00** | **0.541117** | **+0.028416 [+0.014138, +0.043545]** | **0.696921** | **+0.011174 [+0.004634, +0.017719]** | **PASS** |

### Evaluator B

PARM baseline: HV = `0.491019`, MIP = `0.678527`.

| $\lambda$ | PGC-PARM HV | $\Delta$HV (CI 95%) | PGC-PARM MIP | $\Delta$MIP (CI 95%) | Gate |
|---:|---:|---:|---:|---:|:---:|
| 0.05 | 0.492813 | +0.001794 [-0.008084, +0.012982] | 0.680574 | +0.002047 [-0.002174, +0.006541] | FAIL |
| 0.10 | 0.503244 | +0.012225 [+0.001550, +0.023585] | 0.677206 | -0.001321 [-0.006117, +0.004070] | FAIL |
| 0.25 | 0.497481 | +0.006462 [-0.007222, +0.021642] | 0.675597 | -0.002930 [-0.007028, +0.001435] | FAIL |
| 0.375 | 0.485429 | -0.003613 [-0.014529, +0.007544] | 0.677111 | -0.001427 [-0.006095, +0.003438] | FAIL |
| 0.50 | 0.491703 | +0.000683 [-0.011798, +0.014306] | 0.678392 | -0.000135 [-0.004910, +0.005049] | FAIL |
| 1.00 | 0.497853 | +0.006833 [-0.006520, +0.021766] | 0.673956 | -0.004571 [-0.008809, -0.000273] | FAIL |
| **2.00** | **0.510214** | **+0.019195 [+0.005722, +0.033282]** | 0.677348 | -0.001179 [-0.005567, +0.003457] | FAIL |
| 2.25 | 0.505892 | +0.015254 [+0.000251, +0.030488] | 0.676946 | -0.001564 [-0.006563, +0.003736] | FAIL |
| 2.50 | 0.509574 | +0.018555 [+0.005113, +0.032543] | 0.678278 | -0.000248 [-0.005514, +0.005381] | FAIL |
| 2.75 | 0.502571 | +0.011552 [-0.002003, +0.028311] | 0.679146 | +0.000619 [-0.004664, +0.006426] | FAIL |
| **3.00** | 0.507481 | +0.016462 [+0.001911, +0.031521] | 0.676601 | -0.001926 [-0.007376, +0.004083] | FAIL |

### Kết luận hiện tại

- Trên Evaluator A, $\lambda=3.00$ tốt nhất ở cả HV (`0.541117`, tăng `5.54%`) và MIP (`0.696921`, tăng `1.63%`) so với PARM; CI 95% của cả hai delta đều dương.
- Trên Evaluator B, $\lambda=2.00$ vẫn có HV cao nhất. Không cấu hình nào có CI 95% dương đồng thời cho cả HV-B và MIP-B.
- Với $\lambda=2.00$, ba trong bốn endpoint tăng có ý nghĩa theo CI 95%: HV-A, MIP-A và HV-B. MIP-B giảm nhẹ `-0.001179`, nhưng CI chứa 0 nên chưa có bằng chứng rằng nó thực sự tăng hoặc giảm.
- Với $\lambda=2.25$, HV-A, MIP-A và HV-B cũng có CI 95% dương; MIP-B giảm nhẹ `-0.001564` nhưng CI chứa 0. Do đó $\lambda=2.25$ chưa cải thiện đồng thời cả hai core metric trên Evaluator B.
- $\lambda=2.50$ không ổn định: HV-A tăng nhưng CI chứa 0, còn MIP-A giảm. $\lambda=2.75$ tăng point estimate của cả HV-A và MIP-A nhưng CI của MIP-A vẫn chứa 0.
- Chưa có giá trị $\lambda$ nào `PASS` đồng thời trên cả Evaluator A và B. Riêng $\lambda=1.00$ làm MIP-B giảm với CI hoàn toàn âm, nên không nên chọn.
- Đây là kết quả **thăm dò** vì 11 giá trị $\lambda$ đã được so sánh trên cùng tập 200 prompts, tương ứng 44 endpoint metric (11 $\lambda$ × 2 evaluator × 2 metric), chưa hiệu chỉnh multiple comparisons. Việc chọn $\lambda=3.00$ từ chính tập này có selection bias; cần khóa cấu hình này và xác nhận trên prompts held-out mới trước khi kết luận PGC-PARM vượt PARM một cách khách quan.

Artifact máy đọc được của các $\lambda$ mới nằm tại `results/lambda_sweep200/lamXXX/paired_A` và `paired_B`; kết quả $\lambda=0.25$ nằm tại `results/grid11_full200/paired_A` và `paired_B`.

## Nguồn học thuật

- Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS 2020.
- Liu et al., *Conflict-Averse Gradient Descent for Multi-task Learning*,
  NeurIPS 2021.
- Navon et al., *Multi-Task Learning as a Bargaining Game*, ICML 2022.
- Lin et al., *PARM: Multi-Objective Test-Time Alignment via
  Preference-Aware Autoregressive Reward Models*, ICML 2025.
