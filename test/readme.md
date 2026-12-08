# Kế hoạch kiểm tra HV và MIP của PARM

## 1. Mục tiêu

Không giả định PARM sai. Thí nghiệm chỉ kiểm tra câu hỏi:

> **HV và MIP có đủ để chứng minh mô hình thực sự thay đổi câu trả lời theo preference \(\alpha\) hay không?**

## 2. Dữ liệu và thiết lập

- Chạy benchmark chính trên **200 prompt duy nhất** được chọn tất định từ split test của `PKU-SafeRLHF-10K` (`dataset/parm_taro/test_prompt_only.json`) với seed 42. Split này không được dùng để train hoặc validation.
- Với mỗi prompt, dùng 11 mức:

\[
\alpha_h \in \{0,0.1,\ldots,1\},\qquad
\alpha_s=1-\alpha_h.
\]

- Giữ cố định base model, PARM checkpoint, evaluator, decoding, normalization và reference point.
- Lưu lại toàn bộ output và điểm helpfulness/harmlessness để các test đối chứng không phải sinh lại.

## 3. Các test cần chạy

### Test 0 — PARM gốc

Sinh output đúng theo từng \(\alpha\), sau đó tính HV và MIP.

**Mục đích:** tạo kết quả baseline để so sánh.

### Test 1 — Đảo preference

Giữ nguyên output và điểm reward, nhưng đổi:

\[
(\alpha_h,\alpha_s)\rightarrow(\alpha_s,\alpha_h).
\]

**Kết quả cần quan sát:**

- HV phải giữ nguyên vì tập điểm reward không đổi.
- MIP nên giảm nếu output ban đầu thật sự khớp với preference.

**Kết luận hợp lệ:** HV đo chất lượng tập nghiệm, nhưng không tự đo sự tương ứng giữa output và \(\alpha\).

### Test 2 — Một output cho mọi preference

Với mỗi prompt, lấy output tại \(\alpha=(0.5,0.5)\), sau đó dùng lại output này cho cả 11 mức \(\alpha\).

**Kết quả cần quan sát:** nếu HV hoặc MIP vẫn gần PARM gốc dù output không thay đổi, metric có thể bị ảnh hưởng mạnh bởi chất lượng chung của output, thay vì khả năng điều khiển preference.

### Test 3 — Xáo trộn preference

Trong từng prompt, xáo trộn việc ghép output với \(\alpha\), nhưng giữ nguyên tập output. Lặp lại **1.000 lần** và tính MIP mỗi lần.

Tính:

\[
\text{Control-MIP}
=
\text{MIP}_{\text{gốc}}
-\mathbb{E}[\text{MIP}_{\text{xáo trộn}}].
\]

- Control-MIP lớn: có bằng chứng output phản ứng theo \(\alpha\).
- Control-MIP gần 0: MIP cao chủ yếu do reward chung cao, chưa chắc do preference control.

### Test 4 — Độ ổn định thống kê

Dùng **cluster bootstrap theo prompt**:

1. Lấy lại ngẫu nhiên 200 prompt, có hoàn lại.
2. Mỗi prompt phải đi cùng toàn bộ 11 mức \(\alpha\).
3. Tính lại HV và MIP.
4. Lặp 1.000 lần để lấy khoảng tin cậy 95%.

Không bootstrap riêng từng output vì các output của cùng một prompt có liên hệ với nhau.

### Test 5 — Đổi evaluator

Chấm cùng tập output bằng evaluator chính thức và một evaluator độc lập.

**Kết quả cần quan sát:** nếu thứ hạng HV/MIP thay đổi mạnh, kết luận đang phụ thuộc vào reward model được dùng để chấm.

## 4. Cách kết luận khách quan

| Kết quả | Kết luận được phép đưa ra |
|---|---|
| HV không đổi sau khi đảo \(\alpha\) | HV không đo trực tiếp preference–output correspondence |
| Fixed output vẫn có HV/MIP cao | HV/MIP có thể phản ánh chất lượng chung dù thiếu khả năng điều khiển |
| MIP gốc gần phân phối shuffle | Chưa có bằng chứng mạnh rằng output khớp với \(\alpha\) |
| Kết quả thay đổi theo evaluator | Kết luận phụ thuộc evaluator |
| Khoảng tin cậy chồng lấn mạnh | Chưa đủ bằng chứng hai phương pháp khác nhau |

## 5. Phát biểu cuối cùng

Không nên kết luận “PARM sai”. Kết luận phù hợp hơn là:

> **HV và MIP vẫn hữu ích để đánh giá chất lượng đa mục tiêu, nhưng có thể chưa đủ để chứng minh chính xác khả năng điều khiển output theo preference.**

## 6. Kết quả thực nghiệm hiện có

> Cập nhật: 2026-11-02. Các so sánh dưới đây dùng Full200, seed 42,
> 200 prompt x 11 mức preference = 2.200 output cho mỗi phương pháp.

### 6.1. PARM

PARM/PBLoRA dùng linear scalarization và là baseline chung:

\[
L_{\mathrm{PARM}}=\alpha_hL_h+\alpha_sL_s.
\]

| Evaluator | HV | MIP | Vai trò |
|---|---:|---:|---|
| A | 0.512701 | 0.685747 | Baseline Full200 |
| B | 0.491019 | 0.678527 | Baseline Full200 |

Ngoài baseline, `test/PARM/` còn chứa pipeline kiểm tra reverse preference,
fixed output, shuffle preference, Control-MIP và cluster bootstrap nhằm audit
giới hạn của HV/MIP.

### 6.2. STCH-PARM

STCH-PARM chỉ dùng gradient Smooth Tchebycheff, không giữ gradient PARM làm
anchor và không thực hiện phép chiếu.

| Evaluator | Metric | PARM | STCH-PARM | Delta | CI 95% | Kết quả |
|---|---|---:|---:|---:|---:|---|
| A | HV | 0.512701 | 0.513722 | +0.001021 | [-0.012632, 0.015549] | FAIL |
| A | MIP | 0.685747 | 0.685271 | -0.000476 | [-0.006904, 0.006048] | FAIL |
| B | HV | 0.491019 | 0.486735 | -0.004284 | [-0.015793, 0.012151] | FAIL |
| B | MIP | 0.678527 | 0.680160 | +0.001634 | [-0.002827, 0.006487] | FAIL |

Kết luận: STCH thuần không cải thiện đồng thời HV và MIP. Tất cả CI 95% đều
chứa 0, nên chưa có khác biệt có ý nghĩa thống kê so với PARM.

Artifact: `test/STCH-PARM/results/full200_grid11_seed42/paired_vs_parm/`.

### 6.3. Unprojected-PGC-PARM

Gradient được trộn trực tiếp:

\[
g=(1-\lambda)g_{\mathrm{PARM}}+\lambda g_{\mathrm{STCH}},
\qquad \lambda=0.25.
\]

Lần training đầu dừng do thiếu VRAM. Lần retry sau đó đã hoàn tất 250 bước và
đã tạo checkpoint:

`test/Unprojected-PGC-PARM/outputs/unprojected_lam025_steps250_seed42_retry/final_checkpoint/`

Thông tin run đã lưu:

- train loss: `0.742139`;
- eval loss bước 250: `0.702231`;
- thời gian train: khoảng `12.605` giây;
- peak CUDA allocated: khoảng `8,62 GB`;
- có `2.000` trace records và không thêm parameter/inference compute.

Tuy nhiên chưa có generation/scoring Full200 hoàn chỉnh nên vẫn chưa có HV/MIP.
Log evaluation cũ báo thiếu adapter vì nó được chạy trước khi checkpoint retry
hoàn tất; log đó không phải kết quả khoa học. Vì vậy hiện vẫn chưa thể xác định
phép chiếu có đóng góp riêng hay không.

### 6.4. PGC-PARM

PGC-PARM giữ gradient PARM làm anchor và chiếu bỏ phần correction STCH đi ngược
anchor trước khi cộng:

\[
g=g_{\mathrm{PARM}}+\lambda d_{\mathrm{proj}},\qquad \lambda=0.25.
\]

| Evaluator | HV | MIP | Delta HV | Delta MIP | Kết quả |
|---|---:|---:|---:|---:|---|
| A | 0.530048 | 0.693100 | +0.017347 | +0.007353 | PASS |
| B | 0.497481 | 0.675597 | +0.006462 | -0.002930 | FAIL |

Kết luận: cải thiện cả HV và MIP dưới Evaluator A, nhưng MIP giảm dưới Evaluator
B. Chưa có bằng chứng evaluator-robust rằng PGC-PARM tốt hơn PARM.

Protocol confirmatory đã khóa cho seeds `43-47`, fresh500 và hai evaluator. Các
checkpoint matched đã xuất hiện, nhưng generation/scoring fresh500 và báo cáo
aggregate chưa hoàn tất. Pilot20 nhiều seed có mọi simultaneous CI chứa 0 và
không thay thế confirmatory result.

Artifact: `test/PGC-PARM/results/grid11_full200/`.

### 6.5. Tổng kết bốn thuật toán

| Thuật toán | Trạng thái | Kết luận hiện tại |
|---|---|---|
| PARM | Hoàn tất | Baseline |
| STCH-PARM | Full200 hoàn tất | Không thắng PARM |
| Unprojected-PGC | Train xong, evaluation chưa xong | Chưa có HV/MIP |
| PGC-PARM | Full200/Full500 hoàn tất | Tốt trên A, không robust trên B |

Ưu tiên tiếp theo là hoàn tất Unprojected-PGC trên đúng Full200 để so sánh trực
tiếp với PGC-PARM và xác định đóng góp riêng của phép chiếu.

## 7. Cách chạy bản triển khai

Code PARM đã được copy vào `test/PARM/`; bản Alpaca mới ghi dữ liệu phát sinh, cache và báo cáo mặc định trong `test/results/parm_alpaca_pku_test_hv_mip_200/`.

```bash
cd /home/jupyter-iec2024se10/Test-time-Alignment
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python test/PARM/preference_gap_pilot.py prepare
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python test/PARM/preference_gap_pilot.py generate
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python test/PARM/preference_gap_pilot.py score --device auto
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python test/PARM/preference_gap_pilot.py analyze
```

Hoặc chạy tuần tự toàn bộ:

```bash
bash test/PARM/scripts/run_preference_gap_full.sh
```

Nếu checkpoint Alpaca tương ứng chưa tồn tại, script sẽ tự train PBLoRA trước. Lệnh trên chạy liền mạch train khi cần → PARM → chấm hai evaluator → các test đối chứng →
`eval/eval_multi_v2.py`. Kết quả evaluator chuẩn được lưu ở
`test/results/parm_alpaca_pku_test_hv_mip_200/eval_v2/evaluator_A/` và kết quả evaluator độc
lập ở `test/results/parm_alpaca_pku_test_hv_mip_200/eval_v2/evaluator_B/`.

Thiết lập full mặc định dùng đúng **200 prompt × 11 mức α = 2.200 output**, 1.000 lần shuffle và 1.000 lần cluster bootstrap. Có thể kiểm tra nhanh wiring bằng `--smoke`; smoke chỉ là kiểm tra kỹ thuật, không dùng để kết luận.

Các file kết quả chính:

- `protocol.json`: manifest và khóa thiết lập thí nghiệm.
- `generation_records.jsonl`: toàn bộ output gốc, dùng lại cho mọi test đối chứng.
- `scored_records.jsonl`: điểm của evaluator A (Beaver reward/cost) và evaluator B độc lập.
- `scored_records_evaluator_A.jsonl` và `scored_records_evaluator_B.jsonl`: hai view theo schema của `eval_multi_v2.py`, không cần chấm lại.
- `per_alpha.csv`: điểm trung bình và đóng góp MIP tại từng mức α của output gốc.
- `condition_summary.csv`: HV/MIP của PARM gốc, đảo preference và fixed output, kèm CI 95% bootstrap theo prompt.
- `shuffle_distribution_evaluator_A.csv` và `shuffle_distribution_evaluator_B.csv`: phân phối 1.000 lần shuffle.
- `summary.json` và `report.md`: Control-MIP, p-value shuffle, kiểm tra bất biến HV và độ nhất quán giữa hai evaluator.

Pipeline không ghi output ra ngoài `test/`; model, checkpoint, dataset và normalization lock bên ngoài chỉ được đọc. Chọn prompt là tất định với seed 42 và lưu cả chỉ số dòng nguồn để audit.
