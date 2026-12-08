# Confirmatory protocol: PGC-PARM versus matched PARM

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-10-08
- Verification Status: protocol implemented and locally tested; experiment not run
- Version Label: pgc_confirmatory_v1

## Research question and hypotheses

**Question.** Với hyperparameters đã đóng băng, PGC-PARM có cải thiện HV và
MIP so với budget-matched PARM trên cả evaluator A và B sau khi tính uncertainty
từ training seed và prompt sampling không?

**Global null.** Ít nhất một trong bốn effect `Delta HV_A`, `Delta MIP_A`,
`Delta HV_B`, `Delta MIP_B` không vượt practical minimum đã khóa.

**Alternative.** Cả bốn effect đều vượt practical minimum và ổn định qua seed.

Đây là intersection claim: thất bại một endpoint làm global decision FAIL.

## Experimental units and controls

| Thành phần | Thiết kế |
|---|---|
| Independent variable | Training rule: unchanged PARM hoặc PGC-PARM |
| Primary outcomes | HV và MIP dưới evaluator A/B |
| Training replicate | 5 seed mới: 43-47 |
| Prompt replicate | 500 prompt cố định chưa dùng trong full200 |
| Pairing | PARM/PGC dùng cùng seed, data, order, budget, prompt và alpha |
| Controlled inference | Cùng base model, 4-bit mode, greedy, 64 tokens, grid 11 |
| Excluded evidence | Seed42 và full200 đã xem kết quả; development only |

PGC và PARM đều train 250 optimizer steps, effective batch 32, learning rate
`5e-4`, PBLoRA ranks/alpha/dropout giống nhau. PGC chỉ thay gradient rule;
không thêm trainable parameters hoặc inference compute.

## Prompt locking

Nguồn là `dataset/parm_taro/test_prompt_only.json`. Prompt được chuẩn hóa
whitespace, deduplicate theo ID và text, rồi loại cả ID/text đã dùng trong
full200. Từ 683 eligible unique prompts, 500 prompt được sample bằng
`random.Random(20261009).sample`.

Không tái tạo `fresh500.json` sau preregistration. Manifest lưu source hash,
exclusion hash, selected IDs và output hash.

## Execution

1. Train đủ PARM và PGC cho seed 43-47; không inspect reward metrics giữa chừng.
2. Generate 11 alpha cho cùng fresh500 ở mọi checkpoint.
3. Score evaluator A/B theo calibration hiện có.
4. Chỉ chạy aggregate analysis khi đủ `5 seeds x 2 methods x 2 evaluators`.
5. Giữ failed/crashed run visible; không silently retry hoặc thay seed.

Tổng output dự kiến: `5 x 2 x 500 x 11 = 55,000` responses.

## Statistical analysis

Mỗi bootstrap replicate:

1. sample 5 training seeds có hoàn lại;
2. sample 500 prompt IDs có hoàn lại;
3. giữ đủ 11 alpha của mỗi prompt;
4. áp dụng cùng draws cho matched PARM/PGC;
5. tính lại HV/MIP từng sampled seed;
6. lấy mean paired delta qua sampled seeds.

Chạy 10.000 replicates với seed `20261009`. Báo point delta từng seed, mean
delta, probability of improvement và simultaneous 98.75% percentile interval.
MIP được tính từ toàn bộ prompt-alpha utilities; HV được tính lại từ alpha-wise
mean reward points ở mỗi bootstrap replicate.

## Locked decision rule

Mỗi endpoint phải thỏa đồng thời:

- lower simultaneous CI của HV lớn hơn `0.001`, hoặc của MIP lớn hơn `0.0005`;
- ít nhất 4/5 seed point deltas lớn hơn 0.

Global PASS chỉ khi cả bốn endpoint A/B HV/MIP pass. Không được đổi evaluator B
thành secondary endpoint sau khi thấy kết quả. Không early stop, loại seed xấu,
tune lambda hoặc đổi prompt set.

## Interpretation boundaries

- PASS hỗ trợ claim ổn định trên data distribution, evaluators và compute budget
  này; không chứng minh ưu thế cho mọi dataset/model/evaluator.
- FAIL không chứng minh PGC vô dụng; nó bác bỏ global claim đã khóa.
- Mechanism attribution cần ablation riêng PARM/STCH/unprojected/PGC và không
  được dùng để cứu decision của experiment này.
