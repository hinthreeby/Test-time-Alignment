# Báo cáo CG-PGC-PARM v3

## Trạng thái

- Code: hoàn tất.
- Unit test: 7/7 pass.
- Dry-run training: pass.
- Checkpoint/HV/MIP: chưa có; không tuyên bố cải thiện thực nghiệm.

## Vấn đề của PGC-PARM gốc

Trên 10.000 micro-batch của năm seed 43–47, correction STCH xung đột với
gradient PARM khoảng 68% và gần 95% tại preference cân bằng. PGC v1 biến phần
xung đột thành hướng trực giao. Đây là cơ chế có khả năng tạo seed variance vì
hướng trực giao không cải thiện PARM loss ở bậc một nhưng vẫn đổi trajectory.

## Thay đổi duy nhất

CG-PGC giữ nguyên PBLoRA, ARM loss, STCH, dữ liệu và hyperparameter train. Nó:

1. bỏ correction nếu `dot(d, g_PARM) <= 0`;
2. nhân correction còn lại với positive cosine;
3. cap injected correction ở `0.05 * ||g_PARM||`.

```text
d = g_STCH - g_PARM
a = max(0, cosine(d, g_PARM))
s = min(0.25*a, 0.05*||g_PARM||/(||d||+eps))
g = g_PARM + s*d
```

Replay trên trace cũ dự đoán correction active ở 31,56% batch, injected/base
ratio trung bình 0,54% và tối đa 5%.

## Gate thực nghiệm

1. Train seed 42, 250 step.
2. Eval dev10 trên grid 11 với evaluator A/B.
3. Chỉ tăng lên fresh50 nếu cả HV và MIP đều dương trên cả hai evaluator.
4. Chỉ chạy full200 sau khi khóa candidate.
5. Kiểm tra training-seed robustness trên seed mới sau development.

Kết quả seed 42 chỉ là development evidence, không được dùng để tuyên bố ổn
định qua seed.
