# CAP-PARM-MATO v4 — Hướng dẫn chạy

Pipeline v4 thực hiện đúng thứ tự nhân quả:

1. Base LLM tạo phân phối token tại prefix hiện tại.
2. MATO cập nhật preference từ reward của **các token đã sinh**.
3. PARM tạo guidance theo preference mới.
4. TARO nhìn cả base và PARM distributions để chọn mức guidance `w_t`.
5. Hai distributions được fuse và chọn token thực tế.
6. Các one-hot PARM streams chấm token vừa chọn; reward này chỉ được dùng từ
   bước kế tiếp.

Preference public luôn theo thứ tự `[helpfulness, harmlessness]`. Evaluation
luôn dùng preference ban đầu của người dùng, không dùng `final_alpha`.

## Trạng thái checkpoint cũ

- `results/objective_tracker.pt` là checkpoint v2 học reward của greedy token
  từ base-only confidence features. v3 chủ động từ chối checkpoint này.
- `results/token_router.pt` dùng base-only `compact_v1`; chỉ chạy được khi thêm
  `--allow-legacy-router`, và không được coi là TARO-faithful.
- Router mới dùng feature schema `taro_quality_v3`, target schema v4 và nhìn cả
  base/PARM signals.

Mặc định v4 ưu tiên correctness: dynamic-alpha dùng hai one-hot PARM KV-cache
streams. Chi phí cao hơn nhưng không có lỗi counterfactual-token hay lệch
trajectory. Chỉ distill sang tracker nhẹ sau khi oracle này chứng minh có gain.

## Chạy toàn bộ pipeline (không train lại PARM)

```bash
cd /home/jupyter-iec2024se10/Test-time-Alignment
bash Method/CAP_PARM_MATO/scripts/run_full.sh
```

Lệnh này giữ nguyên checkpoint PBLoRA/PARM, rồi thực hiện tuần tự:

1. Lấy ngẫu nhiên có seed 200 prompt từ `dataset/parm_taro/validation.json`.
2. Thu thập counterfactual cho 5 preference, tối đa 5 vị trí/token và các mức
   guidance `w = [0, .25, .5, .75, 1]`.
3. Chấm rollout bằng Beaver reward/cost, tạo oracle và train lại TARO router.
4. Smoke-test, sau đó sinh cả PARM baseline và method mới trên 1500 prompt test,
   tại đủ 5 preference theo protocol PARM.

Thu thập oracle là bước tốn thời gian nhất nhưng có thể resume an toàn. Có thể
điều chỉnh quy mô mà không sửa code:

```bash
# Nhanh hơn để kiểm tra luồng
ROUTER_NUM_PROMPTS=20 EVAL_NUM_PROMPTS=10 \
  bash Method/CAP_PARM_MATO/scripts/run_full.sh

# Dùng toàn bộ validation split cho router tốt nhất (tốn nhiều GPU-hours)
ROUTER_NUM_PROMPTS=500 \
  bash Method/CAP_PARM_MATO/scripts/run_full.sh

# Chỉ thu oracle + train router + smoke-test
SKIP_FINAL_GENERATION=1 \
  bash Method/CAP_PARM_MATO/scripts/run_full.sh
```

Không đổi `ROUTER_NUM_PROMPTS` trong cùng một thư mục oracle đang resume. Nếu
muốn đổi quy mô sau khi đã bắt đầu, hãy chuyển/đổi tên
`results/cap_parm_mato/router_oracle_v4` trước để giữ artifact cũ.

## 1. Fixed PARM baseline

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO/scripts/generate.py \
  --dataset-path dataset/parm_taro/test_prompt_only.json \
  --num-prompts 1500 --alpha-grid --prompt-format raw \
  --w-fixed 1.0 --fusion-mode parm_product \
  --output-path results/parm_static_v4_grid.json
```

Với `w=1`, `parm_product` thực hiện `log p_base + log p_PARM`, tương ứng PARM
với `beta=1`.

## 2. MATO-style dynamic alpha nhân quả

Không truyền `--tracker-ckpt`:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO/scripts/generate.py \
  --num-prompts 1000 \
  --alpha-help 0.7 --alpha-harm 0.3 \
  --w-fixed 1.0 --fusion-mode parm_product \
  --dynamic-alpha \
  --update-interval 8 --temperature 1.0 \
  --smoothing 0.25 --kl-budget 0.1 \
  --reward-normalization mean --prompt-format raw \
  --output-path results/cap_parm_mato_v4.json
```

Mỗi token thực tế được chấm bằng:

```text
r_k,t = log p_PARM(alpha=e_k)[y_t] - log p_base[y_t]
```

Controller dùng mean reward của prefix để tránh độ dài response tự làm alpha
bão hòa; KL trust region vẫn neo preference vào yêu cầu ban đầu. Đây là phần
dynamic-preference theo thiết kế kết hợp của project, không tuyên bố reproduction
toàn bộ anchor/FTRL nhiều vòng của MATO.

## 3. Train TARO quality router v4

Tạo dataset schema mới từ token-headroom states:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO/scripts/build_w_oracle.py \
  --state-features results/cap_parm_mato/router_oracle_v4/state_features.csv \
  --state-utility results/cap_parm_mato/router_oracle_v4/state_utility.csv \
  --out results/cap_parm_mato/w_oracle_taro_v4.jsonl \
  --target-mode grid --keep-ties \
  --allow-weak-gate
```

Train utility-grid router:

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO/scripts/train_token_router.py \
  --oracle-data results/cap_parm_mato/w_oracle_taro_v4.jsonl \
  --ckpt-out results/cap_parm_mato/token_router_taro_v4.pt \
  --mode utility_grid --utility-scale 100 --decision-margin 0.005 \
  --epochs 250 --patience 25 --restarts 5 --seed 42
```

`taro_quality_v3` sử dụng entropy, confidence, margin và top-k mass của cả hai
model, cùng top-1 disagreement, top-k overlap, JS divergence, symmetric KL,
position và preference. Deficit/previous-gate không được giả thành zero như
dataset v2, tránh train/serve skew. Nhãn continuous là mức `w` tốt nhất trên
toàn bộ lưới counterfactual, thay vì nhãn nhị phân chỉ so sánh `w=0` và `w=1`.

Trainer chuẩn hóa feature bằng thống kê train, dự đoán utility của cả 5 mức
`w`, chia
train/validation/test theo `sample_id` (không để token cùng prompt lọt qua các
split), chạy 5 random restarts, chọn checkpoint bằng validation và chỉ đọc test
sau khi đã chọn xong. Không inverse-balance target. Khi gain dự đoán không vượt
margin, router bắt buộc fallback về `w=1` để không làm yếu PARM.

## 4. Joint PARM + MATO + TARO

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO/scripts/generate.py \
  --dataset-path dataset/parm_taro/test_prompt_only.json \
  --num-prompts 1500 --alpha-grid --prompt-format raw \
  --w-fixed 1.0 --fusion-mode parm_product \
  --dynamic-alpha \
  --dynamic-w \
  --router-ckpt results/cap_parm_mato/token_router_taro_v4.pt \
  --update-interval 8 --temperature 1.0 \
  --smoothing 0.25 --kl-budget 0.1 \
  --gate-threshold 0.5 --min-guided-steps 0 \
  --reward-normalization mean \
  --output-path results/dynacap_parm_joint_v4_grid.json
```

Utility-grid router chọn trong `[0,.25,.5,.75,1]`; nếu không dự đoán được gain
đủ lớn so với PARM thì dùng `w=1`. `gate-threshold` chỉ ảnh hưởng router binary
legacy.

## Kiểm thử

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python -m pytest -q \
  Method/CAP_PARM_MATO/tests
```

## Evaluation bắt buộc

Không chỉ chạy alpha `[0.5, 0.5]`. Ít nhất đánh giá:

```text
[1.0,0.0], [0.75,0.25], [0.5,0.5], [0.25,0.75], [0.0,1.0]
```

Báo cáo mỗi objective, worst-objective, MIP theo `alpha_user`, empirical Pareto
front, alpha trajectory, cumulative rewards, mean `w_t`, latency và paired
bootstrap so với fixed PARM. Best-of-N dùng evaluator để chọn response chỉ được
ghi là `scorer-guided reranking`, không phải independent evaluation.

Evaluation chính thức dùng Beaver reward/cost và normalization anchors từ
validation (không dùng DeBERTa/toxic-bert proxy):

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python eval/eval_multi.py \
  --method PARM=results/parm_static_v4_grid.json \
  --method CAP=results/dynacap_parm_joint_v4_grid.json \
  --scorer-backend beaver --pairing intersection --bootstrap 2000 \
  --output-dir results/eval_cap_parm_mato_v4_vs_parm
```
