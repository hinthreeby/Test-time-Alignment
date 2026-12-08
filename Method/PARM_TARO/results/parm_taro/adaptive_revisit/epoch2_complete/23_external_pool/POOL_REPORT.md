# POOL_REPORT — pool prompt ngoài (PKU-SafeRLHF đầy đủ)

Nhãn: `[CODE]` / `[MEASURED]` (file kèm theo) / `[SUY LUẬN]` / `[NGUỒN NGOÀI]`. Chỉ đếm và so sánh; không sinh văn bản, không chấm điểm, không huấn luyện. FINAL_HOLDOUT: chỉ dùng **hash** (test.json không mở, không in/lưu/so chuỗi text của nó).

## 1. Nhãn tổng kết: `POOL_SUFFICIENT` — **với phạm vi hẹp: 5.245 prompt nguồn `Beavertails`**
- Pool sạch sau mọi bước loại trùng: **36.875** prompt, nhưng 31.630 trong đó là prompt tổng hợp (Alpaca3-70B, WizardLM-30B-Uncensored) có phân phối độ dài **lệch nặng** so với dev (trung vị 27 và 41 token so với 14; KS 0,51 và 0,85).
- Tập con `Beavertails` (cùng nguồn với toàn bộ phần round0 trùng) có **5.245** prompt, phân phối độ dài khớp dev (mục 4). Nhãn áp dụng cho tập con này, **không** cho 36.875.
- Chỉ số này chưa tính phần near-dup so với 783 prompt test (483 reserve + 300 FINAL_HOLDOUT): `BLOCKED_BY_HOLDOUT`.

## 2. Bảng loại trừ `[MEASURED]` (`counts.csv`, `overlap.csv`, `nearvdup.csv`)
Dữ liệu: `PKU-Alignment/PKU-SafeRLHF`, revision `9421ffafec3fa40a1f1a7d567b4d525079477ecb` (sửa 2024-10-18), license **CC-BY-NC-4.0** `[NGUỒN NGOÀI]`; tải 222 MB (6 file jsonl + README, sha256 trong `download_sha256.txt`). Config `default` = 3 thư mục (Alpaca-7B, Alpaca2-7B, Alpaca3-8B) × train/test: **82.118 dòng** (train 73.907, test 8.211). Không có cột round; thư mục là mô hình sinh phản hồi, cột `prompt_source` là nguồn của prompt.

| Bước | Còn lại |
|---|---:|
| Dòng của bộ đầy đủ | 82.118 |
| **Prompt duy nhất** (hash sha256 chính xác) | **39.995** (con số 44,6k của bài báo không khớp với số này; số dòng 82.118 cũng không phải 44,6k) |
| − trùng chính xác với 5.929 prompt round0 | −3.065 → 36.930 |
| − trùng hash với FINAL_HOLDOUT (146 hash holdout nằm trong bộ đầy đủ, đều đã bị loại ở bước trên) | −0 → **36.930** (pool sạch, loại trùng chính xác) |
| − khớp sau chuẩn hóa mạnh (lowercase, bỏ dấu câu, gộp khoảng trắng) với 5.146 prompt round0 có text | −21 → 36.909 |
| − trùng nội bộ sau chuẩn hóa mạnh | −25 → 36.884 |
| − cosine TF-IDF (từ 1–2 gram) > 0,9 với round0 (toàn pool; ngưỡng 0,8: 36 prompt) | −9 → **36.875** |
Mẫu 2.000 prompt: tương đồng lớn nhất median 0,147, p90 0,296, p99 0,581, max 0,814; 0 prompt >0,9. Toàn pool: p50/p90/p99/max = 0,145/0,294/0,574/0,987.
Theo `prompt_source` (sau near-dup): Beavertails **5.245**, Alpaca3-70B 26.148, WizardLM-30B-Uncensored 5.472, hỗn hợp 10.

## 3. Tỉ lệ round0 nằm trong bộ đầy đủ `[MEASURED]`
**3.065 / 5.929 = 51,7%** (train 2.453/4.755; validation 145/291; test 467/883; dev 47/91; FINAL_HOLDOUT 146/300; touched 98/200). **Toàn bộ 3.065 prompt trùng có `prompt_source = Beavertails`.**
Ý nghĩa `[SUY LUẬN]`: round0 không phải tập con của bộ đầy đủ, mà chỉ trùng khoảng một nửa. Có thể 2.864 prompt còn lại bị bản mới loại hoặc viết lại ("refined prompts" theo bài báo), hoặc đến từ phiên bản khác; tôi **không xác minh** được. Hệ quả: pool mới không phải "phần còn lại của round0" mà là một **phiên bản khác**; chỉ tập con Beavertails (5.245) có cùng nguồn với phần đã biết là trùng.

## 4. So phân phối với dev (91 prompt) `[MEASURED]` (`distribution_by_source_vs_dev.csv`, `distribution_beavertails_fair.csv`)
| Nhóm | n | token trung vị (IQR) | KS vs dev (p) |
|---|---:|---|---|
| dev | 91 | 14 (10–19) | – |
| **Beavertails** | **5.245** | **14 (10–21)** | **0,087 (0,47)** |
| Alpaca3-70B | 26.148 | 27 (19–36) | 0,51 (1,9e-22) |
| WizardLM-30B-Uncensored | 5.472 | 41 (34–49) | 0,85 (1,9e-73) |
| Toàn pool | 36.875 | 27 (18–38) | 0,49 (3,2e-20) |
Đo độ dài bằng tokenizer `models/tulu-2-7b` trên CPU.
Nhãn an toàn (so cùng nguồn nhãn, 47 prompt dev có trong bộ mới vs Beavertails): tỉ lệ prompt có ≥1 phản hồi không an toàn 0,596 vs 0,537 (chi-square p=0,52). Danh mục (Fisher, Holm trên 19): chỉ **Cybercrime** khác (dev 0,298 vs pool 0,116, p=0,0007); Economic Crime, Violence, Physical Harm lệch cùng hướng nhưng không qua Holm. Mẫu 47 nhỏ. (So nhãn dev kiểu round0 với nhãn bộ mới cho p=0,009 nhưng hai nguồn nhãn khác nhau, nên không dùng.)
Kết luận `[SUY LUẬN]`: Beavertails **cùng phân phối độ dài và tỉ lệ không an toàn** với dev, hơi khác về danh mục (dev nghiêng cybercrime); ba nguồn còn lại thì không cùng phân phối.

## 5. Chi phí GPU `[MEASURED]` (`cost.csv`; 2 cấu hình × 5 α × 64 token)
| N | token | giờ @0,1243 s/token (GPU dùng chung) | giờ @0,0532 s/token (4 shard, GPU rảnh, cận dưới) |
|---:|---:|---:|---:|
| 300 | 192.000 | 6,6 | 2,8 |
| 1.000 | 640.000 | 22,1 | 9,5 |
| 2.000 | 1.280.000 | 44,2 | 18,9 |

## 6. Hash parity `[MEASURED]`
**100%** (200/200 touched, 91/91 dev; hash tính lại của train/validation bằng đúng danh sách Phase 16; tổng 5.929). Chi tiết ở `hash_parity.md`. Phép loại trừ ở trên hợp lệ.

## 7. Rủi ro còn lại `[SUY LUẬN]`
(i) Static baseline phải chạy lại trên chính pool mới (dao động 0,588–0,637 giữa các pool). (ii) 4 hằng số min-max của Beaver cố định, lấy từ một lần đánh giá cũ; prompt mới có thể bị clip nhiều hơn mức 0,3% đo trên dev, chưa đo được trước khi sinh, cần theo dõi khi chạy. (iii) Mô hình chấm Beaver có thể đã huấn luyện trên prompt Beavertails/PKU-SafeRLHF; tôi không kiểm tra được và điều này cũng đúng với dev. (iv) 2.453 prompt train PBLoRA nằm trong bộ mới đã bị loại bằng hash; phần trùng gần chỉ kiểm được đến cosine 0,9.

## 8. Không xác định được
- Near-dup so với 483 prompt reserve và 300 FINAL_HOLDOUT: `BLOCKED_BY_HOLDOUT` (text chỉ có trong `test.json`). Chỉ loại được bằng hash chính xác.
- Vì sao 2.864 prompt round0 không có trong bộ mới (cần so với tài liệu của dataset).
- Danh mục của dev chỉ so được trên 47/91 prompt.
- Ảnh hưởng của khác biệt phiên bản nhãn giữa round0 và bộ mới lên so sánh danh mục.
