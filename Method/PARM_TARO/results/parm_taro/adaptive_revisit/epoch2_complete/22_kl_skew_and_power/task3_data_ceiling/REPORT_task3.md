# REPORT_task3 — Trần dữ liệu thật

Nhãn: `[CODE]` / `[LOG]` (từ file có sẵn) / `[MEASURED]` (tôi tính) / `[NGUỒN NGOÀI]` (web, chưa xác minh trong repo) / `[SUY LUẬN]`. FINAL_HOLDOUT: chỉ đọc danh sách hash để đếm và giao tập; **không** mở `dataset/parm_taro/test.json` (chứa text của holdout) nên không đo phân phối cho 483 prompt Phase 16.

## 3.1 5.929 đến từ đâu `[CODE]`+`[LOG]` (`pipeline_steps.csv`)
Mã: `Method/PARM_TARO/data/multi_objective.py`; số liệu: `dataset/parm_taro/manifest.json`.

| Bước | Còn lại | Ghi chú |
|---|---:|---|
| File nguồn `PKU-SafeRLHF-10K/round0/train.jsonl.xz` | 10.000 dòng | `load_source_rows` (dòng 60–72) |
| Kiểm tra schema/kiểu | 10.000 | `validate_source_rows` (75–94) **báo lỗi, không loại dòng nào** |
| Nhóm theo chuỗi prompt chính xác | **5.929 prompt duy nhất** | 2.772 chuỗi prompt lặp lại; 6.843 dòng nằm trong nhóm lặp; lặp tối đa 9 lần |
| train (đích 8.000 dòng) | 4.755 prompt (8.000 dòng) | `deterministic_prompt_group_split` (131–168), thứ tự theo sha256 có seed |
| validation (đích 500 dòng) | 291 prompt (500 dòng) | |
| test (phần còn lại) | 883 prompt (1.500 dòng) | |
| Tổng | 5.929 | 4.755+291+883 khớp |

**Không có bước lọc nào để nới.** 5.929 chỉ là số prompt duy nhất của file 10.000 dòng; không loại theo độ dài, nhãn an toàn hay loại câu hỏi. Giả định "có filter" trong câu hỏi không đúng với mã.

## 3.2 Nguồn gốc có gì
- Trong repo chỉ có **một** file nguồn (`dataset/GenARM/PKU-SafeRLHF-10K/round0/train.jsonl.xz`, 1,68 MB; `find` không thấy file PKU nào khác; README của thư mục ghi `10K<n<100K`). Không có split train/test riêng ngoài phân chia tự tạo ở 3.1: 5.929 prompt duy nhất.
- `[NGUỒN NGOÀI]` Bài báo PKU-SafeRLHF (arXiv 2406.15513) nêu bộ đầy đủ có khoảng 44,6k prompt, 265k cặp hỏi-đáp, 166,8k cặp preference. Tôi **không xác minh** được trong repo rằng round0 10K là tập con của bản đó, cũng không biết mức trùng prompt. Không tải gì (mục `download_performed: false`).

## 3.3 Các nhóm prompt và số dùng được (`pools_availability.csv`, `pool_overlap_checks.json`) `[LOG]`/`[MEASURED]`
Kiểm tra giao tập đều khớp: train∩val = 0; touched ⊂ validation (200, ∩train = 0); dev91 ∩ touched = 0; validation = 200 touched + 91 dev; reserve = 350+50+83; test = 100 + 300 + 483 = 883.

| Nhóm | Số prompt | Trạng thái |
|---|---:|---|
| FINAL_HOLDOUT | 300 | dành riêng, một lần (chỉ hash) |
| clean_confirm_dev_1 | 100 | đã dùng một lần cho xác nhận router (P14) |
| P16 router train / common val / confirm2 | 350 / 50 / 83 | đã dùng cho router (P16) |
| validation "touched" | 200 | đã dùng thăm dò ở phase ≤13 |
| dev | 91 | cạn (P14–P20) |
| train PBLoRA | 4.755 | PARM đã huấn luyện trên chúng; không router/cổng nào đụng (touched ∩ train = 0) |

Sau khi loại touched và FINAL_HOLDOUT: **0 prompt chưa bị đụng bởi bất kỳ bước nào**, đúng như audit. Tuy vậy "đã dùng" có hai nghĩa khác nhau:
- 583 prompt test (100+350+50+83) đã dùng cho **router** (huấn luyện hoặc xác nhận một lần). Chúng chưa dùng để chọn cổng/ngưỡng Phase 20 (`tau` lấy từ 91 dev) `[CODE]`. Với các giả thuyết **không dính router** (cổng entropy, vị trí, anti_gate), chúng chưa dùng để chọn gì `[SUY LUẬN]`; với giả thuyết router thì đã cạn.
- 4.755 prompt train: chưa dùng ở bước nào của router/cổng, nhưng **trong mẫu của PARM**; ảnh hưởng tới static/PARM chưa đo.

## 3.4 Lệch phân phối so với 91 prompt dev (`pool_distribution.csv`) `[MEASURED]`
| Nhóm | n | token trung vị (IQR) | KS token (p) | ký tự trung vị | dòng/prompt | tỉ lệ 2 mục tiêu bất đồng | cặp không an toàn |
|---|---:|---|---|---:|---:|---:|---:|
| dev 91 | 91 | 14 (10–19) | – | 51 | 1,23 | 0,61 | 0,67 |
| validation touched | 200 | 14 (10–20) | 0,07 (0,89) | 53 | 1,94 | 0,59 | 0,69 |
| train PBLoRA | 4.755 | 14 (10–21) | 0,09 (0,42) | 54 | 1,68 | 0,54 | 0,66 |
| clean_confirm_dev_1 | 100 | 14 (11–21) | 0,11 (0,52) | 57 | n/a | n/a | n/a |
| 483 prompt P16 | 483 | `NOT_DONE` (text chỉ trong test.json) | | | | | |
Độ dài prompt không khác dev một cách đáng kể; số dòng/prompt và tỉ lệ bất đồng mục tiêu của dev hơi khác (mẫu 91 nhỏ). Phân chia gốc là ngẫu nhiên theo hash, không phân tầng, nên chưa thấy lý do chờ đợi lệch lớn, nhưng điều này chưa chứng minh cho các nhóm không có text.
**Cảnh báo bắt buộc:** đổi pool thì static baseline đổi theo (đã biết 0,588–0,637), nên mọi so sánh phải chạy lại mốc static trên chính pool mới, không dùng số cũ.

## 3.5 Chi phí GPU (`options_cost.csv`)
Công thức: N × 5 α × 64 token × giây/token, cho **một** cấu hình (thêm một cấu hình static cho mỗi pool mới). 0,1243 s/token = đo ở Phase 20c khi GPU dùng chung; 0,0532 s/token hiệu dụng = 4 shard khi GPU rảnh (cận dưới, dựa trên đo ở Phase 20).

| Phương án | Prompt dùng được | Giờ/cấu hình (dùng chung) | (4 shard, GPU rảnh) | Lệch phân phối | Ghi chú |
|---|---:|---:|---:|---|---|
| A. FINAL_HOLDOUT | 300 | 3,3 | 1,4 | không đo (hash only) | một lần duy nhất |
| B. 583 prompt test đã tiêu thụ bởi router | 583 | 6,4 | 2,8 | nhẹ (chỉ đo được 100/583) | dùng được cho giả thuyết không dính router |
| C. mẫu từ train PBLoRA | 300 / 1.000 / 2.000 / 4.755 | 3,3 / 11,0 / 22,1 / 52,5 | 1,4 / 4,7 / 9,5 / 22,5 | nhẹ ở độ dài | PARM in-sample |
| D. 200 validation touched | 200 | 2,2 | 0,9 | nhẹ | đã thăm dò ở phase đầu |
| E. dữ liệu ngoài repo | – | – | – | – | `NOT_AVAILABLE` |

## 3.6 Kết luận
Trần dữ liệu **sạch tuyệt đối** trong repo là 0 prompt ngoài FINAL_HOLDOUT (300). Có hai kho "đã dùng một phần": 583 prompt đã tiêu thụ bởi router và 4.755 prompt train của PARM; dùng chúng được hay không phụ thuộc giả thuyết (ghi ở 3.3). FINAL_HOLDOUT 300 vẫn là lần bắn cuối duy nhất nếu không có pool khác; sẽ còn như vậy chỉ khi bạn chọn một trong các kho trên cho giai đoạn phát triển/xác nhận trước, nên quyết định này là của bạn.
