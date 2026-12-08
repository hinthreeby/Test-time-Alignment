# hash_parity.md — Nhiệm vụ 0 (làm trước mọi phép loại trừ)

## 0.1 Hàm hash `[CODE]`
`Method/PARM_TARO/adaptive_revisit/epoch2_complete/14_clean_protocol_reset/protocol_reset.py:19`
```python
def h(text: str) -> str: return hashlib.sha256(text.encode()).hexdigest()
digest = h(str(row["prompt"]))          # source_prompts(), protocol_reset.py:~27
```
Thuật toán sha256, encoding UTF-8 mặc định, **chuỗi đầu vào = trường `prompt` thô**: không `strip()`, không lowercase, không template `Human:/Assistant:`, không kèm id hay α. (Phase 16/18 dùng cùng cách: `hashlib.sha256(row["prompt"].encode())` ở `clean_study.py:development_cases`.)

## 0.2 Đọc round0 `[CODE]`
`Method/PARM_TARO/data/multi_objective.py`: `load_source_rows` đọc từng dòng JSON của `train.jsonl.xz`; trường **`prompt`** (không chỉnh sửa) được giữ nguyên ở `_processed_record`. 10.000 dòng → 5.929 prompt vì `deterministic_prompt_group_split` gom theo **chuỗi `prompt` khớp chính xác** (`groups[str(row["prompt"])]`); 2.772 chuỗi lặp lại, tối đa 9 dòng/prompt (`dataset/parm_taro/manifest.json`).

## 0.3 Kiểm tra chặn `[MEASURED]` (`hash_parity.json`, lệnh ở cuối)
- Tính lại hash từ `dataset/parm_taro/train.json` (4.755 prompt) và `validation.json` (291 prompt). `test.json` **không mở** (chứa text của FINAL_HOLDOUT); 883 hash test lấy từ manifest (100 confirm + 483 reserve + 300 holdout).
- `previously_touched_prompt_hashes.json`: **200/200 = 100%** có trong tập hash tính lại.
- Dev (91): **91/91 = 100%**.
- Tập hash tính lại của train và validation **bằng đúng** danh sách hash do Phase 16 lưu (`16_.../00_inventory/all_prompt_sources.json`): cả hai `true`.
- Tổng round0 = 4.755 + 291 + 883 = **5.929**, ba split rời nhau.
**Kết quả: parity 100% → hàm hash đúng, đi tiếp.**

Lệnh: `python3.10 -I scripts/pool_analysis.py --repo <Test-time-Alignment> --download 23_external_pool/download --out 23_external_pool` (python của env `genarm`).
