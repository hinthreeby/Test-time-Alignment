# THRESHOLDS.md — đóng băng trước khi chạy Nhiệm vụ 1

## Chỉ số quyết định
Tỉ lệ **state actionable** mà nhóm token được chọn (token_id của ứng viên ở argmax Q trong số các đại diện nhóm) **khác nhau** giữa `infer_form` và `train_form` của feature `symmetric_kl`.
- State actionable = có ≥ 2 nhóm token khác nhau trong 11 ứng viên w (khái niệm `actionable` của Phase 19; độc lập với dạng feature vì nhóm chỉ phụ thuộc phân phối).
- Báo cáo cả mẫu số "mọi state".
- Checkpoint chính cho nhãn: `R0_FULL_F4` (checkpoint đúng fold và đúng seed của mỗi state, như Phase 19). Giá trị gộp 3 seed (mỗi cặp state×seed là một quan sát) quyết định nhãn bằng **ước lượng điểm**; CI bootstrap theo prompt (5.000 lần, seed 20260101) chỉ để báo cáo, và nếu CI cắt một ngưỡng thì ghi rõ.
- `R6_ACTION_ONLY` chỉ để đối chiếu, không tham gia gán nhãn.

## Nhãn (chỉ ba nhãn này)
- `< 5%`      → `SKEW_COSMETIC`
- `5% – 20%`  → `SKEW_MODERATE`
- `> 20%`     → `SKEW_MATERIAL`
(biên: đúng 5% hoặc 20% thuộc nhãn giữa)

## Mẫu
Mẫu chính = toàn bộ 1.350 state của Phase 19 (`19_guidance_decision_diagnostic/internal/full_decision_states.jsonl`, vị trí token 16, 90 prompt × 5 α × 3 seed). Mẫu phụ để tách theo vị trí = state lấy từ prefix của log Phase 18 (R0_FULL_F4, k=FULL), chỉ dùng cho bảng theo vị trí, không tham gia nhãn.

## Điều kiện hợp lệ (parity), kiểm trước khi tin kết quả
Vì log gốc không lưu vector feature, parity được kiểm ở mức Q và quyết định bằng cách tái tạo `infer_form` rồi so với log Phase 19 (`predicted_q_keep`, `predicted_q_apply`, `candidate_token_ids`, `apply_index`, `chosen_index`):
- `candidate_token_ids` và `apply_index` và `chosen_index` trùng ở ≥ 99% state;
- median |ΔQ_keep| < 1e-4 và max < 1e-3 trên các state trùng.
Nếu không đạt: dừng và báo, không diễn giải số `train_form`.
(Kiểm tra feature < 1e-5 như prompt yêu cầu: `NOT_AVAILABLE` vì không có vector gốc được lưu; thay bằng parity Q ở trên và kiểm tra tính tất định chạy lặp.)

## Định nghĩa hai dạng feature
- `infer_form` (hiện trạng): `symmetric_kl = 0.5*(KL(Base||PARM)+KL(PARM||Base))` (`feature_extraction.compute_prompt_features`).
- `train_form` (bản sửa): `symmetric_kl = KL(Base||static)+KL(PARM||static)`, static = `log_softmax(0.5*logp_Base+0.5*logp_PARM)`, tính bằng đúng `core.distribution_statistics(...)['kl_w_to_static']` như `controlled_diagnostics._cached_feature`.
- Mọi feature khác giữ nguyên (monkeypatch chỉ khóa `symmetric_kl`).

## Không làm
Không huấn luyện lại, không chạy end-to-end, không đánh giá lại, dù nhãn là gì.
