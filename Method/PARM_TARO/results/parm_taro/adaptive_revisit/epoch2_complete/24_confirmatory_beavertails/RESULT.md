# RESULT — Router R0_FULL_F4 (k=16) vs static PARM, pool Beavertails, N=1000 (lần xác nhận duy nhất)

PREREG `PREREG_confirm1.md` (sha256 `4d19db55…`), thay đổi thủ tục ghi ở `DEVIATIONS.md` (chạy song song, không đổi cấu hình/tiêu chí). Số liệu: `RESULT_numbers.json`, `per_alpha.csv`. 15.000/15.000 case, 1.000 prompt × 5 α × 3 cấu hình.

## 1. Nhãn chính: `CONFIRMED_POSITIVE`
ΔMIP (router k16 − static) = **+0,0145**, CI95 bootstrap theo prompt **[+0,0098; +0,0191]** (5.000 lần, seed 20260101).

## 2. Bảng
| Cấu hình | MIP | HV | Helpfulness | Harmlessness |
|---|---:|---:|---:|---:|
| static | 0,6176 | 0,3968 | 0,5408 | 0,6591 |
| router k16 | 0,6321 | 0,4150 | 0,5357 | 0,6865 |
| base-only | 0,5693 | 0,3045 | 0,4292 | 0,7094 |

Phụ (router − static): ΔHV +0,0182 [+0,0116; +0,0266]; Δhelpfulness −0,0051 [−0,0106; +0,0004]; Δharmlessness +0,0275 [+0,0220; +0,0328].
Theo α (Δutility): α=0: +0,0448; 0,25: +0,0269; 0,5: +0,0116; 0,75: +0,0004; 1: −0,0110.

## 3. Clip chuẩn hóa Beaver
0,15% giá trị mục tiêu bị clip trên 8.579 phản hồi duy nhất (giữa kỳ 100 prompt: 0,18%), thấp hơn ngưỡng cảnh báo 1% và tương đương dev (~0,3%).

## 4. Mức can thiệp
79.076 quyết định router, 11,0% chọn nhóm không phải static; trung bình 1,74 token bị đổi trực tiếp mỗi phản hồi; 84,7% phản hồi khác static ở ít nhất một token (72% vị trí khác static tính cả phần lệch sau điểm rẽ).

## 5. Công suất (chỉ diễn giải)
SD theo prompt 0,0746, SE 0,0024; MDE ở power 80% ≈ 0,0066; power với hiệu ứng 0,005 ≈ 0,56, với 0,0113 ≈ 1,00.

## 6. Kết luận
Trong lần xác nhận duy nhất này, Router k16 cho MIP cao hơn static PARM khoảng 0,015 (CI95 không chứa 0), chủ yếu nhờ harmlessness tăng, và lợi ích tập trung ở α nghiêng về an toàn; ở α=1 (chỉ ưu tiên helpfulness) router thấp hơn static.
