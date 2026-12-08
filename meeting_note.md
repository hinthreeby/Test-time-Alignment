# Meeting note — IEC2024SE10 — [2026-10-12]

## 0. Takeaway chính

Kết quả ban đầu cho thấy PGC-PARM có thể tốt hơn PARM, nhưng hiện chưa xác định và chứng minh rõ điểm yếu cụ thể của PARM mà phương pháp mới khắc phục.

## 1. Tổng hợp tuần trước

- Đề xuất kết hợp hai ý tưởng để cải thiện PARM:
  1. **Smooth Tchebycheff (STCH):** tạo thêm tín hiệu tối ưu hướng tới độ phủ Pareto tốt hơn linear scalarization của PARM ([Lin et al., ICML 2024](https://proceedings.mlr.press/v235/lin24y.html)).
  2. **Gradient surgery/projection:** loại bỏ phần gradient hiệu chỉnh xung đột với gradient PARM, lấy cảm hứng từ PCGrad ([Yu et al., NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)) và CAGrad ([Liu et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html)).
- Thử nghiệm PGC-PARM với `lambda = 0.25` so với PARM baseline: HV tăng **4.08%**, MIP tăng **1.15%** trên 500 prompt và 11 cặp preference.
- Đây mới là kết quả ban đầu của một cấu hình, chưa đủ chứng minh cải thiện ổn định.

## 2. Nội dung đã thảo luận

### 2.1 Hướng cải thiện PARM

- **Nhóm trình bày:** Dùng STCH để tạo hướng gradient bổ sung có khả năng cải thiện độ phủ Pareto, sau đó dùng phép chiếu gradient để bỏ phần hiệu chỉnh chống lại mục tiêu PARM gốc. Công thức PGC là adaptation của nhóm, không phải bản sao nguyên bản của PCGrad hay CAGrad. Thử nghiệm `lambda = 0.25` cho kết quả tốt hơn PARM baseline trên cả HV và MIP.
- **Góp ý của GVHD:** Cần xác định lại gap: PARM đang yếu ở đâu, vấn đề đó có thật hay không, và phương pháp mới trực tiếp khắc phục nó như thế nào. Không nên chỉ trình bày là ghép hai paper.

### 2.2 Gap đang được xem xét

- Nhóm đang xem xét liệu quá trình huấn luyện PARM có xuất hiện xung đột gradient giữa các mục tiêu hay không, và nếu có thì xung đột này ảnh hưởng thế nào đến kết quả theo từng preference.
- Giả thuyết: xung đột này có thể làm trade-off thiếu ổn định và đầu ra không bám sát preference mong muốn, đặc biệt tại các mức preference trung gian.
- Đây hiện là **giả thuyết nghiên cứu**, chưa phải hạn chế đã được chứng minh.

## 3. Quyết định đã chốt

- Tạm thời không xây dựng câu chuyện nghiên cứu theo hướng “kết hợp hai paper”.
- Tập trung kiểm chứng liệu PARM có thật sự gặp xung đột mục tiêu và PGC-PARM có trực tiếp giảm vấn đề này hay không.

## 4. Công việc báo cáo tuần tới

**Next Deliverable chính:**

1. Xác định và thu thập bằng chứng kiểm chứng gap của PARM.
2. Làm rõ vai trò của `lambda` và ảnh hưởng của tham số này đến hướng cập nhật so với PARM gốc.

## 5. Blocker & cần hỗ trợ

- **Blocker nghiên cứu:** Chưa có bằng chứng trực tiếp chứng minh gap của PARM; hiện mới có cải thiện trên metric.
- **Cần góp ý từ GVHD:** Gap về xung đột mục tiêu có đủ ý nghĩa để tiếp tục phát triển thành đóng góp chính hay không.