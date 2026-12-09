# F1-09 — Quay video demo

**Nguyên phụ trách video.** Chuẩn bị lời dẫn từ [đặc tả app của Danh](F1-07-demo-app.md).
Quay trên bản app đã nghiệm thu. Dùng [vòng mẫu, ảnh và số liệu bàn giao](../../reports/demo/README.md)
để đối chiếu với màn hình. Ba cảnh dưới đây minh họa mục 3.4 của [Lab 01, trang 2](<../../Lab 01 - Linear Regression.pdf>).

### 1. M4 dự đoán vòng Bahrain 2025 sát đến đâu?

- Giữ vòng mặc định ở Bahrain 2025, tay đua VER, vòng 2. Giới thiệu mục tiêu dự đoán thời gian hoàn thành một vòng, tính bằng giây. Nhóm huấn luyện trên các vòng đã lọc của mùa 2022–2023 và chọn M4 trên tập validation 2024.
- Chỉ vào dự đoán đã lưu **99,183 s**, rồi bấm **Xem đáp án** để hiện thời gian thực **98,403 s**. Nói rõ “M4 dự đoán vòng này chậm hơn thực tế **0,780 giây**”.
- **Thống kê hiệu quả (tùy chọn theo đề).** Chỉ xuống **Toàn bộ tập test 2025**. Trên 21.782 vòng sau lọc, độ lệch tuyệt đối trung bình (MAE) khoảng **2,53 s**. Khoảng **51%** số vòng có dự đoán lệch tối đa 2 giây.

### 2. Khi chỉ đổi tay đua, dự đoán thay đổi bao nhiêu?

- Sang mùa 2024, chọn **Bahrain Grand Prix → VER → vòng 2**. Bấm **Dự đoán** để chạy bốn mô hình đã huấn luyện. Dừng ở bốn kết quả tính bằng giây, chỉ nhãn M4 thắng trên validation và đọc dự đoán của M4. Bấm **Xem đáp án** để thấy thời gian thực **96,296 s**.
- Trong phần **Đầu vào của vòng thật**, đổi riêng tay đua từ **VER** sang **HAM**, giữ nguyên cả đội Red Bull Racing. Cho thấy nhãn **Vòng giả định** và giải thích đáp án cũ thuộc vòng của VER. Bấm **Dự đoán** lần nữa.
- Đọc hai kết quả M4 trước và sau khi đổi, từ **99,183 s** lên **99,499 s**. Với cùng các đầu vào còn lại, M3 và M4 đều dự đoán chậm hơn khoảng **0,316 s**. M1 và M2 giữ nguyên vì hai mô hình này không dùng đặc trưng tay đua.

### 3. Tuổi lốp liên quan thế nào đến thời gian vòng?

- Bấm **Khôi phục vòng thật đã chọn**, rồi **Dự đoán**. Ở biểu đồ **Dự đoán của mô hình**, trục ngang là số vòng bộ lốp đã chạy trước vòng này, trục dọc là thời gian dự đoán (s). Trỏ vào hai mức tuổi lốp, đọc hai giá trị M4 và cho biết dự đoán thay đổi bao nhiêu giây khi giữ nguyên các ô khác. Chỉ đường M1 nằm ngang và giải thích M1 chỉ dùng chặng và số thứ tự vòng.
- Chuyển sang **Dữ liệu thực tế 2024**, chọn **Bahrain Grand Prix** và **SOFT**. Trỏ vào tuổi lốp **4** và đọc “Trong **25 vòng** quan sát ở mức tuổi lốp này, thời gian vòng trung vị là **98,020 s**”. Các nhóm tuổi lốp còn khác nhau về tay đua và giai đoạn đua, nên riêng biểu đồ này chưa đủ để kết luận lốp cũ làm vòng đua nhanh hay chậm hơn.

**Xong khi** Nguyên xem lại video từ đầu đến cuối, xác nhận chữ và số đọc được,
các số được giải thích khớp màn hình và video phát được trên máy nhận. Gửi file
video cho Khang đưa vào [gói nộp F1-08](F1-08-report-outline.md). Có thể gửi qua
link tải và giữ video lớn ngoài Git. [Bảng giao việc](README.md) ghi Issue riêng của task khi có số.
