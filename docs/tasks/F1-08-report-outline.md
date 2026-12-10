# F1-08 — Báo cáo và hoàn thiện gói nộp

**Phụ trách:** Khang tổng hợp, cả nhóm viết phần mình thực hiện; Khánh điều phối nộp bài.
**Issue:** #7.
**Backlog:** bắt đầu sau EDA và khi có định hướng model, không ưu tiên trước F1-04.
Đề cương, viết báo cáo và hoàn thiện gói nộp đều nằm trong Issue này.

## Làm ở file nào

| File/vị trí | Cần làm khi task bắt đầu |
|---|---|
| `Lab 01 - Linear Regression.pdf` | Đã có; đối chiếu yêu cầu báo cáo và sản phẩm nộp |
| `docs/data-inventory.md`, `docs/experiment-protocol.md`, `docs/eda-findings.ipynb` | Đọc kết quả chuyên môn đã có, không viết lại từ suy đoán |
| `reports/eda/`, `reports/models/`, `reports/demo/` | Lấy bảng/ảnh có nguồn và kết quả thật |
| Word/Google Docs chung | Bản nội dung chính; trao đổi quyền truy cập trực tiếp |
| `reports/final-report.pdf` | Bản PDF cuối cùng |
| `README.md`, `requirements.txt` | Hoàn thiện hướng dẫn chạy và dependency để bàn giao |
| `Group [Group-ID].zip` | Gói nộp cuối khi có Group-ID thật; không commit ZIP/video lớn |

## Dàn ý báo cáo PDF

Đề khuyến nghị **10–20 trang**. Khang có thể dùng bảy phần sau để chia việc trong
bản Word/Google Docs chung. [Lab 01, mục 3 và 4](<../../Lab 01 - Linear Regression.pdf>)

| Phần | Nội dung đưa vào báo cáo |
|---|---|
| **1. Bài toán và động lực** | Nêu vì sao nhóm muốn ước lượng thời gian vòng *trước khi vòng bắt đầu*. Xác định một mẫu là một vòng đua, đầu ra là `LapTimeSec` (giây). Giới thiệu các đầu vào người dùng biết tại thời điểm dự đoán. |
| **2. Dữ liệu và tiền xử lý** | Ghi nguồn, mùa giải, bộ lọc vòng và số vòng còn lại ở từng tập. Giải thích cách tính tuổi lốp đầu vòng và cách pipeline xử lý giá trị thiếu. Chọn một hình từ [EDA trên tập train](../eda-findings.ipynb), ghi đơn vị và nêu quan sát đã giúp nhóm chọn đặc trưng. |
| **3. Thiết kế bốn mô hình** | Cho biết mỗi bước kiểm tra điều gì. M1 dùng chặng và số vòng, M2 thêm lốp và stint, M3 thêm tay đua và đội, M4 dùng Ridge với cùng đầu vào như M3. Giải thích lựa chọn biến, chuẩn hóa, mã hóa và cách chọn `alpha` theo [thiết kế F1-06](F1-06-models-evaluation.md). |
| **4. Đánh giá và diễn giải** | Nêu rõ pipeline chỉ fit trên train 2022–2023. Dùng [bảng điểm M1–M4](../../reports/models/comparison.csv) để so MAE, RMSE (s), MSE (s²) và R² trên cùng các vòng validation 2024. Giải thích mức cải thiện qua từng thiết kế và diễn giải hệ số tiêu biểu khi giữ các biến còn lại cố định. Trình bày riêng kết quả final test 2025 của M4 đã khóa, gồm MAE, số vòng và tỷ lệ lệch tối đa 2 giây. |
| **5. Ứng dụng demo** | Mô tả ngắn giao diện Streamlit bằng ví dụ và hình có chú thích theo hướng dẫn bên dưới. |
| **6. Kết luận và giới hạn** | Trả lời mục tiêu ban đầu bằng kết quả đã đo. Chẳng hạn, so MAE 2024 với MAE 2025 của M4 để cho biết dự đoán lệch bao nhiêu giây khi sang mùa mới. Nêu phạm vi vòng mà kết luận áp dụng. |
| **7. Tài liệu tham khảo** | Trích dẫn bộ dữ liệu Mendeley (tác giả, phiên bản, DOI) và mọi tài liệu thực sự dùng. Với bảng và hình của nhóm, ghi tập dữ liệu, nguồn file hoặc run để người đọc tra lại. |

**Minh họa phần ứng dụng.** Dùng [ảnh, vòng mẫu và số liệu bàn giao](../../reports/demo/README.md)
để người đọc hiểu được app ngay cả khi chưa xem video.

- **Đầu vào → mô hình → kết quả.** Với vòng 2 Bahrain 2024, người dùng đổi riêng tay đua VER sang HAM rồi bấm **Dự đoán**. App chuyển các ô đầu vào thành một hàng dữ liệu và gọi các pipeline đã huấn luyện. Bốn kết quả hiện cạnh nhau theo giây. M4 tăng từ **99,183 s** lên **99,499 s**. Nhãn **Vòng giả định** giải thích vì sao app ẩn đáp án gốc. Với vòng thật năm 2025, app tra dự đoán M4 đã lưu và cho mở thời gian thực để so sánh.
- **Biểu đồ tuổi lốp.** Ghi rõ trục ngang là số vòng bộ lốp đã chạy trước vòng đang xét. Ở góc nhìn dự đoán, trục dọc là thời gian mô hình dự đoán (s) khi giữ các đầu vào khác cố định. Ở góc nhìn dữ liệu thực tế 2024, mỗi điểm là trung vị thời gian của các vòng cùng chặng, loại lốp và tuổi lốp. Nêu số vòng của điểm minh họa và lưu ý các vòng đó có thể khác tay đua hoặc giai đoạn đua.
- **Thống kê trên giao diện là tùy chọn theo mục 3.4.** Nếu dùng ảnh màn hình 2025, chú thích MAE và tỷ lệ lệch tối đa 2 giây là số liệu của toàn tập test sau lọc. Sai số sau khi bấm **Xem đáp án** chỉ thuộc vòng đang chọn.

## Cách làm

1. Cả nhóm chia phần viết theo dàn ý trên.
2. Mỗi người viết phần mình đã làm và dẫn tới dữ liệu, run, bảng hoặc ảnh đã dùng. Danh
   cung cấp ảnh và mô tả [app F1-07](F1-07-demo-app.md). Khang tổng hợp và trao đổi
   với người phụ trách nếu còn thiếu căn cứ cho một nhận xét.
3. Sửa nội dung qua trao đổi trực tiếp; không cần bảng người duyệt từng mục, lịch báo cáo
   hoặc comment Issue xác nhận mỗi bước. Chưa có kết quả thì để trống phần đó.
4. Xuất PDF và kiểm tra ZIP có dữ liệu hoặc link, mã nguồn hoặc link GitHub,
   `requirements.txt`, video demo và báo cáo PDF có mục tài liệu tham khảo.
   Nếu dùng link ngoài cho dữ liệu lớn, link phải công khai ít nhất hai năm.
   Mã nguồn và báo cáo vẫn phải nộp trên Moodle theo mục 4 của đề.
5. Mở thử gói, chạy lại hướng dẫn và kiểm tra link; thống nhất đại diện nộp trước **11/12/2026**.
   Khang nhận file [video F1-09](F1-09-demo-video.md) từ Nguyên, đưa vào ZIP và mở thử từ gói nộp.

## Quy tắc viết và giải thích số liệu

- **Mọi phân tích hệ số (coefficients) và nhận xét dữ liệu phải dựa hoàn toàn trên kết quả
  chạy thực tế của mô hình.** Dẫn tới đúng run, bảng hệ số/metrics hoặc biểu đồ làm căn cứ;
  không viết kết luận theo kỳ vọng, kiến thức suy đoán hoặc lời AI khi output chưa chứng minh.
- Thành viên viết báo cáo phải hiểu và tự giải thích được từng con số mình sử dụng:
  dấu/đơn vị hệ số, tác động của scaling/encoding, ý nghĩa metric và tập train/validation/test
  tương ứng. Nếu chưa rõ, trao đổi trực tiếp với người làm model trước khi đưa vào báo cáo.
- **Không copy nguyên văn lời giải thích tự động từ AI.** Tự đối chiếu từng nhận định với
  kết quả thật và viết lại bằng hiểu biết của mình. Nhận định chưa có căn cứ thì bỏ hoặc
  chờ kiểm chứng, không trình bày như kết luận của nhóm.

Issue #7 lưu 2–3 gạch chốt cách chia phần hoặc quyết định nộp bài quan trọng.
**Xong khi:** báo cáo phản ánh công việc thật, người viết giải thích được hệ số và số liệu
đã dùng, đủ yêu cầu Lab, gói nộp truy cập/chạy được.
PR hoàn tất task ghi `Closes #7`; phần nộp ngoài Git được kiểm tra xong trước khi kết thúc task.
