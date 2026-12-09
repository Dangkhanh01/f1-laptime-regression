# Vòng mẫu và ảnh demo F1-07

[Cài đặt và chạy app demo](../../README.md#chạy-ứng-dụng-demo-streamlit-f1-07)

## Mùa 2025

Mở app và giữ vòng mặc định `2025_Bahrain_Grand_Prix_R_VER_2`. M4 dự đoán
**99,183 s**. Bấm **Xem đáp án** để thấy **98,403 s**, sai số **+0,780 s**.
Dự đoán chậm hơn thực tế.

Trên toàn tập sau lọc, MAE là **2,525704 s**. Có **11.117 / 21.782 vòng**
lệch tối đa 2 giây (**51,03755%**), tính trước khi làm tròn.
[Nguồn CSV](../models/M4/m4-a10-20261202T043843Z-6db65b4f/final_test_predictions.csv)
và [tổng hợp F1-06](../models/M4/m4-a10-20261202T043843Z-6db65b4f/final_test_summary.json).

![Màn hình 2025 sau khi mở đáp án](final-test-2025.png)

## Mùa 2024

Sang 2024, dùng vòng `2024_Bahrain_Grand_Prix_R_VER_2`. Bấm **Dự đoán**, rồi
**Xem đáp án** để thấy thời gian thực **96,296 s**. Chỉ đổi tay đua từ VER sang HAM
trong phần đầu vào, giữ nguyên cả đội Red Bull Racing. Khi app hiện **Vòng giả định**,
bấm **Dự đoán** lần nữa.

| Model | Dự đoán VER (s) | Dự đoán HAM (s) | HAM − VER (s) | MAE validation (s) |
| --- | ---: | ---: | ---: | ---: |
| M1 | 100,358602722594 | 100,358602722594 | 0 | 3,434873 |
| M2 | 100,574968629315 | 100,574968629315 | 0 | 2,412556 |
| M3 | 99,184878341550 | 99,500584081133 | +0,315705740 | 2,260398 |
| M4 thắng F1-06 | 99,183261901695 | 99,499305684773 | +0,316043783 | 2,248778 |

Cả bốn dự đoán VER khớp `validation_example.y_pred_s` trước khi làm tròn với sai lệch
đo được **0 s**. [Bảng so sánh F1-06](../models/comparison.csv).

![So sánh dự đoán 2024](streamlit-demo-results.png)

Khôi phục vòng thật và bấm **Dự đoán**. Ở biểu đồ mô hình, đường M1 nằm ngang.
Ở **Dữ liệu thực tế 2024**, chọn **Bahrain Grand Prix** và **SOFT**. Tuổi lốp đầu
vòng **4** có trung vị **98,020 s** từ **25 vòng**. Các nhóm vòng có thể khác tay
đua, đội và giai đoạn đua.

![Tooltip dự đoán của bốn mô hình](tyre-prediction-2024.png)

![Trung vị và số vòng quan sát ở Bahrain](tyre-observed-2024.png)

[Bố cục 375 px với tên chặng dài](mobile-2025.png) · [Kịch bản F1-09](../../docs/tasks/F1-09-demo-video.md)
