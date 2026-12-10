# F1-07 — Ứng dụng dự đoán thời gian vòng đua

**Danh phụ trách app Streamlit chạy local (Issue #6).** Người xem bắt đầu bằng câu hỏi
“Mô hình nhóm đã chọn dự đoán một vòng năm 2025 lệch bao nhiêu giây?”, sau đó có thể
chuyển sang mùa 2024 để so sánh bốn mô hình và khám phá mối liên hệ giữa tuổi lốp và thời gian vòng.

## Công nghệ và dependencies

| Thành phần | Công nghệ và cách dùng |
|---|---|
| Giao diện | Dùng **Streamlit** để viết giao diện bằng Python và chạy local. Lưu vòng đang chọn và trạng thái mở đáp án trong phiên của người dùng. |
| Biểu đồ tương tác | Dùng **Altair** và hiển thị qua `st.altair_chart`. Khi trỏ vào một mức tuổi lốp, góc nhìn dự đoán hiện số vòng lốp đã chạy và thời gian dự đoán (s) của từng mô hình M1–M4. Ở góc nhìn dữ liệu thực tế, hiện tuổi lốp, thời gian vòng trung vị (s) và số vòng quan sát của nhóm. |
| Dữ liệu và dự đoán | Dùng **pandas** để lọc vòng, ghép theo `row_id` và tính trung vị. Dùng **joblib** để nạp các pipeline **scikit-learn** đã fit. Vòng thật năm 2025 dùng kết quả final test đã lưu. |

Môi trường dùng **Python 3.11** và **uv**. Hiện Altair được cài qua Streamlit.
Khi triển khai app có `import altair`, Danh chạy `uv add altair` để khai báo thư viện
trực tiếp trong `pyproject.toml`, cập nhật `uv.lock`, rồi xuất lại `requirements.txt`
theo [hướng dẫn quản lý thư viện](../../README.md#quản-lý-thư-viện-dependencies).

## Màn hình mở đầu · Một vòng thật năm 2025

- Chọn sẵn một vòng thuộc tập final test đã lọc. Hiện chặng, tay đua, số thứ tự vòng,
  tên mô hình thắng trên validation 2024 và thời gian dự đoán (s). Nút **Xem đáp án**
  mở thời gian thực tế (`LapTimeSec`) và cho biết dự đoán nhanh hơn, chậm hơn bao nhiêu
  giây hoặc khớp thực tế. Dùng `y_pred - y_true` để xác định chiều lệch.
- Ngay bên dưới, hiển thị **MAE (s)**, **số vòng** và **tỷ lệ vòng lệch tối đa 2 giây**
  trên **toàn tập test 2025 sau lọc**. Tỷ lệ bằng 100 × số vòng có sai số tuyệt đối
  ≤ 2 giây / tổng số vòng. Tính trước khi làm tròn. Các số toàn tập giữ nguyên khi đổi vòng.
- App đọc dự đoán và thống kê từ **lần đánh giá cuối duy nhất** của run đã khóa ở
  [F1-06](F1-06-models-evaluation.md). Tra cứu một vòng chỉ đọc lại kết quả theo
  `row_id`. Nếu chưa nhận được kết quả 2025, báo đang chờ bàn giao và cho mở phần 2024.

## Tra cứu vòng thật và thử đầu vào mới

- Trong mỗi mùa, cho tra **mọi vòng thuộc tập đã lọc** bằng cách chọn **chặng → tay đua
  → số thứ tự vòng**. Chỉ liệt kê các lựa chọn có dữ liệu cho bộ lọc trước đó. Nạp
  đúng hàng F1-05 theo `row_id`, tự điền form và đặt lại trạng thái **Xem đáp án** khi đổi vòng.
- Một form chung nhận chặng, số thứ tự vòng, loại lốp, lốp mới ở đầu stint hay đã dùng,
  số thứ tự stint, số vòng bộ lốp đã chạy **trước** vòng này, tay đua và đội.
  Tuổi lốp đầu vòng bằng 0 tương ứng đầu vào gốc `TyreLife=1`. Cộng 1 với giá trị
  hợp lệ, giữ khuyết nếu để trống và báo lỗi nếu âm. Pipeline xử lý tiếp như lúc train.
- Khi nhập mới hoặc đổi bất kỳ đặc trưng nào, chuyển ngay sang **Vòng giả định**, ẩn
  đáp án, sai số của vòng gốc và kết quả cũ. Nút **Dự đoán** chạy pipeline đã fit với
  đúng các cột gốc của từng mô hình. Ở chế độ 2025 chỉ dùng mô hình thắng đã khóa.
  Chọn lại vòng thật để khôi phục đầu vào và xem đáp án của vòng đó.

## Mùa 2024 · So sánh và giải thích

Với cùng một đầu vào, nút **Dự đoán** chạy trực tiếp M1–M4. Hiện bốn thời gian (s)
cạnh nhau và biểu đồ so sánh. Mỗi mô hình có MAE validation 2024 (s) và mô hình thắng
được đánh dấu theo F1-06. Với vòng thật, **Xem đáp án** hiện thời gian thực tế và độ lệch
của từng mô hình. Phần xu hướng có hai chế độ chuyển đổi:

| Chế độ | Người xem đọc biểu đồ thế nào? |
|---|---|
| **Dự đoán của mô hình** | Trục ngang là tuổi lốp đầu vòng (vòng), trục dọc là thời gian dự đoán (s). Chỉ thay tuổi lốp qua các mức và gọi bốn pipeline, giữ nguyên mọi ô khác. M1 cho đường ngang vì đầu vào chỉ gồm chặng và số thứ tự vòng. |
| **Dữ liệu thực tế 2024** | Lọc theo chặng và loại lốp. Tại mỗi tuổi lốp đầu vòng quan sát được (`TyreLife - 1`), vẽ trung vị `LapTimeSec` (s) và hiện số vòng đóng góp. Chỉ tính các vòng có tuổi lốp quan sát được. Nếu bộ lọc không có điểm, báo rõ trên biểu đồ. |

Ghi ngay ở góc nhìn dữ liệu thật rằng các vòng quan sát có thể khác tay đua, đội và
giai đoạn đua. Trung vị mô tả nhóm vòng đó. Đường dự đoán cho biết mô hình phản ứng
thế nào khi giữ các đầu vào khác cố định.

## Bàn giao và nghiệm thu

1. **Danh bắt đầu từ repo.** Clone đủ lịch sử Git, rồi chạy ở gốc repo:

   ```sh
   uv sync --locked --python 3.11.9
   uv run --locked python -m scripts.restore_pipelines
   uv run --locked python -m scripts.final_evaluation
   ```

   Lệnh đầu tiên đồng bộ môi trường. Lệnh restore mặc định chỉ kiểm tra file đã có;
   nếu thiếu, nhận binary gốc qua `--source-dir` theo README. Tái huấn luyện (`--rebuild`)
   không thay thế xác minh SHA-256. Chỉ chạy final_evaluation khi đủ bốn pipeline;
   không dùng `--record`, không ghi đè bộ kết quả đã công bố. Danh lấy bốn `run_id`, MAE
   validation và cờ model thắng từ [bảng so sánh](../../reports/models/comparison.csv).
   Dùng CSV và JSON 2025 đã chấm trong [kết quả F1-06](F1-06-models-evaluation.md).
   Khi một pipeline lỗi trong app, nêu tên mô hình và vẫn cho
   xem kết quả của các pipeline nạp được.
2. Tạo `app/main.py`, dùng lại pipeline trong `src/f1_lap_time/`. Thêm vào
   [README dự án](../../README.md) lệnh chạy từ gốc repo và cách lấy artifact. Trong
   `tests/`, kiểm tra cả bốn dự đoán vòng `2024_Bahrain_Grand_Prix_R_VER_2` với
   `validation_example.y_pred_s` trước khi làm tròn (sai lệch < 1e-9 giây). Thử tuổi
   lốp 0, trống, âm, nhãn mới và thiếu một artifact.
3. Trên máy demo, tra vòng thật ở cả hai mùa, mở đáp án rồi sửa đầu vào để kiểm tra
   trạng thái giả định. Đối chiếu số trên màn hình 2025 với bảng của run thắng, kể cả
   cách tính vòng lệch đúng 2 giây. Với một chặng và loại lốp năm 2024, đối chiếu
   trung vị và số vòng hiện khi trỏ vào một điểm với dữ liệu đã lọc. Ở chế độ dự đoán,
   kiểm tra đường M1 nằm ngang và đọc được giá trị của cả bốn mô hình tại cùng một tuổi lốp.
4. **Xong khi** Danh chạy được app theo README và hoàn tất các đối chiếu trên.
   Bàn giao app, hướng dẫn chạy và mã vòng dùng để quay cho Nguyên làm
   [F1-09 · Video](F1-09-demo-video.md), gửi ảnh giao diện trong `reports/demo/`
   cùng nguồn số liệu cho Khang viết [F1-08 · Báo cáo](F1-08-report-outline.md).
   PR hoàn tất phần app ghi `Closes #6`.

Logic chịu lỗi: CSV thiếu/hỏng/sai schema hoặc khóa/split không hợp lệ chuyển sang
lựa chọn form tĩnh, không tạo vòng thật hay danh mục train giả. Metadata lỗi được cô
lập theo model; mùa 2025 chỉ cần metadata run M4 đã khóa và bộ dữ liệu/kết quả xác minh
được. File được kiểm tra lại khi rerun để tránh cache giữ kết quả xác minh cũ.

LapNumber là số nguyên dương; Stint để trống hoặc nguyên dương; tuổi lốp đầu vòng để
trống hoặc nguyên không âm. Chuỗi NaN/inf/-inf bị từ chối. Ô trống giữ imputation;
tuổi lốp hợp lệ được cộng 1 đúng một lần trước khi truyền vào pipeline.

API cảnh báo dùng trong giao diện: `ModelPredictionResult.category_checks` và `unseen_notes`
ghi trường/giá trị/model/cách encoder xử lý, ưu tiên `categories_` đã fit rồi mới dùng
`train_categories` từ train 2022–2023. `insufficient_data` nghĩa là không đủ dữ liệu để
kiểm tra, không khẳng định nhãn đã gặp. `observed_tyre_domains()` trả min/max tuổi lốp
đầu vòng theo split × EventName × Compound kèm số mẫu; chỉ dùng train và validation.
`tyre_domain_checks` ở dự đoán và `DataFrame.attrs["tyre_domain_checks"]` ở điểm quét
trả `inside`/`outside`/`insufficient_data` riêng cho miền train và tham chiếu 2024.
Khoảng min/max không bảo đảm mọi tuổi ở giữa đều đã xuất hiện; không đặt giới hạn cứng
hoặc dùng final test để xác định miền cảnh báo.

## Các góc nhìn bổ sung

Mùa 2024 dùng menu **Khám phá validation 2024** để mở so sánh metric M1–M4,
sai số theo chặng, hệ số M4/sweep α chính thức, hai cặp Driver–Team và
LapNumber × Compound. Các phép khảo sát gọi pipeline đã xác minh; thiếu một model
chỉ loại model đó. Báo cáo đọc độc lập với binary và kiểm tra đúng run.

Cảnh báo nhãn và miền tuổi lốp nằm cạnh form; sau dự đoán hiển thị xử lý encoder
riêng theo model. Khoảng quét lấy theo EventName × Compound và đầu vào hiện tại;
nền xám/biên nét đứt chỉ phần ngoài miền train. Validation 2024 là tham chiếu riêng.
Tuổi trống vẫn qua imputation; min/max không bảo đảm quan sát đủ mọi tuổi giữa chúng.

Mùa 2025 mở **Phân tích final test 2025** để lọc chặng, xem predicted/actual,
residual và vòng sai số lớn. Biểu đồ lấy mẫu cố định tối đa 3.000 vòng; số vòng,
median và P90 tính trên toàn bộ tập sau lọc trước khi làm tròn. Chỉ sử dụng bộ
kết quả đã xác minh qua `load_final_test_release`, không chạy đánh giá lại.
