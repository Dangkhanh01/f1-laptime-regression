# F1-06 — Huấn luyện và đánh giá bốn mô hình hồi quy tuyến tính

**Khánh điều phối Issue #5.** Mỗi thành viên chịu trách nhiệm một mô hình dự đoán
`LapTimeSec` (giây) trước khi vòng đua bắt đầu. Phạm vi là các vòng đua chính thức
đã lọc theo F1-03. Cả nhóm dùng chung dữ liệu F1-05 và một hàm chấm điểm. Bàn giao cả bốn
pipeline cho Danh để so sánh trực tiếp trên validation 2024 trong app. Khánh khóa mô hình
thắng rồi đánh giá một lần trên final test 2025. [Giao thức F1-03](../experiment-protocol.md) · [Cấu hình thực nghiệm](../../configs/experiment.json)

## Kết quả bàn giao cho Danh và Khang

Trên cùng 23.426 vòng validation 2024, MAE lần lượt là 3,43487 s (M1), 2,41256 s (M2),
2,26040 s (M3) và **2,24878 s (M4)**. M4 hơn M3 0,01162 s, vượt ngưỡng phá hòa
0,005 s. Commit `0f0bd3b` khóa **M4 Ridge, alpha = 10** đã fit trên train, run
`m4-a10-20261202T043843Z-6db65b4f`, trước lượt dự đoán final test duy nhất.
[Bảng điểm train và validation, run ID và model thắng](../../reports/models/comparison.csv) ·
[Config, hash, phiên bản và hệ số của run thắng](../../reports/models/M4/README.md)

Trên **21.782 vòng final test 2025**, M4 đạt **MAE 2,52570 s**, RMSE 3,30162 s,
MSE 10,90070 s² và R² 0,90343. Có **11.117 vòng (51,03755%)** lệch tối đa 2 s.
MAE tăng 0,27693 s so với validation. Vì vậy, khi dự đoán mùa mới, MAE validation
có thể đánh giá thấp sai số trung bình. Danh tra `row_id` để lấy thời gian thực tế
và dự đoán theo giây. Khang dùng các số toàn tập dưới đây cùng phần hệ số và sai số
theo chặng trong mục bàn giao của từng người.
[Dự đoán từng vòng](../../reports/models/M4/m4-a10-20261202T043843Z-6db65b4f/final_test_predictions.csv) ·
[Thống kê toàn tập và SHA-256 của CSV](../../reports/models/M4/m4-a10-20261202T043843Z-6db65b4f/final_test_summary.json)

Trên máy nhận, giải nén gói bốn pipeline vào gốc repo để giữ đường dẫn
`artifacts/<model>/<run_id>/pipeline.joblib`. Sau bước chuẩn bị dữ liệu ở mục 2, chạy
`uv run --locked python -m scripts.final_evaluation`. Lệnh đối chiếu hash, nạp bốn
pipeline để dự đoán vòng mẫu `2024_Bahrain_Grand_Prix_R_VER_2` và kiểm tra số liệu
2025 trực tiếp từ CSV đã bàn giao. Dự đoán mẫu lần lượt là 100,358603 s (M1),
100,574969 s (M2), 99,184878 s (M3) và 99,183262 s (M4). Lệnh kiểm tra dùng giá trị
đầy đủ trong metadata với sai lệch cho phép dưới 1e-9 s.

## 1. Mỗi người kiểm chứng một câu hỏi

| Người, mô hình | Thiết kế đã chốt | Câu hỏi khi đọc kết quả validation 2024 |
|---|---|---|
| **Khánh · M1** | OLS (`LinearRegression` có intercept) với `EventName`, `LapNumber` | Khi chỉ biết chặng và số vòng, dự đoán lệch trung bình bao nhiêu giây? Chặng nào có sai số lớn? |
| **Nguyên · M2** | OLS như M1, thêm `Compound`, `FreshTyre`, `Stint`, `TyreLife_start` | So với M1, thêm cả nhóm thông tin lốp và stint làm MAE thay đổi bao nhiêu? Mức thay đổi có đồng đều giữa các chặng? |
| **Khang · M3** | OLS như M2, thêm `Driver` và `Team` | So với M2, thông tin tay đua và đội giúp dự đoán thế nào? Đo riêng các vòng có tay đua hoặc đội chưa xuất hiện trong train và ghi số vòng của nhóm này. |
| **Danh · M4** | `Ridge` có intercept, dùng đúng các đầu vào của M3 | So với M3, thiết kế Ridge cho MAE và RMSE thế nào trên cùng các vòng? Ghi các giá trị `alpha` vào config trước khi thử, lưu kết quả validation của từng giá trị và lý do chọn. |

EDA ghi nhận `LapNumber` tương quan âm với lap time ở 42/43 phiên train, còn quan hệ giữa tuổi
lốp và lap time thay đổi theo phiên. Đây là căn cứ để đưa số vòng vào M1 và kiểm tra M2 theo
chặng. Chênh lệch M2–M1 đo đóng góp chung của bốn biến được thêm. M3–M4 so sánh hai pipeline
hoàn chỉnh vì F1-03 quy định cách mã hóa category khác nhau cho OLS và Ridge. [Kết quả EDA F1-04](../eda-findings.ipynb)

## 2. Bắt đầu từ dữ liệu bàn giao

Từ thư mục gốc repo, đồng bộ môi trường. Nếu máy chưa có dữ liệu trong `data/processed/`,
chạy bước chuẩn bị trước khi đối chiếu với [báo cáo chuẩn F1-05](../../reports/data-preparation/checks.json).

```sh
uv sync --locked
uv run python -m scripts.prepare_data
uv run python -m scripts.check_prepared_data --reference reports/data-preparation/checks.json --report tmp/f1-05-checks.json
```

Sau khi kiểm tra đạt, nạp train 2022–2023 (39.433 vòng) và validation 2024 (23.426 vòng).
Ví dụ lấy đầu vào của M1 bằng [hàm nạp chung](../../src/f1_lap_time/data_preparation.py).

```python
from f1_lap_time.data_preparation import load_prepared_data

train, metadata = load_prepared_data(split="train")
val, _ = load_prepared_data(split="validation")
features = ["EventName", "LapNumber"]
X_train, y_train = train[features], train["LapTimeSec"]
X_val, y_val = val[features], val["LapTimeSec"]
val_ids = val["row_id"]  # Gắn lại vào dự đoán để so sánh cùng vòng.
```

Mỗi config khai báo rõ các cột đầu vào thuộc `features.allowed_candidate_features`.
Với M2–M4, cột đọc từ dữ liệu là `TyreLife`. Giữ `row_id`, `split`, `Year`, `Session`,
`EventKey` và `IsAccurate` ở ngoài ma trận đặc trưng. Giữ nguyên các vòng có feature
thiếu hoặc được EDA đánh dấu ngoại lệ. Nếu kiểm tra dữ liệu chung thất bại, đối chiếu với
Nguyên/Danh, sửa tại F1-05 hoặc protocol và chạy lại các model bị ảnh hưởng.

## 3. Train độc lập, chấm điểm chung

**Khánh, Nguyên, Khang và Danh có thể bắt đầu song song ngay khi dữ liệu F1-05 trên máy
của mình đã đạt kiểm tra.** Mỗi người dùng bộ nạp ở mục 2, tự xây, fit và kiểm thử
pipeline từ đầu. Ví dụ, “M2 thêm thông tin lốp” nghĩa là Nguyên dùng các cột của M1
cùng các cột lốp trong dữ liệu F1-05. M2 có thể train ngay cả khi M1 chưa có artifact.
Đặt config từng model ở `configs/models/`, logic ở `src/f1_lap_time/` và lệnh train ở
`scripts/`. Mỗi người ghi lại lệnh tái tạo run của mình.

Mỗi người lưu dự đoán train và validation cùng `row_id`, `split`, `y_true` và `y_pred`,
rồi tự chấm CSV bằng lệnh chung ở mục 6.

1. **Biến đổi đầu vào.** Với M2–M4, kiểm tra các giá trị `TyreLife` quan sát được là
   số hữu hạn ≥ 1, rồi thay cột này bằng `TyreLife_start = TyreLife - 1` trong pipeline.
   Giữ NaN để điền ở bước sau. Giá trị sai kiểu, vô cực hoặc nhỏ hơn 1 phải báo lỗi.
2. **Tiền xử lý.** Loại cột toàn khuyết trên tập dùng để fit. Điền số bằng trung vị,
   chuẩn hóa biến số theo F1-03. Điền category thiếu bằng `UNKNOWN`, giữ nguyên nhãn đội
   và loại lốp. Dùng `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`,
   với `drop="first"` cho M1–M3 và `drop=None` cho M4. Dùng cùng cách xử lý các đầu vào
   chung để có thể đối chiếu từng cặp thiết kế.
3. **Fit và dự đoán.** Gói toàn bộ biến đổi và estimator vào một scikit-learn `Pipeline`.
   Gọi `fit(X_train, y_train)` rồi `predict` cho train và validation. Nếu dùng fold trong
   train, tách theo thời gian và fit lại cả pipeline trong từng fold. Tập 2025 dành riêng
   cho lần đánh giá cuối ở mục 5.
4. **Kiểm thử trong `tests/`.** Kiểm tra `TyreLife=1` thành 0 và giá trị thiếu được
   điền sau phép trừ. Thử category mới và cột toàn khuyết ở train nhưng có giá trị ở
   validation. Kiểm tra thống kê imputer/scaler chỉ dựa trên train và pipeline sau khi
   lưu, nạp lại cho cùng dự đoán trên cùng đầu vào.

**Khi validation có nhãn chưa gặp trong train.** Áp dụng cho từng cột phân loại mà model
sử dụng. Giữ nguyên nhãn quan sát được và gọi `predict` bằng pipeline đã fit trên train.
Chỉ dùng `UNKNOWN` để điền giá trị thiếu. Với nhãn mới, encoder tạo toàn số 0 trong
nhóm cột của riêng đặc trưng đó. Ở M1–M3, nhãn mới vì thế cho cùng dự đoán với nhãn
tham chiếu khi giữ cố định các đầu vào khác. Ở M4, đóng góp của nhóm cột đó bằng 0,
còn intercept và các đặc trưng khác vẫn tham gia dự đoán. Giữ cách mã hóa đã chốt
cho cả lượt chạy, kể cả khi một nhóm có sai số validation lớn.

## 4. Chấm validation và giải thích kết quả

- **Ghép theo vòng.** Lưu bảng dự đoán từng run gồm `row_id`, `split`, `y_true`,
  `y_pred`. Hàm chấm đối chiếu đúng tập ID theo F1-05, mỗi ID có đúng một dự đoán hữu hạn
  và target khớp theo ID. Nếu thiếu, trùng hoặc lệch dòng, sửa run rồi chấm lại.
- **Tổng hợp.** Mỗi dòng bảng điểm ghi `model`, `run_id`, `split`, số vòng,
  MAE (s), RMSE (s), MSE (s²), R². Tính trên toàn bộ vòng của từng tập train và
  validation. Khi so hai model, lấy MAE validation của model mới trừ MAE của đối chứng.
  Giá trị âm cho biết sai số tuyệt đối trung bình giảm bao nhiêu giây.
- **Tìm nơi model sai.** Trên validation, nhóm dự đoán theo chặng, ghi số vòng, MAE và
  sai số có dấu trung bình (`y_pred - y_true`, dương nghĩa là dự đoán vòng chậm hơn).
  Chọn một chặng để giải thích chênh lệch với đối chứng trên cùng các vòng. Điểm tổng
  được tính trực tiếp từ từng vòng để mỗi vòng có trọng số như nhau.
- **Kiểm tra sai số ở nhãn mới.** Đối chiếu từng cột phân loại với các nhãn quan sát
  được trên train. Nếu có nhãn mới, ghi số vòng, MAE và sai số có dấu trung bình của
  nhóm vòng liên quan. Khi so hai model trên nhóm đó, dùng cùng danh sách `row_id`.
  Nếu xét nhiều cột cùng lúc, mỗi vòng có nhãn mới ở ít nhất một cột chỉ tính một lần.
  Tất cả các vòng này vẫn có đủ trọng số trong bốn metric validation.
- **Đọc hệ số.** Xuất tên feature sau biến đổi cùng hệ số và intercept. Mỗi người chọn
  hai hoặc ba hệ số từ chính run của mình, giải thích dấu và đơn vị khi giữ các biến
  còn lại cố định. Với `StandardScaler`, hệ số số ứng với tăng một độ lệch chuẩn train.
  Với OLS, ghi category tham chiếu. Với Ridge, có thể lấy hiệu hai hệ số category để
  giải thích chênh lệch dự đoán. Khi `Driver` và `Team` đi cùng nhau, nêu giới hạn của
   việc tách riêng hai hệ số và tránh diễn giải chúng như tác động nhân quả. Tự kiểm
   chứng từng nhận xét với số liệu trước khi viết báo cáo.

## 5. Khóa model, đánh giá 2025 và bàn giao

1. **Mỗi người chốt đúng một phiên bản cho model mình phụ trách.** Có thể thử nhiều
   phiên bản trong phạm vi thiết kế ở mục 1. Gán mỗi lượt train một `run_id` riêng.
   Dùng quy tắc validation dưới đây để chọn một run, ghi lý do chọn và bàn giao đúng
   một pipeline đã fit. Ví dụ, dù Danh thử nhiều giá trị `alpha`, M4 chỉ có một
   `run_id` trong bảng so sánh cuối và một file `.joblib` cho demo.
2. **Khánh chọn model thắng trong bốn run đã chốt.** Chọn MAE thấp nhất. Trong nhóm cách MAE
   tốt nhất ≤ 0,005 giây, ưu tiên RMSE thấp nhất. Nếu RMSE cũng chênh ≤ 0,005 giây,
   ưu tiên mô hình đơn giản hơn, ít feature hơn. So bằng số chưa làm tròn, ghi lý do chọn
   và khóa `run_id`, config, pipeline đã fit trên train cùng siêu tham số.
3. **Chỉ đánh giá final test một lần.** Nạp `split="final_test"` (21.782 vòng mùa 2025)
   và gọi `predict` từ artifact đã khóa. Báo cáo đủ bốn metric và số vòng cho run đó.
   Lưu bảng dự đoán của lần chấm này cùng `run_id`, gồm `row_id`, `y_true`, `y_pred`
   tính bằng giây, mỗi vòng final test đúng một dòng. Từ cùng bảng, đếm số vòng có
   sai số tuyệt đối ≤ 2 giây trước khi làm tròn và tính tỷ lệ trên toàn tập. Khánh
   bàn giao bảng cùng các số tổng hợp cho Danh để app tra cứu mà không cần chấm lại.
   Nếu sai số cao hơn validation, ghi nhận mức chênh và giới hạn khi dự đoán mùa mới.
4. **Lưu vết các lần thử.** Trong khi huấn luyện, lưu pipeline `.joblib` và đầu ra chi tiết ở `artifacts/` local.
   Đưa config, lệnh tái tạo và các bảng/ảnh dùng trong báo cáo vào Git. Mỗi bảng/ảnh
   trong `reports/models/` dẫn về `run_id`. Metadata ghi đủ các trường của
   `evaluation.provenance_metadata`, gồm cả hash dữ liệu/split/config, Git commit và
   trạng thái working tree. [Danh sách trường bắt buộc](../../configs/experiment.json)
5. **Cho app và báo cáo.** Khánh, Nguyên, Khang và Danh mỗi người bàn giao cho Danh
   pipeline đã fit của mình, `run_id`, lệnh tái tạo, tên, kiểu và đơn vị của các cột đầu vào.
   Nhóm chọn cùng một `row_id` trên validation làm vòng mẫu. Mỗi người nạp lại pipeline,
   dự đoán vòng đó và ghi kết quả theo giây để Danh đối chiếu với app.
   Khánh gửi bảng MAE validation 2024 của bốn run bàn giao và đánh dấu run thắng.
   Khang nhận bảng so sánh validation, kết quả test của model đã khóa, bảng hệ số
   và nhận xét sai số của từng người. [F1-07 · App](F1-07-demo-app.md) · [F1-08 · Báo cáo](F1-08-report-outline.md)
6. **Dọn phiên bản thử trước khi kết thúc.** Sau khi Danh nạp đúng bốn run và đối
   chiếu dự đoán vòng mẫu, mỗi người xóa các binary của phiên bản cũ, bản sao và đầu
   ra tạm do mình tạo trong F1-06. Giữ config, metadata và bảng điểm của các lần thử
   để truy lại quyết định, cùng các đầu ra dùng trong báo cáo. Đối chiếu lần cuối:
   gói bàn giao có đúng bốn file model, mỗi mã M1–M4 đúng một file, và `run_id`
   của mỗi file khớp bảng điểm cùng hướng dẫn nạp cho F1-07.

**Hoàn tất F1-06 khi** một thành viên khác chạy lại được kết quả từ config đã lưu, cả bốn
model có đối chiếu trên cùng vòng validation, Danh tái tạo được bốn dự đoán trên vòng mẫu
và nhận đủ kết quả final test của run thắng ở mục 5. Chốt thiết kế và kết luận trong 2–3 gạch ở Issue #5. PR từng phần ghi `Refs #5`,
PR tổng hợp hoàn tất task ghi `Closes #5`.

## 6. Chạy M1 và chấm CSV của từng thành viên

Sau khi đối chiếu F1-05 ở mục 2, chạy từ gốc repo với [config M1](../../configs/models/m1.json).
Lệnh sinh `run_id` mới, in đường dẫn báo cáo và lưu pipeline cùng CSV dự đoán vào
`artifacts/M1/<run_id>/` trên máy chạy.

```sh
uv run python -m scripts.train_m1
```

Nguyên, Khang và Danh tự fit pipeline của mình trên train. Với `frames = [train, val]`,
`pipeline` đã fit và `features` là danh sách cột đầu vào gốc của model, có thể xuất cả hai tập
bằng đoạn dưới. Đổi thư mục và mã lượt chạy theo model thực tế.

```python
from pathlib import Path
import pandas as pd

out = Path("artifacts/M2/m2-001/predictions.csv")
out.parent.mkdir(parents=True, exist_ok=True)
tables = []
for frame in frames:
    table = frame[["row_id", "split", "LapTimeSec"]].rename(columns={"LapTimeSec": "y_true"})
    table["y_pred"] = pipeline.predict(frame[features])
    tables.append(table)
pd.concat(tables).to_csv(out, index=False)
```

Chấm CSV đã lưu ở bất kỳ thứ tự dòng nào. Dùng target trực tiếp từ bộ nạp F1-05 và giữ
đủ độ chính xác khi xuất. Lệnh đối chiếu ID, split, target và giá trị hữu hạn trước khi
tính điểm từng vòng. Bỏ `--output` để chỉ in điểm, hoặc truyền đường dẫn CSV mới để lưu.

```sh
uv run python -m scripts.score_predictions --model M2 --run-id m2-001 --predictions artifacts/M2/m2-001/predictions.csv --output reports/models/M2/m2-001/scores.csv
```

### Bàn giao M1 của Khánh

Khánh giữ run chuẩn `m1-20261128T100841Z-eeeb6586`. Đây là run M1 duy nhất, nên chưa
cần phá hòa theo RMSE. OLS có intercept, số vòng chuẩn hóa bằng `StandardScaler`, chặng
mã hóa với `drop="first"`. Khánh giữ cách xử lý chặng mới đã chốt để M2–M3 có cùng
mốc so sánh. Điểm dưới đây làm tròn để đọc.
[Bảng điểm gốc](../../reports/models/M1/m1-20261128T100841Z-eeeb6586/scores.csv) ·
[Metadata, hash và vòng mẫu](../../reports/models/M1/m1-20261128T100841Z-eeeb6586/metadata.json)

| Tập | Số vòng | MAE (s) | RMSE (s) | MSE (s²) | R² |
|---|---:|---:|---:|---:|---:|
| Train 2022–2023 | 39.433 | 2,128571 | 3,838956 | 14,737583 | 0,892070 |
| Validation 2024 | 23.426 | 3,434873 | 4,757563 | 22,634410 | 0,779230 |

- **Sai số theo chặng.** Trên 694 vòng có nhãn chặng mới, M1 dự đoán nhanh hơn thực
  tế trung bình 10,776 s. Trong nhóm chặng đã thấy ở train, chặng có MAE cao nhất
  gồm 1.109 vòng, với dự đoán chậm hơn thực tế trung bình 8,907 s.
  [Sai số của 24 chặng](../../reports/models/M1/m1-20261128T100841Z-eeeb6586/validation_by_event.csv)
- **Hệ số** cho thấy ở cùng chặng, tăng 18,108 vòng (một độ lệch chuẩn train) ứng với
  dự đoán giảm 0,952 s. Mỗi hệ số chặng cho biết dự đoán chênh bao nhiêu giây so với
  chặng tham chiếu ở cùng số vòng.
  [Hệ số và intercept](../../reports/models/M1/m1-20261128T100841Z-eeeb6586/coefficients.csv)

F1-07 truyền một `DataFrame` có `EventName` (chuỗi tên chặng) và `LapNumber`
(số nguyên hoặc thực, đơn vị vòng). Trường `validation_example` trong metadata chứa
`row_id` chung, đầu vào và dự đoán mẫu theo giây để đối chiếu trên máy demo.

```python
from pathlib import Path
import json
import joblib
import pandas as pd

run = Path("reports/models/M1/m1-20261128T100841Z-eeeb6586")
meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
model = joblib.load(meta["artifact_path"])
sample = meta["validation_example"]
lap = pd.DataFrame([sample["input"]])
assert abs(model.predict(lap)[0] - sample["y_pred_s"]) < 1e-9
```

### Bàn giao M2 của Nguyên

`m2-20261201T215820Z-f55a18c1` là run M2 dùng cho F1-07. Run này có kiểm tra tuổi lốp
trước khi chọn cột và tái tạo cả bốn metric train/validation của run cũ với sai lệch
tuyệt đối dưới `1e-12`. OLS có intercept và giữ sáu đầu vào đã chốt ở mục 1.
[Điểm train và validation](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/scores.csv) ·
[Metadata, hash và vòng mẫu](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/metadata.json)

**So sánh với M1.** Dùng CSV gốc của M1 `m1-20261128T100841Z-eeeb6586` và CSV của
run M2 ở trên. Sau khi đối chiếu hash và chấm độc lập, ghép 1:1 theo `row_id` trên
23.426 vòng validation. MAE giảm từ **3,435 s** xuống **2,413 s** (Δ M2 − M1 là
**−1,022 s**), giảm ở 16/24 chặng.

- **Singapore GP.** Trên cùng 1.109 vòng, cả hai model dự đoán chậm hơn thực tế.
  Sai số có dấu trung bình giảm từ +8,907 s xuống +5,656 s, và sai số tuyệt đối
  giảm trên cả 1.109 vòng. Kết quả đo chênh lệch của cả nhóm biến lốp và stint.
- **Chinese GP.** Đây là chặng mới duy nhất. Trên cùng 694 vòng, MAE tăng từ 10,776 s
  lên 10,813 s. M2 dự đoán nhanh hơn thực tế trung bình 10,813 s. OLS mã hóa chặng
  mới giống chặng tham chiếu Abu Dhabi GP. Validation có 0 vòng mang nhãn `Compound` mới.
  [Bảng ghép M2–M1 theo chặng](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/validation_vs_m1.csv) ·
  [Bảng nhãn mới](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/validation_unseen_categories.csv)

**Hệ số.** Khi giữ các đầu vào còn lại cố định, tăng `LapNumber` một độ lệch chuẩn
train (18,108 vòng) ứng với dự đoán giảm 0,542 s. Tăng `TyreLife_start` một độ lệch
chuẩn train (9,287 vòng lốp) ứng với dự đoán giảm 0,095 s. `SOFT` ứng với dự đoán
tăng 0,852 s so với `HARD`. Nhóm tham chiếu của `EventName` là Abu Dhabi GP. Các
chênh lệch này mô tả dự đoán của pipeline khi giữ các biến còn lại cố định.
[Hệ số và intercept](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/coefficients.csv) ·
[Thống kê scaler](../../reports/models/M2/m2-20261201T215820Z-f55a18c1/scaler_statistics.csv)

#### Nạp M2 cho F1-07

Truyền một `DataFrame` với các cột gốc sau. Dùng `None` hoặc `NaN` khi để trống giá trị.

| Cột | Kiểu | Ý nghĩa và đơn vị |
|---|---|---|
| `EventName` | Chuỗi | Tên chặng theo dữ liệu |
| `LapNumber` | Số nguyên hoặc thực | Số thứ tự vòng đua, từ 1 |
| `Compound` | Chuỗi | Nhãn loại lốp gốc, ví dụ `SOFT` |
| `FreshTyre` | Boolean | Cờ lốp mới ở đầu stint |
| `Stint` | Số nguyên hoặc thực | Số thứ tự stint, từ 1 |
| `TyreLife` | Số hữu hạn ≥ 1 hoặc giá trị khuyết | Số vòng của bộ lốp tính đến hết vòng hiện tại |

Ô tuổi lốp trên demo là số vòng đã chạy **trước** vòng dự đoán. Cộng 1 vào số vòng
người dùng nhập để tạo `TyreLife`. Ô trống truyền giá trị khuyết. Pipeline tự
chuyển sang `TyreLife_start` trước khi điền thiếu.

Đặt file `pipeline.joblib` từ gói bàn giao local vào đường dẫn `artifact_path` bên
dưới. Chạy đoạn sau từ gốc repo để xác minh SHA-256 trước khi nạp bằng `joblib` và
đối chiếu vòng mẫu `2024_Bahrain_Grand_Prix_R_VER_2` (**100,57496862931467 s**).

```python
from pathlib import Path
import json
import joblib
import pandas as pd
from f1_lap_time.protocol import sha256_file

report = Path("reports/models/M2/m2-20261201T215820Z-f55a18c1")
meta = json.loads((report / "metadata.json").read_text(encoding="utf-8"))
artifact = Path(meta["artifact_path"])
assert sha256_file(artifact) == meta["artifact_sha256"]
model = joblib.load(artifact)
sample = meta["validation_example"]
lap = pd.DataFrame([sample["input"]])
assert abs(model.predict(lap)[0] - sample["y_pred_s"]) < 1e-9
```

Sau khi kiểm tra F1-05 ở mục 2, chạy `uv run python -m scripts.train_m2` để tái
tạo. Lệnh in đường dẫn báo cáo mới và ghi file local vào `artifacts/M2/<run_id>/`.
Dùng metadata đi kèm để kiểm tra binary của lần tái tạo. Để tái tạo bảng ghép từ
hai CSV dự đoán local, chạy lệnh sau với metadata tương ứng của hai run. Có thể
chạy `uv run python -m scripts.train_m1` để tạo lại dự đoán M1 nếu cần.

```text
uv run python -m scripts.compare_m2_to_m1 --m1-metadata <m1-metadata.json> --m2-metadata <m2-metadata.json> --output tmp/validation_vs_m1.csv
```

### Bàn giao M3 của Khang

M3 dùng cùng pipeline OLS với M2 của Nguyên và thêm hai biến phân loại `Driver`, `Team`.
Để kiểm chứng trên code hiện tại, sau bước kiểm tra F1-05 ở mục 2, chạy
`uv run python -m scripts.train_m3`. Lệnh sinh run mới và in thư mục chứa kết quả.
Dùng tên thư mục đó cho `uv run python -m scripts.compare_m3 --run-id RUN_ID`.

Run bàn giao là [m3-20261201T051944Z-e3b0c430](../../reports/models/M3/m3-20261201T051944Z-e3b0c430/metadata.json).
[Bảng điểm](../../reports/models/M3/m3-20261201T051944Z-e3b0c430/scores.csv) ghi toàn bộ
bốn metric. Trên 23.426 vòng validation 2024, MAE giảm từ 2,412556 s (M2) xuống
2,260398 s (M3). Trên 5.222 vòng có nhãn tay đua hoặc đội mới, MAE tăng từ 2,099916 s
lên 2,159516 s. Trên 18.204 vòng có cả hai nhãn đã gặp, MAE giảm từ 2,502240 s xuống
2,289338 s. Nhãn đội giữ nguyên tên từ nguồn, nên một tên đội mới chỉ có nghĩa là
tên đó chưa xuất hiện trên train. [Đối chiếu theo vòng, nhóm và chặng](../../reports/models/M3/m3-20261201T051944Z-e3b0c430/comparison_with_m2.csv)

**Azerbaijan 2024.** Đây là chặng có MAE tăng nhiều nhất trong 24 chặng validation.
Trên cùng 881 vòng, MAE của M2 là 0,901 s và của M3 là 1,294 s, tăng 0,393 s.
Sai số có dấu trung bình (`y_pred - y_true`) lần lượt là −0,514 s và −1,110 s.
Cả hai dự đoán vòng nhanh hơn thực tế tính trung bình. Khi thêm tay đua và đội rồi fit
lại OLS, dự đoán trung bình tại chặng này giảm thêm 0,596 s, làm độ lệch theo hướng đó lớn hơn.

**Ba hệ số của M3.** Các so sánh dưới đây giữ cố định các đầu vào còn lại.
[Bảng hệ số](../../reports/models/M3/m3-20261201T051944Z-e3b0c430/coefficients.csv) ·
[Thống kê chuẩn hóa trên train](../../reports/models/M3/m3-20261201T051944Z-e3b0c430/scaler_statistics.csv)

- `FreshTyre` có hệ số −0,05147 s trên một độ lệch chuẩn train. Biến đổi từ 0 (lốp đã
  dùng ở đầu stint) sang 1 (lốp mới ở đầu stint) tương ứng dự đoán giảm
  0,05147 / 0,42092 ≈ 0,122 s.
- `Driver_VER` có hệ số −0,312 s so với mã tay đua tham chiếu `ALB` trong phương
  trình đã fit. `Team_Red Bull Racing` có hệ số −0,256 s so với đội tham chiếu
  `Alfa Romeo`. Trên vòng mẫu của VER, tổng hai số hạng là −0,567 s. Tay đua và đội
  thường đi cùng nhau, nên các hệ số riêng lẻ phụ thuộc vào cách mô hình phân bổ phần
  chênh lệch giữa hai biến. Chúng mô tả dự đoán của run này và chỉ hỗ trợ diễn giải
  trong phạm vi những tổ hợp quan sát được.

Lệnh đối chiếu tái tạo M2 từ config của run đã chốt `m2-20261201T215820Z-f55a18c1`,
kiểm tra metric, hệ số và thống kê scaler rồi ghép dự đoán theo `row_id`. SHA-256 của
CSV M2 tái tạo dùng trong bảng khớp metadata của run M2 này. Dự đoán validation cũng
khớp phép tính từ các hệ số M2 đã công bố, với chênh lệch tối đa 0 s trong lượt tạo bảng.

#### Khôi phục và nạp M3 cho F1-07

Nếu thiếu binary đã chốt, chạy từ gốc repo để tái tạo tại commit ghi trong metadata:

```sh
git worktree add --detach ../f1-m3-locked a9a49cffdd42e0e05e3f1aab4b786ad873e6597b
cd ../f1-m3-locked
uv sync --locked
uv run python -m scripts.prepare_data
uv run python -m scripts.check_prepared_data --reference reports/data-preparation/checks.json --report tmp/f1-05-checks.json
uv run python -m scripts.train_m3
```

Lấy tên thư mục kết quả làm run ID tái tạo. Từ `artifacts/M3/<run_id tái tạo>/` trong
worktree, lấy `pipeline.joblib` và `predictions.csv` và đặt vào
`artifacts/M3/m3-20261201T051944Z-e3b0c430/` ở repo chính. SHA-256 của cả hai file phải
khớp metadata run đã chốt. Giữ run ID của lượt kiểm chứng trên HEAD cho kết quả của
lượt đó vì binary sinh ở HEAD có thể có hash khác.
Sau khi khôi phục, dùng `uv run python -m scripts.compare_m3 --run-id m3-20261201T051944Z-e3b0c430`
từ gốc repo chính để tạo lại bảng đối chứng của run đã chốt.

Demo truyền một `DataFrame` có tám cột gốc. Bốn cột chuỗi là `EventName`, `Compound`, `Driver`, `Team`.
`LapNumber` là số thứ tự vòng, `Stint` là số thứ tự stint, `FreshTyre` là boolean chỉ
lốp mới ở đầu stint, và `TyreLife` là tuổi lốp tính tới cuối vòng (đơn vị vòng).
Nếu demo nhận số vòng đã chạy trước vòng dự đoán, cộng 1 để tạo `TyreLife`. Pipeline tự
trừ 1 và xử lý giá trị khuyết như M2.

Từ gốc repo chính, kiểm tra hash trước khi nạp và đối chiếu vòng mẫu chung
`2024_Bahrain_Grand_Prix_R_VER_2` (99,18487834154968 s):

```python
import json
from pathlib import Path

import joblib
import pandas as pd

from f1_lap_time.protocol import sha256_file

report = Path("reports/models/M3/m3-20261201T051944Z-e3b0c430")
meta = json.loads((report / "metadata.json").read_text(encoding="utf-8"))
artifact = Path(meta["artifact_path"])
assert sha256_file(artifact) == meta["artifact_sha256"]
assert sha256_file(artifact.with_name("predictions.csv")) == meta["predictions_sha256"]
model = joblib.load(artifact)
sample = meta["validation_example"]
assert abs(model.predict(pd.DataFrame([sample["input"]]))[0] - sample["y_pred_s"]) < 1e-9
```

### Bàn giao M4 của Danh

[Bàn giao M4](../../reports/models/M4/README.md) ghi run Ridge đã chốt, kết quả
sweep, bảng đối chiếu M3 trên cùng vòng, hệ số và hướng dẫn khôi phục artifact
để Danh kiểm tra vòng mẫu F1-07.
