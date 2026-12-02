# Bàn giao M4 — Ridge Regression (Danh · F1-06 · Refs #5)

Run chốt **`m4-a10-20261202T043843Z-6db65b4f`** dùng Ridge có intercept,
`alpha=10` và 69 đặc trưng sau biến đổi. Run được tạo từ commit sạch
`355d8676325f5f5b4b5d3a8e41cf136f34894bfc`.
[Config M4](../../../configs/models/m4.json) · [Metadata và hash](m4-a10-20261202T043843Z-6db65b4f/metadata.json)

## Chọn alpha và chấm điểm

Chạy `uv run python -m scripts.train_m4` trong worktree riêng để tái tạo sweep
trên dải alpha đã khai báo trong config. `alpha=10` có MAE validation thấp nhất.
`alpha=100` đứng thứ hai, cao hơn 0,014466 s, vượt ngưỡng phá hòa 0,005 s.
[Bảng sweep](alpha_sweep.csv) · [Quyết định chọn run](selection_summary.json)

| Tập | Số vòng | MAE (s) | RMSE (s) | MSE (s²) | R² |
|---|---:|---:|---:|---:|---:|
| Train 2022–2023 | 39.433 | 1,381068 | 2,647787 | 7,010775 | 0,948657 |
| Validation 2024 | 23.426 | 2,248778 | 3,309777 | 10,954624 | 0,893151 |

Chấm lại bằng `uv run python -m scripts.score_predictions --model M4 --run-id m4-a10-20261202T043843Z-6db65b4f --predictions artifacts/M4/m4-a10-20261202T043843Z-6db65b4f/predictions.csv`.
[Bảng điểm gốc](m4-a10-20261202T043843Z-6db65b4f/scores.csv)

Các run ngày 29/11/2026 được lưu để truy vết thử nghiệm. Run chốt phía trên
là phiên bản dùng cho đối chiếu và F1-07. Final Test 2025 dành cho model thắng đã khóa.

## So sánh M3 và M4 trên cùng vòng

`uv run python -m scripts.compare_m4 --run-id m4-a10-20261202T043843Z-6db65b4f` kiểm tra
SHA-256 hai CSV dự đoán và bản phát hành F1-05, chấm lại rồi ghép validation
theo `row_id`. Nếu thiếu CSV của M3 chốt
`m3-20261201T051944Z-e3b0c430`, dùng hướng dẫn khôi phục M3 trong F1-06.
[Kết quả toàn tập và 24 chặng](m4-a10-20261202T043843Z-6db65b4f/comparison_with_m3.csv) · [Hướng dẫn M3](../../../docs/tasks/F1-06-models-evaluation.md#khôi-phục-và-nạp-m3-cho-f1-07)

| Nhóm | Số vòng | MAE M3 (s) | MAE M4 (s) | Δ MAE (s) | RMSE M3 (s) | RMSE M4 (s) | Δ RMSE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn validation | 23.426 | 2,260398 | 2,248778 | −0,011620 | 3,314649 | 3,309777 | −0,004872 |
| Chinese Grand Prix | 694 | 11,174482 | 11,318866 | +0,144384 | 11,208628 | 11,352215 | +0,143588 |

Chinese Grand Prix là chặng mới và có MAE cao nhất của M4. Cả hai pipeline
dự đoán nhanh hơn thực tế trên 694 vòng. Sai số có dấu trung bình lần lượt là
−11,174482 s và −11,318866 s. Tên chặng mới cho một nhóm one-hot toàn 0 trong cả
hai thiết kế. Với OLS, nhóm toàn 0 trùng mã của chặng tham chiếu. Với Ridge,
nhóm toàn 0 có đóng góp bằng 0 và dự đoán tiếp tục dùng intercept cùng các biến khác.
Delta trong bảng đo chênh lệch của hai pipeline đã fit, gồm estimator và cách mã hóa.
[Bảng theo chặng](m4-a10-20261202T043843Z-6db65b4f/validation_by_event.csv)

Theo nhãn mới, M4 có 694 vòng ở chặng mới, 558 vòng có tay đua mới,
4.664 vòng có tên đội mới và không có loại lốp mới. Sau khi khử trùng theo
vòng, còn 5.829 vòng có ít nhất một nhãn mới, với MAE 3,067790 s và sai số
có dấu trung bình −0,815680 s.
[Bảng theo cột](m4-a10-20261202T043843Z-6db65b4f/validation_unseen_categories.csv) · [Chi tiết theo nhãn](m4-a10-20261202T043843Z-6db65b4f/validation_unseen_category_details.csv)

## Diễn giải hệ số

- Intercept là 95,622262 s. Giữ các đầu vào khác cố định, tăng một độ lệch
  chuẩn train của `LapNumber` (18,108409 vòng) ứng với dự đoán giảm 0,457890 s.
  Dấu âm cùng chiều với xu hướng quan sát trong EDA.
- Tăng một độ lệch chuẩn train của `Stint` (1,001231 stint) ứng với dự đoán
  giảm 0,289787 s khi giữ các đầu vào khác cố định.
- Giữ các đầu vào khác cố định, đổi `MEDIUM` sang `WET` ứng với dự đoán tăng
  16,757323 s, bằng hiệu hai hệ số category. `Driver` và `Team` thường đi
  cùng nhau trên train, nên các hệ số riêng phản ánh cách Ridge phân bổ
  phần chênh lệch giữa hai biến, trong phạm vi tổ hợp quan sát được.

[Bảng hệ số](m4-a10-20261202T043843Z-6db65b4f/coefficients.csv) · [Thống kê scaler](m4-a10-20261202T043843Z-6db65b4f/scaler_statistics.csv)

## Artifact và vòng mẫu F1-07

Demo truyền một `DataFrame` với `EventName`, `Compound`, `Driver` và `Team`
dạng chuỗi. `LapNumber` và `Stint` là số thứ tự vòng và stint.
`FreshTyre` là boolean và `TyreLife` là số vòng lốp tính đến cuối vòng.
Nếu form nhận tuổi lốp đầu vòng, cộng 1 để tạo `TyreLife`. Pipeline kiểm tra
tuổi lốp hợp lệ, trừ 1, rồi xử lý giá trị khuyết như lúc train.

Artifact local nằm tại `artifacts/M4/m4-a10-20261202T043843Z-6db65b4f/pipeline.joblib`.
Để khôi phục, chạy các lệnh sau trong worktree tách tại commit huấn luyện.

```sh
git worktree add --detach ../f1-m4-locked 355d8676325f5f5b4b5d3a8e41cf136f34894bfc
cd ../f1-m4-locked
uv sync --locked --python 3.11.9
uv run python -m scripts.prepare_data
uv run python -m scripts.check_prepared_data --reference reports/data-preparation/checks.json --report tmp/f1-05-checks.json
uv run python -m scripts.train_m4 --alpha 10
```

Lệnh tạo run ID mới. Lần tái tạo độc lập trên Windows với CPython 3.11.9
cho SHA-256 trùng cả `pipeline.joblib` và `predictions.csv`. Kiểm tra hai hash
với metadata trước khi đặt file tái tạo vào thư mục của run chốt.
Từ gốc repo, nạp lại pipeline và kiểm tra vòng mẫu chung
`2024_Bahrain_Grand_Prix_R_VER_2`, dự đoán **99,18326190169492 s**.

```python
import json
from pathlib import Path

import joblib
import pandas as pd

from f1_lap_time.protocol import sha256_file

report = Path("reports/models/M4/m4-a10-20261202T043843Z-6db65b4f")
meta = json.loads((report / "metadata.json").read_text(encoding="utf-8"))
artifact = Path(meta["artifact_path"])
assert sha256_file(artifact) == meta["artifact_sha256"]
assert sha256_file(artifact.with_name("predictions.csv")) == meta["predictions_sha256"]
sample = meta["validation_example"]
lap = pd.DataFrame([sample["input"]])
assert abs(joblib.load(artifact).predict(lap)[0] - sample["y_pred_s"]) < 1e-9
```

Danh dùng vòng mẫu này để nghiệm thu phần so sánh 2024 trong [F1-07 · App](../../../docs/tasks/F1-07-demo-app.md).
