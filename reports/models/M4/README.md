# Bàn giao M4 — Ridge Regression (Danh · F1-06 · Refs #5)

- **Run chốt:** `m4-a10-20261129T080212Z-7f7f8463` (`alpha = 10.0`, `fit_intercept = True`, `69` feature sau biến đổi).
- **Lệnh tái tạo toàn bộ dải alpha và chọn run:** `uv run python -m scripts.train_m4`
- **Lệnh tái tạo đúng alpha đã chọn:** `uv run python -m scripts.train_m4 --alpha 10`
- **Config:** [configs/models/m4.json](../../../configs/models/m4.json)
- **Artifact local bàn giao cho F1-07 (ngoài Git):** `artifacts/M4/m4-a10-20261129T080212Z-7f7f8463/pipeline.joblib`
- **Bảng điểm & metadata gốc:** [scores.csv](m4-a10-20261129T080212Z-7f7f8463/scores.csv) · [metadata.json](m4-a10-20261129T080212Z-7f7f8463/metadata.json)

## 1. Kết quả thử alpha trên Validation 2024

Dải `alpha` dương tăng theo bậc độ lớn `[0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]` được khai báo trước trong `configs/models/m4.json`. Chấm điểm bằng `scripts.score_predictions` trên toàn bộ `39.433` vòng train và `23.426` vòng validation. Bảng đầy đủ: [alpha_sweep.csv](alpha_sweep.csv) · [selection_summary.json](selection_summary.json).

| `alpha` | `run_id` | Val MAE (s) | Val RMSE (s) | Val MSE (s²) | Val R² | Chênh MAE vs tốt nhất (s) | Chọn |
|---:|---|---:|---:|---:|---:|---:|:---:|
| `0.001` | `m4-a0p001-20261129T080210Z-e9caa82f` | 2,279580 | 3,341577 | 11,166140 | 0,891088 | +0,030802 | |
| `0.01` | `m4-a0p01-20261129T080210Z-2d4d7811` | 2,279533 | 3,341525 | 11,165791 | 0,891092 | +0,030755 | |
| `0.1` | `m4-a0p1-20261129T080211Z-d2418326` | 2,279064 | 3,341007 | 11,162328 | 0,891126 | +0,030286 | |
| `1.0` | `m4-a1-20261129T080211Z-c403280d` | 2,274700 | 3,336254 | 11,130591 | 0,891435 | +0,025922 | |
| **`10.0`** | **`m4-a10-20261129T080212Z-7f7f8463`** | **2,248778** | **3,309777** | **10,954624** | **0,893151** | **0,000000** | **Có** |
| `100.0` | `m4-a100-20261129T080212Z-79e219e3` | 2,263244 | 3,267266 | 10,675025 | 0,895879 | +0,014466 | |
| `1000.0` | `m4-a1000-20261129T080213Z-73a0537d` | 3,851043 | 4,674149 | 21,847671 | 0,786904 | +1,602265 | |
| `10000.0` | `m4-a10000-20261129T080213Z-c696783e` | 7,272207 | 8,523339 | 72,647301 | 0,291417 | +5,023429 | |

**Lý do chọn:** Dùng giá trị chưa làm tròn, `alpha = 10.0` đạt MAE validation thấp nhất (`2,248778 s`), thấp hơn ứng viên thứ nhì (`alpha = 100.0`, `2,263244 s`) đúng `0,014466 s` (`> 0,005 s`), nên không phải kích hoạt bước phá hòa theo RMSE.

### Điểm Train và Validation của run đã chốt (`m4-a10-20261129T080212Z-7f7f8463`)

| Tập | Số vòng | MAE (s) | RMSE (s) | MSE (s²) | R² |
|---|---:|---:|---:|---:|---:|
| Train 2022–2023 | 39.433 | 1,381068 | 2,647787 | 7,010775 | 0,948657 |
| Validation 2024 | 23.426 | 2,248778 | 3,309777 | 10,954624 | 0,893151 |

## 2. Phân tích sai số Validation và nhãn mới

- **Theo chặng ([validation_by_event.csv](m4-a10-20261129T080212Z-7f7f8463/validation_by_event.csv)):**
  - `Chinese Grand Prix` có MAE cao nhất trên validation (`11,318866 s` trên `694` vòng). Sai số có dấu trung bình `y_pred - y_true = -11,318866 s` cho thấy M4 dự đoán thời gian vòng ngắn hơn thực tế trung bình `11,318866 s`. Tên chặng này chưa xuất hiện trong train 2022–2023, nên các cột one-hot của `EventName` đều bằng 0 khi dự đoán các vòng ở chặng này.
  - Trong các chặng đã gặp ở train, MAE cao nhất là `Singapore Grand Prix` (`1.109` vòng, MAE = `5,399411 s`, sai số có dấu trung bình = `+5,398029 s`) và `São Paulo Grand Prix` (`943` vòng, MAE = `5,054494 s`, sai số có dấu trung bình = `+4,214816 s`); MAE thấp nhất là `Dutch Grand Prix` (`1.354` vòng, MAE = `0,735870 s`, sai số có dấu trung bình = `-0,096483 s`).
- **Theo nhãn phân loại mới ([validation_unseen_categories.csv](m4-a10-20261129T080212Z-7f7f8463/validation_unseen_categories.csv) · [chi tiết](m4-a10-20261129T080212Z-7f7f8463/validation_unseen_category_details.csv)):**
  - `EventName` (`Chinese Grand Prix`): `694` vòng, MAE = `11,318866 s`, mean error = `-11,318866 s`.
  - `Compound`: `0` vòng có nhãn mới.
  - `Driver` (`BEA`, `COL`, `DOO`): `558` vòng (`BEA`: 150, `COL`: 356, `DOO`: 52), MAE = `2,749482 s`, mean error = `+2,037245 s`.
  - `Team` (`Kick Sauber`, `RB`): `4.664` vòng (`Kick Sauber`: 2.367, `RB`: 2.297), MAE = `2,036419 s`, mean error = `+0,205552 s`.
  - **Tổng hợp không đếm trùng (`ANY_CATEGORICAL_DEDUP`):** `5.829` vòng validation có ít nhất một nhãn mới, MAE = `3,067790 s`, mean error = `-0,815680 s`.
- **So sánh M4 − M3:** **Đang chờ.** Repo hiện chỉ mới có run M1 (`m1-20261128T100841Z-eeeb6586`); chưa có config, script, prediction CSV hay `run_id` bàn giao chính thức của M3 từ Khang nên chưa thể tính `M4 − M3` theo cùng `row_id` validation hoặc giải thích chênh lệch M4–M3 trên một chặng cụ thể.

## 3. Diễn giải hệ số (`coefficients.csv` · `scaler_statistics.csv`)

- **Bảng đầy đủ:** [coefficients.csv](m4-a10-20261129T080212Z-7f7f8463/coefficients.csv) · [scaler_statistics.csv](m4-a10-20261129T080212Z-7f7f8463/scaler_statistics.csv). `intercept = 95,622262 s`.
- **`numeric__LapNumber` (`-0,457890 s`):** Giữ các biến khác cố định, tăng thêm 1 độ lệch chuẩn trên tập train (`18,108409` vòng, quanh trung bình `31,315` vòng) tương ứng với dự đoán giảm `0,457890 s`. Dấu âm nhất quán với xu hướng giảm thời gian vòng theo tiến trình cuộc đua đã ghi nhận ở EDA (liên quan đến lượng nhiên liệu giảm dần).
- **`numeric__Stint` (`-0,289787 s`):** Tăng thêm 1 độ lệch chuẩn trên tập train (`1,001231` stint, quanh trung bình `2,191`) tương ứng với dự đoán giảm `0,289787 s` khi giữ các biến khác cố định.
- **`categorical__Compound_WET` (`+11,831770 s`) so với `categorical__Compound_MEDIUM` (`-4,925553 s`):** Vì Ridge dùng `OneHotEncoder(drop=None)`, hiệu hai hệ số cho thấy khi giữ cố định các đặc trưng còn lại, vòng chạy lốp `WET` được dự đoán chậm hơn lốp `MEDIUM` là `11,831770 - (-4,925553) = +16,757323 s`.
- **Giới hạn diễn giải `Driver` và `Team`:** Trên tập train 2022–2023, phần lớn tay đua chỉ gắn với một đội nên `Driver` và `Team` có đa cộng tuyến chéo mạnh. Dưới hàm phạt L2 của Ridge, hai nhóm hệ số có thể bù trừ cho nhau (ví dụ `Team_McLaren = +2,308216 s` đi cùng `Driver_NOR = -2,427067 s`, `Driver_PIA = -2,848540 s`; hoặc `Team_Haas F1 Team = -1,683081 s` đi cùng `Driver_MSC = +3,054620 s`, `Driver_MAG = +2,442648 s`). Không được tách riêng một hệ số `Driver` hoặc `Team` để diễn giải độc lập hay suy diễn nhân quả.

## 4. Đặc tả đầu vào và vòng mẫu bàn giao cho F1-07 (Nguyên)

8 cột đầu vào gốc (`DataFrame` truyền thẳng vào `pipeline.predict(df)`):

| Cột | Kiểu dữ liệu | Đơn vị / Giá trị hợp lệ | Tiền xử lý trong Pipeline |
|---|---|---|---|
| `EventName` | `string` / `str` | Tên chặng Grand Prix | Điền thiếu `"UNKNOWN"` -> OneHot (`drop=None`, `handle_unknown="ignore"`) |
| `LapNumber` | `float` / `int` | Số thứ tự vòng (vòng) | Điền trung vị train (`30,0`) -> `StandardScaler` |
| `Compound` | `string` / `str` | Loại lốp (`SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`...) | Điền thiếu `"UNKNOWN"` -> OneHot (`drop=None`, `handle_unknown="ignore"`) |
| `FreshTyre` | `bool` | Cờ lốp mới đầu stint (`True`/`False`) | Chuyển số `0/1` -> điền trung vị (`1,0`) -> `StandardScaler` |
| `Stint` | `float` / `int` | Số thứ tự stint | Điền trung vị train (`2,0`) -> `StandardScaler` |
| `TyreLife` | `float` / `int` | Số vòng lốp đã chạy tính đến cuối vòng (bắt buộc hữu hạn `>= 1` hoặc `NaN`) | Kiểm tra `>= 1` -> `TyreLife_start = TyreLife - 1` -> điền trung vị (`12,0`) -> `StandardScaler` |
| `Driver` | `string` / `str` | Mã tay đua 3 ký tự | Điền thiếu `"UNKNOWN"` -> OneHot (`drop=None`, `handle_unknown="ignore"`) |
| `Team` | `string` / `str` | Tên đội đua gốc | Điền thiếu `"UNKNOWN"` -> OneHot (`drop=None`, `handle_unknown="ignore"`) |

- **Vòng mẫu chung theo M1 (`row_id = 2024_Bahrain_Grand_Prix_R_VER_2`):**
  - Input: `{"EventName": "Bahrain Grand Prix", "LapNumber": 2.0, "Compound": "SOFT", "FreshTyre": false, "Stint": 1.0, "TyreLife": 5.0, "Driver": "VER", "Team": "Red Bull Racing"}`
  - `y_true_s = 96.296` · **`y_pred_s = 99.18326190169492`** (đã kiểm chứng khớp khi nạp lại từ `.joblib`).

## 5. Xác nhận còn chờ từ nhóm

1. **Khang (M3):** Chưa có run M3 chính thức để đối chiếu `M4 − M3` theo cùng `row_id` validation và giải thích chênh lệch trên một chặng.
2. **Nguyên (F1-07):** Chưa xác nhận nạp được `artifacts/M4/m4-a10-20261129T080212Z-7f7f8463/pipeline.joblib` và khớp dự đoán `99.18326190169492 s` trên vòng mẫu `2024_Bahrain_Grand_Prix_R_VER_2` (do đó vẫn giữ các binary thử `artifacts/M4/*` cho tới khi Nguyên xác nhận).
3. **Thành viên khác:** Chưa chạy tái tạo chéo bằng `uv run python -m scripts.train_m4` (hoặc `--alpha 10`).
