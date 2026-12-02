import json

import pandas as pd
import pytest

from f1_lap_time.protocol import sha256_file
from scripts import compare_m4


@pytest.fixture
def paired_files(tmp_path, monkeypatch):
    frames = {
        "train": pd.DataFrame(
            {"row_id": ["t1", "t2"], "split": "train", "LapTimeSec": [91.0, 92.0]}
        ),
        "validation": pd.DataFrame(
            {
                "row_id": ["v1", "v2"],
                "split": "validation",
                "EventName": ["Bahrain", "Monaco"],
                "LapTimeSec": [90.0, 80.0],
            }
        ),
    }
    release = {
        "source_sha256": "raw",
        "config_sha256": "config",
        "hashes": {"base_csv_sha256": "base", "splits_csv_sha256": "splits"},
    }
    monkeypatch.setattr(compare_m4, "load_evaluation_data", lambda root: (frames, release))
    expected = pd.concat(frames.values(), ignore_index=True)
    run_id = "m4-test"
    for model, run, values in (
        ("M3", compare_m4.M3_RELEASE, [91.0, 92.0, 94.0, 78.0]),
        ("M4", run_id, [91.0, 92.0, 91.0, 77.0]),
    ):
        predictions = expected[["row_id", "split", "LapTimeSec"]].rename(
            columns={"LapTimeSec": "y_true"}
        )
        predictions["y_pred"] = values
        csv = tmp_path / "artifacts" / model / run / "predictions.csv"
        csv.parent.mkdir(parents=True)
        if model == "M4":
            predictions = predictions.iloc[::-1]
        predictions.to_csv(csv, index=False)
        report = tmp_path / "reports/models" / model / run / "metadata.json"
        report.parent.mkdir(parents=True)
        report.write_text(
            json.dumps(
                {
                    "model": model,
                    "run_id": run,
                    "data_source_sha256": "raw",
                    "config_sha256": "config",
                    "processed_base_sha256": "base",
                    "processed_splits_sha256": "splits",
                    "predictions_sha256": sha256_file(csv),
                }
            ),
            encoding="utf-8",
        )
    return run_id, csv, report


def test_compare_m4_pairs_shuffled_laps(paired_files, tmp_path):
    run_id, _, _ = paired_files
    result = pd.read_csv(compare_m4.compare_m4(tmp_path, run_id)).set_index("group")
    assert result.loc["all", "n_laps"] == 2
    assert result.loc["all", "delta_mae_s"] == pytest.approx(-1)
    assert result.loc["all", "delta_rmse_s"] == pytest.approx(5**0.5 - 10**0.5)
    assert result.loc["Bahrain", "delta_mae_s"] == pytest.approx(-3)
    assert result.loc["Monaco", "delta_mae_s"] == pytest.approx(1)


def test_compare_m4_rejects_modified_or_misaligned_predictions(paired_files, tmp_path):
    run_id, csv, report = paired_files
    predictions = pd.read_csv(csv)
    predictions.loc[predictions["row_id"] == "v2", "y_true"] = 999.0
    predictions.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare_m4.compare_m4(tmp_path, run_id)

    meta = json.loads(report.read_text(encoding="utf-8"))
    meta["predictions_sha256"] = sha256_file(csv)
    report.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Target mismatch"):
        compare_m4.compare_m4(tmp_path, run_id)
