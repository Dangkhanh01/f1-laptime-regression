import json

import pandas as pd
import pytest

from f1_lap_time.protocol import sha256_file
from scripts import compare_m2_to_m1


def test_compare_runs_pairs_shuffled_predictions_by_row_id(tmp_path, monkeypatch):
    reference = pd.DataFrame(
        {
            "row_id": ["t1", "t2", "a1", "a2", "b1"],
            "split": ["train", "train", "validation", "validation", "validation"],
            "EventName": ["A", "B", "A", "A", "B"],
            "LapTimeSec": [50.0, 60.0, 100.0, 80.0, 90.0],
        }
    )
    frames = dict(tuple(reference.groupby("split")))
    monkeypatch.setattr(compare_m2_to_m1, "load_evaluation_data", lambda _: (frames, {}))
    metadata_paths = []
    for model, values, order in (
        ("M1", [51.0, 65.0, 102.0, 76.0, 95.0], [0, 3, 2, 1, 4]),
        ("M2", [50.0, 61.0, 99.0, 83.0, 96.0], [4, 0, 3, 1, 2]),
    ):
        run_dir = tmp_path / model
        run_dir.mkdir()
        predictions_path = run_dir / "predictions.csv"
        predictions = reference[["row_id", "split", "LapTimeSec"]].rename(
            columns={"LapTimeSec": "y_true"}
        )
        predictions.assign(y_pred=values).iloc[order].to_csv(predictions_path, index=False)
        metadata = {
            "model": model,
            "run_id": f"{model.lower()}-example",
            "artifact_path": str(run_dir / "pipeline.joblib"),
            "predictions_sha256": sha256_file(predictions_path),
        }
        metadata_path = run_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        metadata_paths.append(metadata_path)

    result = compare_m2_to_m1.compare_runs(tmp_path, *metadata_paths).set_index("EventName")
    assert result["n_laps"].to_dict() == {"ALL_VALIDATION": 3, "A": 2, "B": 1}
    assert result["n_laps_improved"].to_dict() == {"ALL_VALIDATION": 2, "A": 2, "B": 0}
    assert result.loc["A", "delta_mae_s"] == -1.0
    assert result.loc["B", "delta_mae_s"] == 1.0
    assert result.loc["ALL_VALIDATION", "delta_mae_s"] == pytest.approx(-1 / 3)
    assert result.loc["A", "m1_run_id"] == "m1-example"
    assert result.loc["A", "m2_run_id"] == "m2-example"

    (tmp_path / "M2" / "predictions.csv").write_text("unrelated output\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch for m2-example"):
        compare_m2_to_m1.compare_runs(tmp_path, *metadata_paths)
