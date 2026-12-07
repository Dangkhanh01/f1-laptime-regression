import pandas as pd
import pytest

from scripts.final_evaluation import summarize


def test_threshold_uses_unrounded_errors_and_matches_rows_by_id():
    ref = pd.DataFrame({"row_id": ["a", "b", "c"], "LapTimeSec": [80.0, 90.0, 70.0]})
    predictions = ref.rename(columns={"LapTimeSec": "y_true"}).assign(
        run_id="locked", y_pred=[82.0, 87.9999999, 68.0]
    )
    stats = summarize(predictions.iloc[::-1], ref, "locked")
    assert stats["within_2s_count"] == 2
    assert stats["within_2s_percent"] == pytest.approx(200 / 3)
    with pytest.raises(ValueError, match="row IDs"):
        summarize(predictions.iloc[1:], ref, "locked")
    with pytest.raises(ValueError, match="Wrong run"):
        summarize(predictions.assign(run_id="other"), ref, "locked")
