import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from f1_lap_time.m2 import build_m2
from f1_lap_time.m3 import build_m3
from scripts.compare_m3 import M2_RELEASE, paired_summary

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/models"


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "EventName": ["A", "B", "A", "B"],
            "Compound": ["HARD", "SOFT", "HARD", "SOFT"],
            "LapNumber": [1, 2, 4, 5],
            "Stint": [1, 1, 2, 2],
            "TyreLife": [1, 2, np.nan, 4],
            "FreshTyre": pd.array([True, False, pd.NA, True], dtype="boolean"),
            "Team": ["T1", "T2", "T1", "T2"],
            "Driver": ["D1", "D2", "D2", "D1"],
        }
    )


def test_m3_preserves_m2_transforms_and_adds_only_identity(train, tmp_path):
    target = [82.0, 79.0, 81.0, 80.0]
    m2 = build_m2(json.loads((CONFIGS / "m2.json").read_text())).fit(train, target)
    m3 = build_m3(json.loads((CONFIGS / "m3.json").read_text())).fit(train, target)

    def design(model):
        transform = model[:-1]
        return pd.DataFrame(transform.transform(train), columns=transform.get_feature_names_out())

    base, extended = design(m2), design(m3)
    pd.testing.assert_frame_equal(extended[base.columns], base)
    assert set(extended.columns) - set(base.columns) == {
        "categorical__Team_T2",
        "categorical__Driver_D2",
    }
    sample = train.iloc[[0]].copy()
    new = sample.assign(Team="NEW", Driver="NEW")
    path = tmp_path / "pipeline.joblib"
    joblib.dump(m3, path)
    with pytest.warns(UserWarning, match="unknown categories"):
        np.testing.assert_array_equal(joblib.load(path).predict(new), m3.predict(sample))
    tyre = m3["preprocess"].named_transformers_["tyre_life"]
    derived = m3["derive_tyre_life"].transform(train)["TyreLife_start"]
    np.testing.assert_allclose(derived, [0, 1, np.nan, 3], equal_nan=True)
    assert tyre["simpleimputer"].statistics_[0] == 1


@pytest.mark.parametrize("name", ["Driver", "Team"])
def test_all_missing_identity_on_fit_stays_dropped(train, name):
    config = json.loads((CONFIGS / "m3.json").read_text())
    target = [82.0, 79.0, 81.0, 80.0]
    model = build_m3(config).fit(train.assign(**{name: pd.NA}), target)
    names = model["preprocess"].get_feature_names_out()
    assert not any(feature.startswith(f"categorical__{name}_") for feature in names)
    np.testing.assert_array_equal(
        model.predict(train), model.predict(train.assign(**{name: "NEW"}))
    )


def test_identity_union_counts_overlap_once_and_uses_same_laps(train):
    paired = pd.DataFrame(
        {
            "EventName": ["A"] * 4,
            "Driver": ["D1", "X", "D1", "X"],
            "Team": ["T1", "T1", "Y", "Y"],
            "LapTimeSec": [90.0] * 4,
            "m2": [90.0, 94.0, 82.0, 93.0],
            "m3": [91.0, 91.0, 88.0, 87.0],
        }
    )
    summary = paired_summary(train, paired).set_index("group")
    assert summary.loc[
        ["unseen_driver", "unseen_team", "unseen_driver_or_team"], "n_laps"
    ].tolist() == [2, 2, 3]
    assert summary.at["unseen_driver_or_team", "m2_mae_s"] == 5
    assert summary.at["unseen_driver_or_team", "m3_mean_error_s"] == pytest.approx(-4 / 3)
    assert summary.at["unseen_driver_or_team", "delta_mae_s"] == -3


def test_handoff_comparison_uses_predictions_from_locked_m2_run():
    locked_m2 = "m2-20261201T215820Z-f55a18c1"
    reports = ROOT / "reports/models"
    m2 = json.loads((reports / "M2" / locked_m2 / "metadata.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(reports / "M3/m3-20261201T051944Z-e3b0c430/comparison_with_m2.csv")

    assert M2_RELEASE == m2["run_id"] == locked_m2
    assert comparison["m2_run_id"].unique().tolist() == [locked_m2]
    assert comparison["m2_replay_predictions_sha256"].eq(m2["predictions_sha256"]).all()
    assert comparison["m2_matches_published_hash"].eq(True).all()
