import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from f1_lap_time.m2 import EXPECTED_M2_FEATURES, build_m2

TARGET = [95, 80, 75, 90]


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / "configs/models/m2.json"
    return json.loads(path.read_text("utf-8"))


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "EventName": ["A", "B", "B", "A"],
            "LapNumber": [2, 3, 7, np.nan],
            "Compound": ["HARD", "SOFT", pd.NA, "HARD"],
            "FreshTyre": pd.array([True, False, True, pd.NA], dtype="boolean"),
            "Stint": [1, np.nan, 3, 3],
            "TyreLife": [1, 3, 5, np.nan],
        }
    )


def test_tyre_life_is_converted_before_imputation(config, train):
    pipeline = build_m2(config).fit(train, TARGET)
    tyre_life = pipeline["preprocess"].named_transformers_["tyre_life"]
    raw = pd.DataFrame({"TyreLife": [1.0, 3.0, 5.0, pd.NA, np.nan]})
    converted = pipeline["derive_tyre_life"].transform(raw)["TyreLife_start"].to_numpy()
    assert converted.dtype == np.float64
    np.testing.assert_array_equal(converted, [0.0, 2.0, 4.0, np.nan, np.nan])
    np.testing.assert_array_equal(tyre_life[0].statistics_, [2.0])
    converted_frame = pd.DataFrame({"TyreLife_start": converted})
    np.testing.assert_array_equal(tyre_life[0].transform(converted_frame)[:, 0], [0, 2, 4, 2, 2])
    assert tyre_life.get_feature_names_out().tolist() == ["TyreLife_start"]
    with_extra_column = train[train.columns[::-1]].assign(TyreLife_start=1000)
    np.testing.assert_array_equal(pipeline.predict(with_extra_column), pipeline.predict(train))


@pytest.mark.parametrize(
    "value", [0.0, -1.0, 0.5, np.inf, -np.inf, True, np.bool_(False), "2", "nan"]
)
def test_invalid_tyre_life_raises_at_fit_and_predict(config, train, value):
    invalid = train.astype({"TyreLife": object})
    invalid.loc[0, "TyreLife"] = value
    with pytest.raises(ValueError, match="TyreLife"):
        build_m2(config).fit(invalid, TARGET)
    pipeline = build_m2(config).fit(train, TARGET)
    with pytest.raises(ValueError, match="TyreLife"):
        pipeline.predict(invalid)


@pytest.mark.parametrize("value", ["2", np.inf, -np.inf])
def test_invalid_numeric_values_raise(config, train, value):
    invalid = train.astype({"Stint": object})
    invalid.loc[0, "Stint"] = value
    with pytest.raises(ValueError, match="Stint"):
        build_m2(config).fit(invalid, TARGET)
    with pytest.raises(ValueError, match="Stint"):
        build_m2(config).fit(train, TARGET).predict(invalid)


def test_train_statistics_unseen_categories_and_reload(config, train, tmp_path):
    pipeline = build_m2(config).fit(train, TARGET)
    validation = pd.DataFrame(
        {
            "EventName": ["New", "A", "A"],
            "LapNumber": [50, 50, 50],
            "Compound": ["HARD", "NEW", "HARD"],
            "FreshTyre": pd.array([pd.NA] * 3, dtype="boolean"),
            "Stint": [8, 8, 8],
            "TyreLife": [25, 25, 25],
        }
    )
    with pytest.warns(UserWarning, match="unknown categories"):
        prediction = pipeline.predict(validation)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction, np.repeat(prediction[2], 3))

    preprocess = pipeline["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    tyre_life = preprocess.named_transformers_["tyre_life"]
    encoder = preprocess.named_transformers_["categorical"][-1]
    np.testing.assert_array_equal(numeric[1].statistics_, [3, 3, 1])
    np.testing.assert_array_equal(numeric[2].mean_, [3.75, 2.5, 0.75])
    np.testing.assert_allclose(
        numeric[2].scale_, np.std([[2, 1, 1], [3, 3, 0], [7, 3, 1], [3, 3, 1]], axis=0)
    )
    np.testing.assert_array_equal(tyre_life[0].statistics_, [2])
    np.testing.assert_array_equal(tyre_life[1].mean_, [2])
    np.testing.assert_allclose(tyre_life[1].scale_, [np.std([0, 2, 4, 2])])
    assert [values.tolist() for values in encoder.categories_] == [
        ["A", "B"],
        ["HARD", "SOFT", "UNKNOWN"],
    ]

    path = tmp_path / "m2.joblib"
    joblib.dump(pipeline, path)
    with pytest.warns(UserWarning, match="unknown categories"):
        np.testing.assert_array_equal(joblib.load(path).predict(validation), prediction)


@pytest.mark.parametrize("empty_column", EXPECTED_M2_FEATURES)
def test_all_missing_fit_column_is_dropped(config, train, empty_column):
    validation = train.copy()
    train[empty_column] = np.nan
    pipeline = build_m2(config).fit(train, TARGET)
    modified = validation.copy()
    modified[empty_column] = {
        "EventName": "New",
        "Compound": "NEW",
        "FreshTyre": False,
    }.get(empty_column, 500)
    np.testing.assert_array_equal(pipeline.predict(validation), pipeline.predict(modified))
    feature_names = pipeline["preprocess"].get_feature_names_out()
    assert list(pipeline[:-1].get_feature_names_out()) == list(feature_names)
    assert all(empty_column not in name for name in feature_names)


@pytest.mark.parametrize("value", [0, np.inf, "5"])
def test_invalid_tyre_life_raises_even_when_train_column_is_all_missing(config, train, value):
    pipeline = build_m2(config).fit(train.assign(TyreLife=np.nan), TARGET)
    with pytest.raises(ValueError, match="TyreLife"):
        pipeline.predict(train.assign(TyreLife=value))


@pytest.mark.parametrize(
    "override",
    [
        {"model": "M1"},
        {"features": list(EXPECTED_M2_FEATURES[:-1])},
        {"features": [*EXPECTED_M2_FEATURES, "Driver"]},
        {"features": [*EXPECTED_M2_FEATURES[:-1], "Stint"]},
        {"numeric_features": ["LapNumber", "Stint", "TyreLife"]},
        {"tyre_life_feature": "Stint"},
        {"categorical_features": ["EventName", "Stint"]},
        {"estimator": {"fit_intercept": False}},
        {"scaler": "MinMaxScaler"},
    ],
)
def test_invalid_config(config, override):
    with pytest.raises(ValueError):
        build_m2({**config, **override})


@pytest.mark.parametrize(
    ("key", "value"), [("drop", None), ("handle_unknown", "error"), ("sparse_output", True)]
)
def test_invalid_encoder(config, key, value):
    config["encoder"][key] = value
    with pytest.raises(ValueError, match="encoding"):
        build_m2(config)
