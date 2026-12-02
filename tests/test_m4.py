import json
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np
import pandas as pd
import pytest

from f1_lap_time.m4 import (
    EXPECTED_M4_FEATURES,
    build_m4,
    select_best_alpha_run,
    summarize_unseen_categories,
)
from scripts import train_m4


@pytest.fixture
def m4_config():
    config_path = Path(__file__).resolve().parents[1] / "configs/models/m4.json"
    return json.loads(config_path.read_text("utf-8"))


@pytest.fixture
def sample_train():
    return pd.DataFrame(
        {
            "EventName": ["Bahrain", "Bahrain", "Monaco", "Monaco", "Silverstone"],
            "LapNumber": [2.0, 4.0, 6.0, 8.0, np.nan],
            "Compound": ["SOFT", "MEDIUM", pd.NA, "HARD", "SOFT"],
            "FreshTyre": [True, False, True, True, False],
            "Stint": [1.0, 1.0, 2.0, np.nan, 3.0],
            "TyreLife": [1.0, 1.0, 3.0, 5.0, np.nan],
            "Driver": ["VER", "HAM", "LEC", "VER", "NOR"],
            "Team": ["Red Bull", "Mercedes", "Ferrari", "Red Bull", "McLaren"],
        }
    )


def test_tyrelife_one_becomes_zero_and_imputed_after_subtraction(m4_config, sample_train):
    pipeline = build_m4(m4_config, alpha=1.0)
    y = [95.0, 96.0, 75.0, 76.0, 88.0]
    pipeline.fit(sample_train, y)

    pre = pipeline.named_steps["preprocess"]
    tyre_pipe = pre.named_transformers_["tyre_life"]
    imputer = tyre_pipe.named_steps["simpleimputer"]
    scaler = tyre_pipe.named_steps["standardscaler"]

    # Observed TyreLife = [1, 1, 3, 5] -> TyreLife_start = [0, 0, 2, 4], median = 1.0
    assert imputer.statistics_.tolist() == pytest.approx([1.0])
    # After imputation on train: [0, 0, 2, 4, 1] -> mean = 1.4
    assert scaler.mean_.tolist() == pytest.approx([1.4])

    # Explicit check with median = 0.0 after subtracting 1 from [1, 1, 3]
    train_zero_median = sample_train.iloc[:4].copy()
    train_zero_median["TyreLife"] = [1.0, 1.0, 3.0, np.nan]
    pipeline.fit(train_zero_median, y[:4])
    tyre_pipe2 = pipeline.named_steps["preprocess"].named_transformers_["tyre_life"]
    assert tyre_pipe2.named_steps["simpleimputer"].statistics_.tolist() == pytest.approx([0.0])

    # Row with TyreLife=1 and row with TyreLife=NaN receive the same imputed TyreLife_start=0.0
    probe = pd.DataFrame(
        {
            "EventName": ["Bahrain", "Bahrain"],
            "LapNumber": [2.0, 2.0],
            "Compound": ["SOFT", "SOFT"],
            "FreshTyre": [True, True],
            "Stint": [1.0, 1.0],
            "TyreLife": [1.0, np.nan],
            "Driver": ["VER", "VER"],
            "Team": ["Red Bull", "Red Bull"],
        }
    )
    preds = pipeline.predict(probe)
    assert preds[0] == pytest.approx(preds[1])

    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert "tyre_life__TyreLife_start" in feature_names
    assert all(not name.endswith("TyreLife") for name in feature_names)


@pytest.mark.parametrize("bad_value", [0.0, 0.5, -1.0, np.inf, -np.inf, "bad", True])
def test_invalid_tyrelife_rejected_on_fit_and_predict(m4_config, sample_train, bad_value):
    y = [95.0, 96.0, 75.0, 76.0, 88.0]
    bad_train = sample_train.copy()
    bad_train["TyreLife"] = bad_train["TyreLife"].astype(object)
    bad_train.iat[0, bad_train.columns.get_loc("TyreLife")] = bad_value

    pipeline = build_m4(m4_config, alpha=1.0)
    with pytest.raises(ValueError, match="TyreLife"):
        pipeline.fit(bad_train, y)

    good_pipe = build_m4(m4_config, alpha=1.0).fit(sample_train, y)
    bad_val = sample_train.iloc[[0]].copy()
    bad_val["TyreLife"] = bad_val["TyreLife"].astype(object)
    bad_val.iat[0, bad_val.columns.get_loc("TyreLife")] = bad_value
    with pytest.raises(ValueError, match="TyreLife"):
        good_pipe.predict(bad_val)

    empty_train = sample_train.assign(TyreLife=np.nan)
    empty_pipe = build_m4(m4_config, alpha=1.0).fit(empty_train, y)
    with pytest.raises(ValueError, match="TyreLife"):
        empty_pipe.predict(bad_val)


def test_train_only_statistics_unseen_categories_and_joblib_reload(
    m4_config, sample_train, tmp_path
):
    pipeline = build_m4(m4_config, alpha=10.0)
    y = [95.0, 96.0, 75.0, 76.0, 88.0]
    pipeline.fit(sample_train, y)

    validation = pd.DataFrame(
        {
            "EventName": ["Chinese Grand Prix", "Bahrain"],
            "LapNumber": [999.0, 2.0],
            "Compound": ["HYPERSOFT", "SOFT"],
            "FreshTyre": [False, True],
            "Stint": [20.0, 1.0],
            "TyreLife": [50.0, 1.0],
            "Driver": ["BEA", "VER"],
            "Team": ["New Team", "Red Bull"],
        }
    )
    preds = pipeline.predict(validation)
    assert np.isfinite(preds).all()

    pre = pipeline.named_steps["preprocess"]
    num_pipe = pre.named_transformers_["numeric"]
    # Observed LapNumber = [2, 4, 6, 8] -> median = 5.0; imputed array = [2, 4, 6, 8, 5] -> mean = 5.0
    assert num_pipe.named_steps["simpleimputer"].statistics_[0] == pytest.approx(5.0)
    assert num_pipe.named_steps["standardscaler"].mean_[0] == pytest.approx(5.0)

    # Check unseen categories produce all-zero blocks in OneHotEncoder(drop=None)
    transformed = pipeline[:-1].transform(validation)
    names = list(pre.get_feature_names_out())
    cat_indices = [i for i, n in enumerate(names) if n.startswith("categorical__")]
    assert np.all(transformed[0, cat_indices] == 0.0)

    # Check Compound missing value became UNKNOWN in train encoder categories
    encoder_cats = pre.named_transformers_["categorical"][-1].categories_
    assert "UNKNOWN" in encoder_cats[1].tolist()

    model_path = tmp_path / "m4.joblib"
    joblib.dump(pipeline, model_path)
    reloaded = joblib.load(model_path)
    np.testing.assert_array_equal(reloaded.predict(validation), preds)


@pytest.mark.parametrize("empty_column", list(EXPECTED_M4_FEATURES))
def test_all_missing_column_on_train_is_dropped_even_when_present_in_val(
    m4_config, sample_train, empty_column
):
    train = sample_train.copy()
    train[empty_column] = np.nan
    y = [95.0, 96.0, 75.0, 76.0, 88.0]

    pipeline = build_m4(m4_config, alpha=1.0)
    pipeline.fit(train, y)

    val_a = sample_train.iloc[[0, 1]].copy()
    val_a["LapNumber"] = [2.0, 4.0]
    val_a["Compound"] = ["SOFT", "MEDIUM"]
    val_a["Stint"] = [1.0, 1.0]
    val_a["TyreLife"] = [1.0, 2.0]

    val_b = val_a.copy()
    if empty_column in ("EventName", "Compound", "Driver", "Team"):
        val_b[empty_column] = "UnseenValue"
    elif empty_column == "FreshTyre":
        val_b[empty_column] = ~val_b[empty_column]
    else:
        val_b[empty_column] = 500.0

    np.testing.assert_array_equal(pipeline.predict(val_a), pipeline.predict(val_b))
    out_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert all(empty_column not in name for name in out_names)
    if empty_column == "TyreLife":
        assert all("TyreLife_start" not in name for name in out_names)


@pytest.mark.parametrize("drop_numeric", [False, True])
def test_train_exports_reports_when_feature_branches_are_empty(
    m4_config, sample_train, tmp_path, monkeypatch, drop_numeric
):
    source_root = Path(__file__).resolve().parents[1]
    for name in (*train_m4.CODE_PATHS, "uv.lock"):
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source_root / name, destination)

    m4_config["validation_sample_row_id"] = "v0"
    config_path = tmp_path / train_m4.MODEL_CONFIG
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(m4_config), encoding="utf-8")
    train = sample_train.assign(
        TyreLife=np.nan,
        row_id=[f"t{i}" for i in range(5)],
        split="train",
        LapTimeSec=[95, 96, 75, 76, 88],
    )
    if drop_numeric:
        train[m4_config["numeric_features"]] = np.nan
    val = sample_train.iloc[:2].assign(row_id=["v0", "v1"], split="validation", LapTimeSec=[95, 96])
    release = {
        "source_sha256": "raw",
        "config_sha256": "config",
        "hashes": {"base_csv_sha256": "base", "splits_csv_sha256": "splits"},
    }
    monkeypatch.setattr(
        train_m4,
        "load_evaluation_data",
        lambda root: ({"train": train, "validation": val}, release),
    )
    report = train_m4.train_m4(tmp_path, single_alpha=10)
    scales = pd.read_csv(report / "scaler_statistics.csv")
    assert scales["feature"].tolist() == ([] if drop_numeric else m4_config["numeric_features"])
    assert (
        "tyre_life__TyreLife_start"
        not in pd.read_csv(report / "coefficients.csv")["feature"].tolist()
    )
    assert pd.read_csv(report / "scores.csv")["n_laps"].tolist() == [5, 2]


def test_select_best_alpha_run_tie_breakers():
    # Clear MAE winner (> 0.005s margin)
    clear = [
        {"alpha": 1.0, "run_id": "r1", "val_mae_s": 1.000, "val_rmse_s": 2.000},
        {"alpha": 10.0, "run_id": "r2", "val_mae_s": 1.006, "val_rmse_s": 1.800},
    ]
    winner, _ = select_best_alpha_run(clear, tie_threshold_s=0.005)
    assert winner["run_id"] == "r1"

    # Unrounded MAE within 0.005s -> pick lower RMSE
    tie_mae = [
        {"alpha": 1.0, "run_id": "r1", "val_mae_s": 1.0000, "val_rmse_s": 2.010},
        {"alpha": 10.0, "run_id": "r2", "val_mae_s": 1.0049, "val_rmse_s": 1.990},
    ]
    winner2, _ = select_best_alpha_run(tie_mae, tie_threshold_s=0.005)
    assert winner2["run_id"] == "r2"

    # Both MAE and RMSE within 0.005s -> pick larger alpha (stronger regularization)
    tie_both = [
        {"alpha": 1.0, "run_id": "r1", "val_mae_s": 1.0000, "val_rmse_s": 2.0000},
        {"alpha": 10.0, "run_id": "r2", "val_mae_s": 1.0040, "val_rmse_s": 2.0040},
    ]
    winner3, _ = select_best_alpha_run(tie_both, tie_threshold_s=0.005)
    assert winner3["run_id"] == "r2"


def test_summarize_unseen_categories_deduplicates_multi_column_laps(sample_train):
    val_df = pd.DataFrame(
        {
            "row_id": ["r1", "r2", "r3"],
            "EventName": ["Chinese Grand Prix", "Bahrain", "Bahrain"],
            "Compound": ["SOFT", "SOFT", "SOFT"],
            "Driver": ["BEA", "BEA", "VER"],
            "Team": ["Red Bull", "Red Bull", "Red Bull"],
        }
    )
    preds = pd.DataFrame(
        {
            "row_id": ["r1", "r2", "r3"],
            "split": ["validation", "validation", "validation"],
            "y_true": [90.0, 90.0, 90.0],
            "y_pred": [85.0, 92.0, 90.0],
        }
    )
    summary, details = summarize_unseen_categories(
        val_df, preds, sample_train, ["EventName", "Compound", "Driver", "Team"], run_id="test"
    )
    by_scope = summary.set_index("scope")
    assert by_scope.at["EventName", "n_laps"] == 1
    assert by_scope.at["Driver", "n_laps"] == 2
    assert by_scope.at["Compound", "n_laps"] == 0
    # r1 has both unseen EventName and unseen Driver, so union count must be 2 (r1, r2), not 3
    assert by_scope.at["ANY_CATEGORICAL_DEDUP", "n_laps"] == 2
    assert by_scope.at["ANY_CATEGORICAL_DEDUP", "mae_s"] == pytest.approx(3.5)
    assert by_scope.at["ANY_CATEGORICAL_DEDUP", "mean_error_s"] == pytest.approx(-1.5)
    assert len(details) == 2
