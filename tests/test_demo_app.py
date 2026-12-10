"""Tests for the F1-07 Streamlit demo, artifact verification, and prediction logic."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.demo import (
    VALIDATION_SAMPLE_FORM_DEFAULTS,
    LoadedModelBundle,
    load_model_specs,
    load_verified_pipelines,
    map_prior_tyre_laps_to_tyre_life,
    parse_and_validate_form_inputs,
    predict_all_models,
)
from f1_lap_time.m1 import build_m1
from f1_lap_time.m2 import build_m2
from f1_lap_time.m3 import build_m3
from f1_lap_time.m4 import build_m4
from f1_lap_time.protocol import sha256_file

ROOT = Path(__file__).resolve().parents[1]


class _FailingPipeline:
    """Minimal picklable/in-memory pipeline stub that fails on predict."""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raise RuntimeError("Simulated prediction failure")


def _fit_synthetic_pipelines(tmp_path: Path) -> tuple[Path, list[Any]]:
    """Train tiny M1-M4 pipelines on a small synthetic frame and write matching metadata."""
    train_df = pd.DataFrame(
        [
            {
                "EventName": "Bahrain Grand Prix",
                "LapNumber": 2.0,
                "Compound": "SOFT",
                "FreshTyre": False,
                "Stint": 1.0,
                "TyreLife": 5.0,
                "Driver": "VER",
                "Team": "Red Bull Racing",
                TARGET_COLUMN: 96.3,
            },
            {
                "EventName": "Abu Dhabi Grand Prix",
                "LapNumber": 25.0,
                "Compound": "HARD",
                "FreshTyre": True,
                "Stint": 2.0,
                "TyreLife": 12.0,
                "Driver": "HAM",
                "Team": "Mercedes",
                TARGET_COLUMN: 89.5,
            },
            {
                "EventName": "Bahrain Grand Prix",
                "LapNumber": 30.0,
                "Compound": "MEDIUM",
                "FreshTyre": True,
                "Stint": 2.0,
                "TyreLife": 10.0,
                "Driver": "LEC",
                "Team": "Ferrari",
                TARGET_COLUMN: 94.1,
            },
            {
                "EventName": "Saudi Arabian Grand Prix",
                "LapNumber": 15.0,
                "Compound": "HARD",
                "FreshTyre": False,
                "Stint": 1.0,
                "TyreLife": 8.0,
                "Driver": "ALB",
                "Team": "Williams",
                TARGET_COLUMN: 92.8,
            },
        ]
    )

    configs = {
        "M1": json.loads((ROOT / "configs/models/m1.json").read_text("utf-8")),
        "M2": json.loads((ROOT / "configs/models/m2.json").read_text("utf-8")),
        "M3": json.loads((ROOT / "configs/models/m3.json").read_text("utf-8")),
        "M4": json.loads((ROOT / "configs/models/m4.json").read_text("utf-8")),
    }
    pipelines = {
        "M1": build_m1(configs["M1"]).fit(
            train_df[configs["M1"]["features"]], train_df[TARGET_COLUMN]
        ),
        "M2": build_m2(configs["M2"]).fit(
            train_df[configs["M2"]["features"]], train_df[TARGET_COLUMN]
        ),
        "M3": build_m3(configs["M3"]).fit(
            train_df[configs["M3"]["features"]], train_df[TARGET_COLUMN]
        ),
        "M4": build_m4(configs["M4"], alpha=10.0).fit(
            train_df[configs["M4"]["features"]], train_df[TARGET_COLUMN]
        ),
    }

    specs = load_model_specs(ROOT)
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "experiment.json").write_bytes(
        (ROOT / "configs" / "experiment.json").read_bytes()
    )

    for spec in specs:
        pipe = pipelines[spec.model]
        art_file = tmp_path / spec.artifact_path
        art_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, art_file)
        art_hash = sha256_file(art_file)

        src_report_dir = ROOT / "reports" / "models" / spec.model / spec.run_id
        dst_report_dir = tmp_path / "reports" / "models" / spec.model / spec.run_id
        dst_report_dir.mkdir(parents=True, exist_ok=True)

        meta = json.loads((src_report_dir / "metadata.json").read_text("utf-8"))
        meta["artifact_sha256"] = art_hash
        (dst_report_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (dst_report_dir / "scores.csv").write_text(
            (src_report_dir / "scores.csv").read_text("utf-8"), encoding="utf-8"
        )

    (tmp_path / "reports/models/comparison.csv").write_bytes(
        (ROOT / "reports/models/comparison.csv").read_bytes()
    )
    return tmp_path, list(pipelines.values())


def test_load_model_specs_reads_locked_runs_and_marks_m4_winner() -> None:
    specs = load_model_specs(ROOT)
    assert [s.model for s in specs] == ["M1", "M2", "M3", "M4"]
    assert [s.run_id for s in specs] == [
        "m1-20261128T100841Z-eeeb6586",
        "m2-20261201T215820Z-f55a18c1",
        "m3-20261201T051944Z-e3b0c430",
        "m4-a10-20261202T043843Z-6db65b4f",
    ]
    winners = [s.model for s in specs if s.is_winner]
    assert winners == ["M4"]
    assert specs[3].validation_mae_s == pytest.approx(2.2487782557201843, rel=1e-12)


@pytest.mark.parametrize(
    ("prior", "expected"),
    [
        (0, 1.0),
        (0.0, 1.0),
        (4, 5.0),
    ],
)
def test_map_prior_tyre_laps_valid(prior: float, expected: float) -> None:
    assert map_prior_tyre_laps_to_tyre_life(prior) == pytest.approx(expected)


def test_map_prior_tyre_laps_missing_and_invalid() -> None:
    assert math.isnan(map_prior_tyre_laps_to_tyre_life(None))
    assert math.isnan(map_prior_tyre_laps_to_tyre_life(float("nan")))
    with pytest.raises(ValueError, match="không được âm"):
        map_prior_tyre_laps_to_tyre_life(-1)
    with pytest.raises(ValueError, match="hữu hạn"):
        map_prior_tyre_laps_to_tyre_life(float("inf"))


@pytest.mark.parametrize("field", ["lap_number", "stint", "prior_tyre_laps_raw"])
@pytest.mark.parametrize("value", ["3.5", "NaN", "inf", "-inf", "-1", "bad"])
def test_form_rejects_invalid_integer_fields(field, value):
    values = VALIDATION_SAMPLE_FORM_DEFAULTS.copy()
    values["prior_tyre_laps_raw"] = values.pop("prior_tyre_laps")
    values[field] = value
    result = parse_and_validate_form_inputs(**values)
    assert not result.ok
    assert ("prior_tyre_laps" if field == "prior_tyre_laps_raw" else field) in result.errors


@pytest.mark.parametrize("damage", ["missing", "schema", "duplicate", "unmatched", "split"])
def test_options_fallback_does_not_invent_train_categories(demo_root, damage):
    from f1_lap_time.demo import load_form_options

    path = demo_root / "data/processed/splits.csv"
    if damage == "missing":
        path.unlink()
    else:
        frame = pd.read_csv(path)
        if damage == "schema":
            frame = frame.drop(columns="split")
        elif damage == "duplicate":
            frame = pd.concat([frame, frame.iloc[[0]]])
        elif damage == "unmatched":
            frame.loc[0, "row_id"] = "unknown"
        else:
            frame.loc[0, "split"] = "invalid"
        frame.to_csv(path, index=False)
        meta_path = path.with_name("metadata.json")
        meta = json.loads(meta_path.read_text("utf-8"))
        meta["processed_outputs"]["splits_csv"]["sha256"] = sha256_file(path)
        meta_path.write_text(json.dumps(meta), "utf-8")
    result = load_form_options(demo_root)
    assert result["options"]["EventName"]
    assert result["train_categories"] == {}
    assert result["status"] == "unavailable"


@pytest.mark.parametrize("damage", ["missing", "schema", "unreadable"])
def test_base_options_fail_closed(demo_root, monkeypatch, damage):
    from f1_lap_time.demo import load_form_options

    path = demo_root / "data/processed/base.csv"
    if damage == "missing":
        path.unlink()
    elif damage == "schema":
        path.write_text("row_id\na\n", "utf-8")
        meta_path = path.with_name("metadata.json")
        meta = json.loads(meta_path.read_text("utf-8"))
        meta["processed_outputs"]["base_csv"]["sha256"] = sha256_file(path)
        meta_path.write_text(json.dumps(meta), "utf-8")
    else:

        def denied(*args, **kwargs):
            raise PermissionError("base.csv is unreadable")

        monkeypatch.setattr(pd, "read_csv", denied)
    result = load_form_options(demo_root)
    assert result["status"] == "unavailable"
    assert result["train_categories"] == {}
    assert result["tyre_domains"].empty


@pytest.mark.parametrize("model", ["M1", "M2", "M3", "M4"])
def test_corrupt_metadata_is_quarantined_without_new_winner(demo_root, model):
    next(demo_root.glob(f"reports/models/{model}/*/metadata.json")).write_text("{broken", "utf-8")
    errors = {}
    specs = load_model_specs(demo_root, errors=errors)
    assert list(errors) == [model]
    assert len(specs) == 3
    assert [s.model for s in specs if s.is_winner] == ([] if model == "M4" else ["M4"])


def test_blank_stint_and_tyre_keep_imputation_and_no_age_cap():
    values = VALIDATION_SAMPLE_FORM_DEFAULTS.copy()
    values.pop("prior_tyre_laps")
    result = parse_and_validate_form_inputs(**{**values, "stint": "", "prior_tyre_laps_raw": " "})
    assert result.ok
    assert math.isnan(result.row_dict["Stint"]) and math.isnan(result.row_dict["TyreLife"])
    result = parse_and_validate_form_inputs(**values, prior_tyre_laps_raw="10000")
    assert result.ok and result.row_dict["TyreLife"] == 10001


def test_release_rejects_modified_config_and_unpublished_data(demo_root):
    from f1_lap_time.data_preparation import load_prepared_data
    from f1_lap_time.demo import load_final_test_release

    winner = load_model_specs(demo_root, models=["M4"])[0]
    laps, _ = load_prepared_data(demo_root, split="test")
    path = demo_root / "configs/experiment.json"
    path.write_text("{}", "utf-8")
    with pytest.raises(ValueError, match="provenance"):
        load_final_test_release(demo_root, winner, laps)


def test_missing_m1_metadata_does_not_block_2025(demo_root):
    next(demo_root.glob("reports/models/M1/*/metadata.json")).unlink()
    app = _app()
    assert not app.exception
    assert app.metric[0].value == "92,000 s"
    app.radio(key="season").set_value(2024).run()
    app.button(key="predict").click().run()
    assert not app.exception
    assert any("M1" in message.value for message in app.warning)
    assert len(app.metric) == 3


@pytest.mark.parametrize("file", ["base.csv", "splits.csv"])
def test_broken_data_does_not_crash_app(demo_root, file):
    (demo_root / "data/processed" / file).write_text("broken\nvalue\n", "utf-8")
    app = _app()
    assert not app.exception
    assert not app.metric
    app.radio(key="season").set_value(2024).run()
    assert not app.exception


@pytest.mark.parametrize("contents", ["{broken", "[]", '{"processed_outputs": null}'])
def test_processed_metadata_damage_does_not_crash_app(demo_root, contents):
    (demo_root / "data/processed/metadata.json").write_text(contents, "utf-8")
    app = _app()
    assert not app.exception and not app.metric
    app.radio(key="season").set_value(2024).run()
    assert not app.exception


def test_changed_release_is_reverified_on_rerun(demo_root):
    app = _app()
    assert app.metric
    path = next(demo_root.glob("reports/models/M4/*/final_test_predictions.csv"))
    path.write_text("broken\n", "utf-8")
    app.run()
    assert not app.exception and not app.metric
    assert any("Chưa xác minh" in warning.value for warning in app.warning)


def test_tyre_domains_separate_train_validation_and_never_use_test():
    from f1_lap_time.demo import check_tyre_domain, observed_tyre_domains

    data = pd.DataFrame(
        {
            "EventName": ["A"] * 5,
            "Compound": ["SOFT"] * 5,
            "TyreLife": [1, 5, None, 11, 101],
            "split": ["train", "train", "train", "validation", "test"],
        }
    )
    domains = observed_tyre_domains(data)
    train = check_tyre_domain(domains, "A", "SOFT", [0, 4, 5, None], split="train")
    assert train["status"].tolist() == ["inside", "inside", "outside", "insufficient_data"]
    assert train["n_samples"].tolist() == [2] * 4
    assert (
        check_tyre_domain(domains, "A", "SOFT", [10], split="validation").iloc[0].status == "inside"
    )
    assert (
        check_tyre_domain(domains, "B", "SOFT", [1], split="train").iloc[0].status
        == "insufficient_data"
    )
    assert set(domains["split"]) == {"train", "validation"}


def test_category_warnings_use_fitted_encoders_and_model_features(tmp_path):
    from f1_lap_time.demo import category_warnings

    root, _ = _fit_synthetic_pipelines(tmp_path)
    bundles = load_verified_pipelines(root)
    row = {"EventName": "New GP", "Compound": "NEW", "Driver": "NEW", "Team": "NEW"}
    checks = category_warnings(row, bundles)
    unseen = [c for c in checks if c.status == "unseen"]
    assert len(unseen) == 11  # M1: 1, M2: 2, M3/M4: 4 each
    assert all(c.value == row[c.field] and c.handling == "all_zero" for c in unseen)
    assert {c.model for c in unseen if c.field == "Driver"} == {"M3", "M4"}
    missing = category_warnings(
        row, [LoadedModelBundle(bundles[0].spec, "missing_artifact", None, "missing")]
    )
    assert missing[0].status == "insufficient_data"
    assert "không đủ dữ liệu" in missing[0].message
    train_fallback = category_warnings(
        row,
        [LoadedModelBundle(bundles[0].spec, "missing_artifact", None, "missing")],
        {"EventName": frozenset({"Old GP"})},
    )
    assert train_fallback[0].status == "unseen" and train_fallback[0].handling == "unknown"


def test_parse_and_validate_form_inputs_cases() -> None:
    # 1. Validation sample
    res = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=False,
        stint=1,
        prior_tyre_laps_raw="4",
        driver="VER",
        team="Red Bull Racing",
    )
    assert res.ok
    assert res.row_dict is not None
    assert res.row_dict["TyreLife"] == pytest.approx(5.0)

    # 2. Tyre life = 0 -> TyreLife = 1.0
    res_zero = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=True,
        stint=1,
        prior_tyre_laps_raw="0",
        driver="VER",
        team="Red Bull Racing",
    )
    assert res_zero.ok and res_zero.row_dict is not None
    assert res_zero.row_dict["TyreLife"] == pytest.approx(1.0)

    # 3. Blank tyre life -> NaN
    res_blank = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=False,
        stint=1,
        prior_tyre_laps_raw="   ",
        driver="VER",
        team="Red Bull Racing",
    )
    assert res_blank.ok and res_blank.row_dict is not None
    assert math.isnan(res_blank.row_dict["TyreLife"])

    # 4. Negative tyre life -> validation error
    res_neg = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=False,
        stint=1,
        prior_tyre_laps_raw="-2",
        driver="VER",
        team="Red Bull Racing",
    )
    assert not res_neg.ok
    assert "prior_tyre_laps" in res_neg.errors

    # 5. Unseen category detection
    res_unseen = parse_and_validate_form_inputs(
        event_name="Madrid Grand Prix",
        lap_number=5,
        compound="HYPERSOFT",
        fresh_tyre=True,
        stint=1,
        prior_tyre_laps_raw="0",
        driver="NEW_DRV",
        team="New Racing",
        train_categories={
            "EventName": frozenset({"Bahrain Grand Prix"}),
            "Compound": frozenset({"SOFT"}),
            "Driver": frozenset({"VER"}),
            "Team": frozenset({"Red Bull Racing"}),
        },
    )
    assert res_unseen.ok
    assert len(res_unseen.unseen_notes) == 4


def test_load_verified_pipelines_rejects_hash_mismatch_and_missing(tmp_path: Path) -> None:
    specs = load_model_specs(ROOT)
    # Create wrong binary at M1 path
    bad_file = tmp_path / specs[0].artifact_path
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"corrupted-not-valid")

    bundles = load_verified_pipelines(ROOT, artifacts_root=tmp_path, specs=specs)
    assert bundles[0].status == "hash_mismatch"
    assert bundles[0].pipeline is None
    assert bundles[1].status == "missing_artifact"
    assert bundles[2].status == "missing_artifact"
    assert bundles[3].status == "missing_artifact"


def test_predict_all_models_isolates_failure_and_handles_edge_inputs(tmp_path: Path) -> None:
    synth_root, _ = _fit_synthetic_pipelines(tmp_path)
    bundles = load_verified_pipelines(synth_root)
    assert all(b.status == "ready" for b in bundles)

    # Edge inputs: tyre_life=0 (->1.0), blank (->NaN), and unseen category
    for prior_raw in ("0", ""):
        parsed = parse_and_validate_form_inputs(
            event_name="Madrid Grand Prix",
            lap_number=5,
            compound="HYPERSOFT",
            fresh_tyre=True,
            stint=2,
            prior_tyre_laps_raw=prior_raw,
            driver="NEW_DRV",
            team="Independent Team",
        )
        assert parsed.ok and parsed.row_dict is not None
        results = predict_all_models(parsed.row_dict, bundles)
        assert all(
            r.status == "ok" and r.y_pred_s is not None and np.isfinite(r.y_pred_s) for r in results
        )

    # Driver change invariance for M1/M2 vs change for M3/M4
    lap_ver = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=False,
        stint=1,
        prior_tyre_laps_raw="4",
        driver="VER",
        team="Red Bull Racing",
    ).row_dict
    lap_ham = parse_and_validate_form_inputs(
        event_name="Bahrain Grand Prix",
        lap_number=2,
        compound="SOFT",
        fresh_tyre=False,
        stint=1,
        prior_tyre_laps_raw="4",
        driver="HAM",
        team="Red Bull Racing",
    ).row_dict
    assert lap_ver is not None and lap_ham is not None
    res_ver = {r.spec.model: r.y_pred_s for r in predict_all_models(lap_ver, bundles)}
    res_ham = {r.spec.model: r.y_pred_s for r in predict_all_models(lap_ham, bundles)}
    assert res_ver["M1"] == pytest.approx(res_ham["M1"], abs=1e-12)
    assert res_ver["M2"] == pytest.approx(res_ham["M2"], abs=1e-12)
    assert res_ver["M3"] != pytest.approx(res_ham["M3"], abs=1e-6)
    assert res_ver["M4"] != pytest.approx(res_ham["M4"], abs=1e-6)

    # Partial runtime predict error: M3 fails, M1/M2/M4 still return results
    broken_bundles = [
        bundles[0],
        bundles[1],
        LoadedModelBundle(
            spec=bundles[2].spec,
            status="ready",
            pipeline=_FailingPipeline(),
            status_message="ready",
        ),
        bundles[3],
    ]
    partial_results = predict_all_models(lap_ver, broken_bundles)
    assert [r.status for r in partial_results] == ["ok", "ok", "predict_error", "ok"]


@pytest.mark.parametrize("model", ["M1", "M2", "M3", "M4"])
def test_locked_artifact_matches_validation_example(model: str) -> None:
    from f1_lap_time.demo import VALIDATION_SAMPLE_ROW_ID

    spec = next(spec for spec in load_model_specs(ROOT) if spec.model == model)
    (bundle,) = load_verified_pipelines(ROOT, specs=[spec])
    if bundle.status == "missing_artifact":
        pytest.skip(f"{model} pipeline is local; run scripts.restore_pipelines")
    assert bundle.status == "ready", bundle.status_message
    assert spec.validation_example_row_id == VALIDATION_SAMPLE_ROW_ID
    values = VALIDATION_SAMPLE_FORM_DEFAULTS.copy()
    values["prior_tyre_laps_raw"] = values.pop("prior_tyre_laps")
    validated = parse_and_validate_form_inputs(**values)
    assert validated.ok and validated.row_dict is not None
    (sample,) = predict_all_models(validated.row_dict, [bundle])
    assert sample.y_pred_s is not None and spec.validation_example_pred_s is not None
    assert abs(sample.y_pred_s - spec.validation_example_pred_s) < 1e-9


def test_final_test_threshold_uses_unrounded_error() -> None:
    from f1_lap_time.demo import final_test_metrics

    table = pd.DataFrame({"y_true": [90.0] * 4, "y_pred": [88.0, 92.0, 92.000001, 89.0]})
    result = final_test_metrics(table)
    assert result.n_laps == 4
    assert result.within_2s_count == 3
    assert result.within_2s_percent == 75.0
    assert result.mae_s == pytest.approx(1.75000025)


@pytest.mark.parametrize(
    ("prediction", "label"),
    [
        (89.0, "-1,000 s · Nhanh hơn"),
        (90.0, "0,000 s · Khớp thực tế"),
        (91.0, "+1,000 s · Chậm hơn"),
    ],
)
def test_signed_error_uses_prediction_minus_actual(prediction: float, label: str) -> None:
    from app.main import difference

    assert difference(prediction, 90.0) == label


@pytest.fixture
def demo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root, _ = _fit_synthetic_pipelines(tmp_path)
    samples = [
        ("2024_Bahrain_Grand_Prix_R_VER_2", 2024, "VER", 2, 5, 98.0, "validation"),
        ("2024_Bahrain_Grand_Prix_R_VER_3", 2024, "VER", 3, 5, 90.0, "validation"),
        ("2024_Bahrain_Grand_Prix_R_HAM_5", 2024, "HAM", 5, 6, 92.0, "validation"),
        ("2025_Bahrain_Grand_Prix_R_VER_2", 2025, "VER", 2, 5, 94.0, "test"),
        ("2025_Bahrain_Grand_Prix_R_VER_3", 2025, "VER", 3, None, 96.0, "test"),
    ]
    records = [
        {
            "row_id": row_id,
            "Year": year,
            "Session": "R",
            "EventName": "Bahrain Grand Prix",
            "EventKey": f"{year} Bahrain Grand Prix",
            "IsAccurate": True,
            "LapNumber": lap,
            "Compound": "SOFT" if age is not None else None,
            "FreshTyre": False,
            "Stint": 1 if age is not None else None,
            "TyreLife": age,
            "Driver": driver,
            "Team": "Red Bull Racing",
            "LapTimeSec": time,
            "split": split,
        }
        for row_id, year, driver, lap, age, time, split in samples
    ]
    alternative = {
        **records[0],
        "row_id": "2024_Abu_Dhabi_Grand_Prix_R_HAM_2",
        "EventName": "Abu Dhabi Grand Prix",
        "EventKey": "2024 Abu Dhabi Grand Prix",
        "Driver": "HAM",
        "Compound": "HARD",
    }
    frame = pd.DataFrame([*records, alternative])
    processed = root / "data/processed"
    processed.mkdir(parents=True)
    frame.drop(columns="split").to_csv(processed / "base.csv", index=False)
    frame[["row_id", "split"]].to_csv(processed / "splits.csv", index=False)
    outputs = {
        name + "_csv": {"sha256": sha256_file(processed / f"{name}.csv")}
        for name in ("base", "splits")
    }
    (processed / "metadata.json").write_text(json.dumps({"processed_outputs": outputs}), "utf-8")
    winner = next(spec for spec in load_model_specs(root) if spec.is_winner)
    release = root / "reports/models" / winner.model / winner.run_id
    meta_path = release / "metadata.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["processed_base_sha256"] = outputs["base_csv"]["sha256"]
    meta["processed_splits_sha256"] = outputs["splits_csv"]["sha256"]
    model_config = root / meta["model_config_path"]
    model_config.parent.mkdir(parents=True, exist_ok=True)
    model_config.write_bytes((ROOT / meta["model_config_path"]).read_bytes())
    meta_path.write_text(json.dumps(meta), "utf-8")
    csv_path = release / "final_test_predictions.csv"
    pd.DataFrame(
        {
            "row_id": [r[0] for r in samples[-2:]],
            "y_true": [94.0, 96.0],
            "y_pred": [92.0, 99.0],
            "run_id": winner.run_id,
        }
    ).to_csv(csv_path, index=False)
    (release / "final_test_summary.json").write_text(
        json.dumps(
            {
                "run_id": winner.run_id,
                "model": winner.model,
                "split": "final_test",
                "artifact_sha256": winner.artifact_sha256,
                "predictions_sha256": sha256_file(csv_path),
                "n_laps": 2,
                "mae_s": 2.5,
                "within_2s_count": 1,
                "within_2s_percent": 50.0,
            }
        ),
        "utf-8",
    )
    monkeypatch.setenv("F1_APP_REPO_ROOT", str(root))
    monkeypatch.setenv("F1_APP_ARTIFACTS_ROOT", str(root))
    return root


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=20).run()


def test_2025_real_lap_lookup_and_edits_hide_answers(demo_root: Path) -> None:
    app = _app()
    assert not app.exception
    assert app.metric[0].value == "92,000 s"
    totals = [item.value for item in app.metric[1:]]
    app.button(key="reveal").click().run()
    assert app.metric[1].value == "94,000 s"
    app.selectbox(key="lookup_lap").select(3).run()
    assert app.metric[0].value == "99,000 s"
    assert [item.value for item in app.metric[1:]] == totals
    assert app.number_input(key="input_stint").value is None
    assert app.selectbox(key="input_compound").value is None
    assert app.text_input(key="input_prior_tyre_laps").value == ""
    app.button(key="reveal").click().run()
    assert app.metric[1].value == "96,000 s"
    app.text_input(key="input_prior_tyre_laps").set_value("-2").run()
    assert any("không được âm" in error.value for error in app.error)
    assert len(app.button(key="predict").label) > 0
    assert not any(item.value in {"99,000 s", "96,000 s"} for item in app.metric)
    assert any("Vòng giả định" in item.value for item in app.subheader)
    app.text_input(key="input_prior_tyre_laps").set_value("0").run()
    app.button(key="predict").click().run()
    assert len(app.metric) == 4  # whole-test metrics and one live model
    app.button(key="restore_lap").click().run()
    assert app.metric[0].value == "99,000 s"
    assert app.text_input(key="input_prior_tyre_laps").value == ""


def test_2024_lookup_partial_models_and_stale_predictions(demo_root: Path) -> None:
    specs = load_model_specs(demo_root)
    (demo_root / specs[1].artifact_path).unlink()
    app = _app()
    app.radio(key="season").set_value(2024).run()
    assert app.selectbox(key="lookup_driver").value == "VER"
    app.selectbox(key="lookup_driver").select("HAM").run()
    assert app.selectbox(key="lookup_lap").options == ["5"]
    assert app.selectbox(key="input_driver").value == "HAM"
    app.button(key="reveal").click().run()
    assert app.metric[0].value == "92,000 s"
    app.button(key="predict").click().run()
    assert not app.exception
    assert any("M2" in message.value for message in app.warning)
    assert len(app.metric) == 4
    app.selectbox(key="lookup_driver").select("VER").run()
    assert app.selectbox(key="lookup_lap").options == ["2", "3"]
    assert not app.metric
    app.button(key="predict").click().run()
    assert len(app.metric) == 3
    app.selectbox(key="input_driver").select("HAM").run()
    assert not app.metric
    assert any("Vòng giả định" in item.value for item in app.subheader)


def test_missing_published_file_keeps_2024_available(demo_root: Path) -> None:
    next(demo_root.glob("reports/models/M4/*/final_test_predictions.csv")).unlink()
    app = _app()
    assert any("đang chờ bàn giao" in message.value for message in app.warning)
    assert not app.metric
    app.button(key="show_2024").click().run()
    assert app.radio(key="season").value == 2024
    assert app.selectbox(key="input_event_name").value == "Bahrain Grand Prix"


def test_changing_season_opens_its_sample_after_looking_up_another_event(demo_root: Path) -> None:
    app = _app()
    app.radio(key="season").set_value(2024).run()
    app.selectbox(key="lookup_event").select("Abu Dhabi Grand Prix").run()
    assert app.selectbox(key="lookup_driver").options == ["HAM"]
    assert app.selectbox(key="input_event_name").value == "Abu Dhabi Grand Prix"
    app.radio(key="season").set_value(2025).run()
    assert app.selectbox(key="input_event_name").value == "Bahrain Grand Prix"
    app.radio(key="season").set_value(2024).run()
    assert app.selectbox(key="input_event_name").value == "Bahrain Grand Prix"
    assert app.selectbox(key="input_driver").value == "VER"


def test_tyre_charts_match_filtered_rows_and_shared_prediction_tooltip(demo_root: Path) -> None:
    from app.main import actual_age_chart, prediction_age_chart
    from f1_lap_time.data_preparation import load_prepared_data
    from f1_lap_time.demo import observed_tyre_trend, predict_tyre_trend

    frame, _ = load_prepared_data(demo_root, split="validation")
    extra = frame.iloc[[0]].assign(TyreLife=float("nan"), LapTimeSec=1000.0)
    mixed = pd.concat([frame, extra, frame.iloc[[0]].assign(Compound="HARD", LapTimeSec=1010.0)])
    actual = observed_tyre_trend(mixed, "Bahrain Grand Prix", "SOFT")
    assert actual.to_dict("records") == [
        {"age": 4.0, "median_s": 94.0, "n_laps": 2},
        {"age": 5.0, "median_s": 92.0, "n_laps": 1},
    ]
    assert observed_tyre_trend(frame, "Bahrain Grand Prix", "WET").empty
    spec = actual_age_chart(actual).to_dict()
    assert [t["field"] for t in spec["encoding"]["tooltip"]] == ["age", "median_s", "n_laps"]
    row = frame.iloc[0].to_dict()
    bundles = load_verified_pipelines(demo_root)
    trend, failures = predict_tyre_trend(row, bundles, [0, 4, 8])
    assert not failures
    assert trend["M1"].nunique() == 1
    assert row["TyreLife"] == 5
    direct = predict_all_models(row, bundles)
    for result in direct:
        assert trend.loc[1, result.spec.model] == result.y_pred_s
    spec = prediction_age_chart(trend).to_dict()
    assert [t["field"] for t in spec["layer"][-1]["encoding"]["tooltip"]] == [
        "age",
        "M1",
        "M2",
        "M3",
        "M4",
    ]


def test_release_join_uses_row_id_and_rejects_bad_keys(demo_root):
    from f1_lap_time.data_preparation import load_prepared_data
    from f1_lap_time.demo import load_final_test_release

    laps, _ = load_prepared_data(demo_root, split="test")
    winner = load_model_specs(demo_root, models=["M4"])[0]
    joined, _ = load_final_test_release(demo_root, winner, laps.iloc[::-1])
    assert joined.loc["2025_Bahrain_Grand_Prix_R_VER_2", "y_pred"] == 92
    assert joined.loc["2025_Bahrain_Grand_Prix_R_VER_3", "y_pred"] == 99
    for broken in [
        pd.concat([laps.iloc[[0]], laps.iloc[[0]]]),
        laps.assign(row_id=["bad", "other"]),
        laps.assign(LapTimeSec=0),
    ]:
        with pytest.raises(ValueError):
            load_final_test_release(demo_root, winner, broken)


def test_filtered_metrics_and_residuals_are_full_precision():
    from f1_lap_time.demo_analysis import filtered_final

    data = pd.DataFrame(
        {
            "EventName": ["A", "A", "B"],
            "LapTimeSec": [90.0, 90.0, 90.0],
            "y_pred": [88.0, 93.000001, 200.0],
        }
    )
    frame, metrics = filtered_final(data, "A")
    assert frame.residual_s.tolist() == pytest.approx([-2, 3.000001])
    assert metrics == pytest.approx({"n_laps": 2, "median_s": 2.5000005, "p90_s": 2.9000009})
    empty, missing = filtered_final(data, "missing")
    assert empty.empty and missing["median_s"] is None and missing["p90_s"] is None


def test_official_report_tables_and_coefficient_units(tmp_path):
    import shutil

    from f1_lap_time.demo_analysis import (
        alpha_reports,
        category_contrast,
        coefficient_tables,
        comparison_table,
        event_comparison,
        event_table,
    )

    specs = load_model_specs(ROOT)
    table, errors = comparison_table(ROOT, specs)
    assert not errors and len(table) == 8
    assert set(table.split) == {"train", "validation"}
    numeric, categorical = coefficient_tables(ROOT, specs[-1])
    lap = numeric.set_index("feature").loc["LapNumber"]
    assert lap.seconds_per_unit == pytest.approx(-0.45789006741086585 / 18.10840868213811)
    assert category_contrast(categorical, "Compound", "SOFT", "HARD") == pytest.approx(
        -category_contrast(categorical, "Compound", "HARD", "SOFT")
    )
    events = event_table(ROOT, specs[-1])
    assert set(events.train_status) == {"Đã gặp trong train", "Chưa gặp trong train"}
    contrast = event_comparison(ROOT, specs[-1], specs[-2])
    assert contrast.scope.eq("event").all()
    sweep, summary = alpha_reports(ROOT, specs[-1])
    assert len(sweep) == 8 and sweep.loc[sweep.selected, "alpha"].tolist() == [10.0]
    shutil.copytree(ROOT / "reports/models/M4", tmp_path / "reports/models/M4")
    path = tmp_path / "reports/models/M4/alpha_sweep.csv"
    data = pd.read_csv(path)
    pd.concat([data, data.iloc[[0]].assign(run_id="old-run", val_mae_s=0.0)]).to_csv(
        path, index=False
    )
    official, _ = alpha_reports(tmp_path, specs[-1])
    assert len(official) == len(summary["candidates"]) and "old-run" not in official.run_id.tolist()
    coef_path = tmp_path / "reports/models/M4" / specs[-1].run_id / "scaler_statistics.csv"
    scales = pd.read_csv(coef_path)
    scales.loc[0, "train_std"] = 0
    scales.to_csv(coef_path, index=False)
    with pytest.raises(ValueError, match="scale"):
        coefficient_tables(tmp_path, specs[-1])


def test_pair_and_compound_sweeps_use_actual_pipelines(demo_root):
    from f1_lap_time.data_preparation import load_prepared_data
    from f1_lap_time.demo import load_form_options
    from f1_lap_time.demo_analysis import driver_pairs, lap_compound_sweep, predict_contrast

    laps, _ = load_prepared_data(demo_root, split="validation")
    pairs = driver_pairs(laps, "Bahrain Grand Prix")
    assert pairs == [("HAM", "Red Bull Racing"), ("VER", "Red Bull Racing")]
    bundles = load_verified_pipelines(demo_root)
    context = load_form_options(demo_root)
    row = laps.iloc[0].to_dict()
    points, failed, _ = predict_contrast(
        row, bundles, {"Driver": "VER"}, {"Driver": "HAM"}, context
    )
    assert not failed
    assert points.set_index("model").loc[["M1", "M2"], "delta_s"].to_numpy() == pytest.approx(
        [0, 0], abs=1e-12
    )
    for point in points.itertuples():
        assert point.delta_s == point.prediction_B_s - point.prediction_A_s
    data, failed, _ = lap_compound_sweep(row, bundles, ("SOFT", "HARD"), [2, 15, 30], context)
    assert not failed
    assert np.max(np.abs(data.loc[data.model.eq("M1"), "delta_s"])) < 1e-12
    for model in ["M2", "M3", "M4"]:
        values = data.loc[data.model.eq(model), "delta_s"].to_numpy()
        assert values == pytest.approx(np.repeat(values[0], 3), abs=1e-12)


def test_age_sweep_uses_pair_and_current_input_without_test():
    from f1_lap_time.demo import observed_tyre_domains
    from f1_lap_time.demo_analysis import sweep_ages

    laps = pd.DataFrame(
        {
            "split": ["train", "validation", "test", "train"],
            "EventName": ["A", "A", "A", "B"],
            "Compound": ["SOFT"] * 4,
            "TyreLife": [6, 9, 1001, 2001],
        }
    )
    row = {"EventName": "A", "Compound": "SOFT", "TyreLife": 21}
    ages = sweep_ages(row, observed_tyre_domains(laps))
    assert 20 in ages and max(ages) == 23
    row["TyreLife"] = float("nan")
    assert max(sweep_ages(row, observed_tyre_domains(laps))) == 11


def test_app_warnings_are_visible_and_do_not_block_prediction(demo_root):
    app = _app()
    app.radio(key="season").set_value(2024).run()
    # No train rows in this fixture: distinguish unknown coverage from a seen label.
    assert any("không đủ dữ liệu train" in w.value for w in app.warning)
    app.text_input(key="input_prior_tyre_laps").set_value("100").run()
    assert any("ngoại suy" in w.value for w in app.warning)
    # AppTest does not yet model accept_new_options; add the typed option to its widget state.
    app.selectbox(key="input_driver").options.append("NEW_DRIVER")
    app.selectbox(key="input_driver").select("NEW_DRIVER").run()
    app.button(key="predict").click().run()
    assert not app.exception and len(app.metric) == 4
    assert any("handle_unknown='ignore'" in w.value for w in app.warning)
    app.text_input(key="input_prior_tyre_laps").set_value("").run()
    assert not app.metric
    assert any("không đủ dữ liệu để kiểm tra đầu vào" in w.value for w in app.warning)


def test_app_analysis_sections_handle_missing_reports(demo_root):
    app = _app()
    app.checkbox(key="final_analysis").check().run()
    assert not app.exception
    assert any(item.label == "P90 |error| sau lọc (s)" for item in app.metric)
    app.radio(key="season").set_value(2024).run()
    for section in [
        "So sánh M1–M4",
        "Sai số theo chặng",
        "Hệ số M4 và α",
        "Hai tay đua",
        "LapNumber × Compound",
    ]:
        app.selectbox(key="analysis_section").select(section).run()
        assert not app.exception, section
    app.selectbox(key="analysis_section").select("Hai tay đua").run()
    app.button[-1].click().run()
    assert not app.exception


def test_encoder_rejection_keeps_category_explanation(demo_root):
    bundles = load_verified_pipelines(demo_root)
    m4 = bundles[-1]
    encoder = (
        m4.pipeline.named_steps["preprocess"]
        .named_transformers_["categorical"]
        .named_steps["onehotencoder"]
    )
    encoder.handle_unknown = "error"
    values = VALIDATION_SAMPLE_FORM_DEFAULTS.copy()
    values["prior_tyre_laps_raw"] = values.pop("prior_tyre_laps")
    values["driver"] = "NEW_DRIVER"
    row = parse_and_validate_form_inputs(**values).row_dict
    result = predict_all_models(row, [m4])[0]
    assert result.status == "predict_error"
    check = next(c for c in result.category_checks if c.field == "Driver")
    assert check.status == "unseen" and check.handling == "error"
    assert "toàn bộ số 0" not in check.message


def test_preliminary_unseen_warning_yields_to_fitted_encoder(demo_root):
    # Move the alternate event to train: its labels are a deliberately incomplete fallback.
    path = demo_root / "data/processed/splits.csv"
    data = pd.read_csv(path)
    mask = data.row_id.str.contains("Abu_Dhabi")
    data.loc[mask, "split"] = "train"
    data.loc[mask, "row_id"] = data.loc[mask, "row_id"].str.replace("2024", "2023")
    data.to_csv(path, index=False)
    base_path = path.with_name("base.csv")
    base = pd.read_csv(base_path)
    mask = base.row_id.str.contains("Abu_Dhabi")
    base.loc[mask, "Year"] = 2023
    base.loc[mask, "row_id"] = base.loc[mask, "row_id"].str.replace("2024", "2023")
    base.loc[mask, "EventKey"] = "2023 Abu Dhabi Grand Prix"
    base.to_csv(base_path, index=False)
    metadata = path.with_name("metadata.json")
    meta = json.loads(metadata.read_text("utf-8"))
    meta["processed_outputs"]["splits_csv"]["sha256"] = sha256_file(path)
    meta["processed_outputs"]["base_csv"]["sha256"] = sha256_file(base_path)
    metadata.write_text(json.dumps(meta), "utf-8")
    m4_meta = next(demo_root.glob("reports/models/M4/*/metadata.json"))
    meta = json.loads(m4_meta.read_text("utf-8"))
    meta["processed_splits_sha256"] = sha256_file(path)
    meta["processed_base_sha256"] = sha256_file(base_path)
    m4_meta.write_text(json.dumps(meta), "utf-8")
    app = _app()
    app.radio(key="season").set_value(2024).run()
    assert any("EventName" in w.value and "nhãn mới" in w.value for w in app.warning)
    app.button(key="predict").click().run()
    assert not app.exception
    # All fitted encoders have seen Bahrain; fallback must not override categories_.
    assert not any("EventName" in w.value and "nhãn mới" in w.value for w in app.warning)


def test_real_reports_render_and_final_analysis_handles_all_21782_laps(monkeypatch):
    monkeypatch.setenv("F1_APP_REPO_ROOT", str(ROOT))
    monkeypatch.setenv("F1_APP_ARTIFACTS_ROOT", str(ROOT))
    if not (ROOT / "data/processed/base.csv").exists():
        pytest.skip("Prepared data is local; run scripts.prepare_data")
    app = _app()
    app.checkbox(key="final_analysis").check().run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Số vòng sau bộ lọc") == "21782"
    app.radio(key="season").set_value(2024).run()
    for section in ["So sánh M1–M4", "Sai số theo chặng", "Hệ số M4 và α"]:
        app.selectbox(key="analysis_section").select(section).run()
        assert not app.exception
        assert not any("Không đọc/xác minh" in w.value for w in app.warning)


def test_exploration_views_render_successful_pipeline_charts(demo_root):
    def plotted_rows(app, mark_type):
        (chart,) = app.get("vega_lite_chart")
        spec = json.loads(chart.proto.spec)
        layer = next(layer for layer in spec["layer"] if layer["mark"]["type"] == mark_type)
        dataset_name = layer["data"]["name"]
        dataset = next(entry for entry in chart.proto.datasets if entry.name == dataset_name)
        return pa.ipc.open_stream(dataset.data.data).read_all().to_pandas()

    # UI fixture only: add a second observed compound in memory without changing release files.
    script = f"""
import pandas as pd
from pathlib import Path
from f1_lap_time.data_preparation import load_prepared_data
from f1_lap_time.demo import load_verified_pipelines, load_form_options
from f1_lap_time.demo_views import exploration_view
root = Path({str(demo_root)!r})
laps, _ = load_prepared_data(root, split="validation")
row = laps.iloc[0].to_dict()
laps = pd.concat([laps, laps.iloc[[0]].assign(Compound="HARD")], ignore_index=True)
exploration_view(laps, row, load_verified_pipelines(root), load_form_options(root), "LapNumber × Compound")
"""
    app = AppTest.from_string(script).run()
    for model in ["M1", "M2", "M3", "M4"]:
        app.selectbox[0].select(model).run()
        app.button[0].click().run()
        assert not app.exception, model
        assert len(app.dataframe) == 1
        points = app.dataframe[0].value
        assert {"prediction_A_s", "prediction_B_s", "delta_s"}.issubset(points.columns)
        lines = plotted_rows(app, "line").pivot(
            index="LapNumber", columns="compound", values="seconds"
        )
        for selector, prediction in [(1, "prediction_A_s"), (2, "prediction_B_s")]:
            expected = points.set_index("LapNumber")[prediction]
            pd.testing.assert_series_equal(
                lines[app.selectbox[selector].value], expected, check_names=False
            )
        assert points.delta_s.to_numpy() == pytest.approx(
            np.repeat(points.delta_s.iloc[0], len(points)), abs=1e-12
        )
    app = AppTest.from_string(script.replace('"LapNumber × Compound")', '"Hai tay đua")')).run()
    # Pick the fixture event with two actual teammates.
    app.selectbox[0].select("Bahrain Grand Prix").run()
    app.button[0].click().run()
    assert not app.exception
    points = app.dataframe[0].value.set_index("model")
    dots = plotted_rows(app, "point").set_index("model")
    assert set(dots.index) == {"M1", "M2", "M3", "M4"}
    pd.testing.assert_series_equal(dots.delta_s, points.delta_s)
    assert points.loc[["M1", "M2"], "delta_s"].to_numpy() == pytest.approx([0, 0], abs=1e-12)


def test_extrapolation_background_matches_pair_train_bounds():
    from app.main import prediction_age_chart
    from f1_lap_time.demo import check_tyre_domain

    frame = pd.DataFrame({"age": [0, 3, 8], "M1": [90.0, 90.0, 90.0]})
    domains = pd.DataFrame(
        {
            "EventName": ["A"],
            "Compound": ["SOFT"],
            "split": ["train"],
            "min_age": [1.0],
            "max_age": [4.0],
            "n_samples": [2],
        }
    )
    frame.attrs["tyre_domain_checks"] = {
        "train": check_tyre_domain(domains, "A", "SOFT", frame.age, split="train").to_dict(
            "records"
        )
    }
    spec = prediction_age_chart(frame).to_dict()

    def marks(node):
        if "mark" in node:
            yield node
        for child in node.get("layer", []):
            yield from marks(child)

    layers = list(marks(spec))
    bands = next(layer for layer in layers if layer["mark"]["type"] == "rect")
    assert spec["datasets"][bands["data"]["name"]] == [
        {"start": 0, "end": 1.0},
        {"start": 4.0, "end": 8},
    ]
    assert any(layer["mark"].get("strokeDash") == [3, 3] for layer in layers)
