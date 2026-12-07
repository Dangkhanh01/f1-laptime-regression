"""Shared model loading, validation, and inference helpers for the F1-07 Streamlit demo."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from f1_lap_time.evaluation import read_predictions
from f1_lap_time.protocol import sha256_file

DEFAULT_EVENT_OPTIONS: tuple[str, ...] = (
    "Abu Dhabi Grand Prix",
    "Australian Grand Prix",
    "Austrian Grand Prix",
    "Azerbaijan Grand Prix",
    "Bahrain Grand Prix",
    "Belgian Grand Prix",
    "British Grand Prix",
    "Canadian Grand Prix",
    "Chinese Grand Prix",
    "Dutch Grand Prix",
    "Emilia Romagna Grand Prix",
    "French Grand Prix",
    "Hungarian Grand Prix",
    "Italian Grand Prix",
    "Japanese Grand Prix",
    "Las Vegas Grand Prix",
    "Mexico City Grand Prix",
    "Miami Grand Prix",
    "Monaco Grand Prix",
    "Qatar Grand Prix",
    "Saudi Arabian Grand Prix",
    "Singapore Grand Prix",
    "Spanish Grand Prix",
    "São Paulo Grand Prix",
    "United States Grand Prix",
)

DEFAULT_COMPOUND_OPTIONS: tuple[str, ...] = (
    "SOFT",
    "MEDIUM",
    "HARD",
    "INTERMEDIATE",
    "WET",
)

DEFAULT_DRIVER_OPTIONS: tuple[str, ...] = (
    "ALB",
    "ALO",
    "BEA",
    "BOT",
    "COL",
    "DEV",
    "DOO",
    "GAS",
    "HAM",
    "HUL",
    "LAT",
    "LAW",
    "LEC",
    "MAG",
    "MSC",
    "NOR",
    "OCO",
    "PER",
    "PIA",
    "RIC",
    "RUS",
    "SAI",
    "SAR",
    "STR",
    "TSU",
    "VER",
    "VET",
    "ZHO",
)

DEFAULT_TEAM_OPTIONS: tuple[str, ...] = (
    "Alfa Romeo",
    "AlphaTauri",
    "Alpine",
    "Aston Martin",
    "Ferrari",
    "Haas F1 Team",
    "Kick Sauber",
    "McLaren",
    "Mercedes",
    "RB",
    "Red Bull Racing",
    "Williams",
)

TRAIN_UNSEEN_VALIDATION_LABELS: dict[str, frozenset[str]] = {
    "EventName": frozenset({"Chinese Grand Prix"}),
    "Compound": frozenset(),
    "Driver": frozenset({"BEA", "COL", "DOO"}),
    "Team": frozenset({"Kick Sauber", "RB"}),
}

VALIDATION_SAMPLE_ROW_ID = "2024_Bahrain_Grand_Prix_R_VER_2"

VALIDATION_SAMPLE_FORM_DEFAULTS: dict[str, Any] = {
    "event_name": "Bahrain Grand Prix",
    "lap_number": 2,
    "compound": "SOFT",
    "fresh_tyre": False,
    "stint": 1,
    "prior_tyre_laps": "4",
    "driver": "VER",
    "team": "Red Bull Racing",
}


@dataclass(frozen=True)
class LockedRunDefinition:
    """Static definition of each locked F1-06 handoff run."""

    model: str
    run_id: str
    short_title: str
    algorithm_label: str
    feature_group_summary: str
    added_features_label: str
    recovery_guide: str


LOCKED_RUN_DEFINITIONS: tuple[LockedRunDefinition, ...] = (
    LockedRunDefinition(
        model="M1",
        run_id="m1-20261128T100841Z-eeeb6586",
        short_title="M1 · OLS Cơ sở",
        algorithm_label="OLS (LinearRegression, drop='first')",
        feature_group_summary="EventName, LapNumber",
        added_features_label="Mốc cơ sở: Chặng đua + Số vòng",
        recovery_guide="uv run python -m scripts.train_m1 (xác minh SHA-256 trước khi đặt vào artifacts/M1/)",
    ),
    LockedRunDefinition(
        model="M2",
        run_id="m2-20261201T215820Z-f55a18c1",
        short_title="M2 · OLS Lốp & Stint",
        algorithm_label="OLS (LinearRegression, drop='first')",
        feature_group_summary="EventName, LapNumber, Compound, FreshTyre, Stint, TyreLife",
        added_features_label="+ Nhóm lốp & stint (4 biến)",
        recovery_guide="Khôi phục từ commit 1b8d7d9 theo mục Bàn giao M2 trong docs/tasks/F1-06-models-evaluation.md",
    ),
    LockedRunDefinition(
        model="M3",
        run_id="m3-20261201T051944Z-e3b0c430",
        short_title="M3 · OLS Tay đua & Đội",
        algorithm_label="OLS (LinearRegression, drop='first')",
        feature_group_summary="8 đặc trưng (thêm Driver, Team)",
        added_features_label="+ Tay đua & Đội đua (2 biến)",
        recovery_guide="Khôi phục từ commit a9a49cf hoặc nhận binary gốc từ Khang (docs/tasks/F1-06-models-evaluation.md)",
    ),
    LockedRunDefinition(
        model="M4",
        run_id="m4-a10-20261202T043843Z-6db65b4f",
        short_title="M4 · Ridge (alpha=10)",
        algorithm_label="Ridge (alpha=10.0, drop=None)",
        feature_group_summary="Đủ 8 đặc trưng với chuẩn hóa L2",
        added_features_label="Đủ 8 biến + Ridge alpha=10",
        recovery_guide="Khôi phục từ commit 355d867 hoặc nhận binary gốc từ Danh (reports/models/M4/README.md)",
    ),
)


@dataclass(frozen=True)
class ModelRunSpec:
    """Loaded metadata and validation metrics for one locked F1-06 model run."""

    model: str
    run_id: str
    short_title: str
    algorithm_label: str
    feature_group_summary: str
    added_features_label: str
    recovery_guide: str
    features_list: tuple[str, ...]
    artifact_path: Path
    artifact_sha256: str
    validation_mae_s: float
    validation_rmse_s: float
    validation_r2: float
    train_mae_s: float
    validation_example_row_id: str
    validation_example_pred_s: float | None
    is_winner: bool


@dataclass(frozen=True)
class LoadedModelBundle:
    """Verification and loading state for one model pipeline."""

    spec: ModelRunSpec
    status: str  # "ready" | "missing_artifact" | "hash_mismatch" | "load_error"
    pipeline: Any | None
    status_message: str
    actual_sha256: str | None = None


@dataclass(frozen=True)
class FormValidationResult:
    """Validated user form inputs mapped to raw model columns."""

    ok: bool
    errors: dict[str, str]
    row_dict: dict[str, Any] | None
    prior_tyre_laps: float | None
    mapped_tyre_life: float | None
    unseen_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelPredictionResult:
    """Prediction outcome for a single model on the submitted lap."""

    spec: ModelRunSpec
    status: str  # "ok" | "missing_artifact" | "hash_mismatch" | "load_error" | "predict_error"
    y_pred_s: float | None
    message: str


def _resolve_winner_model(
    rows: list[dict[str, Any]],
    *,
    tie_threshold_s: float = 0.005,
) -> str:
    """Pick the winning model using F1-06 unrounded validation MAE & tie-breaking rules."""
    min_mae = min(r["validation_mae_s"] for r in rows)
    mae_tied = [r for r in rows if r["validation_mae_s"] - min_mae <= tie_threshold_s]
    if len(mae_tied) == 1:
        return str(mae_tied[0]["model"])
    min_rmse = min(r["validation_rmse_s"] for r in mae_tied)
    rmse_tied = [r for r in mae_tied if r["validation_rmse_s"] - min_rmse <= tie_threshold_s]
    if len(rmse_tied) == 1:
        return str(rmse_tied[0]["model"])
    winner = min(rmse_tied, key=lambda r: len(r["features_list"]))
    return str(winner["model"])


def load_model_specs(repo_root: Path | str | None = None) -> list[ModelRunSpec]:
    """Read the locked F1-06 model metadata and the released validation table."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    exp_cfg_path = root / "configs" / "experiment.json"
    tie_threshold_s = 0.005
    if exp_cfg_path.is_file():
        exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
        tie_threshold_s = float(
            exp_cfg.get("evaluation", {})
            .get("model_selection", {})
            .get("tie_breaking_threshold_seconds", 0.005)
        )

    raw_rows: list[dict[str, Any]] = []
    for defn in LOCKED_RUN_DEFINITIONS:
        run_dir = root / "reports" / "models" / defn.model / defn.run_id
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        scores_df = pd.read_csv(run_dir / "scores.csv")
        if meta.get("model") != defn.model or meta.get("run_id") != defn.run_id:
            raise ValueError(
                f"Metadata mismatch in {run_dir}: expected {defn.model}/{defn.run_id}, "
                f"got {meta.get('model')}/{meta.get('run_id')}"
            )
        scores_by_split = scores_df.set_index("split")
        val_row = scores_by_split.loc["validation"]
        train_row = scores_by_split.loc["train"]
        val_example = meta.get("validation_example", {})

        raw_rows.append(
            {
                "defn": defn,
                "features_list": tuple(meta["features_list"]),
                "artifact_path": Path(meta["artifact_path"]),
                "artifact_sha256": str(meta["artifact_sha256"]),
                "validation_mae_s": float(val_row["mae_s"]),
                "validation_rmse_s": float(val_row["rmse_s"]),
                "validation_r2": float(val_row["r2"]),
                "train_mae_s": float(train_row["mae_s"]),
                "validation_example_row_id": str(val_example.get("row_id", "")),
                "validation_example_pred_s": (
                    float(val_example["y_pred_s"]) if "y_pred_s" in val_example else None
                ),
            }
        )

    winner_input = [
        {
            "model": row["defn"].model,
            "validation_mae_s": row["validation_mae_s"],
            "validation_rmse_s": row["validation_rmse_s"],
            "features_list": row["features_list"],
        }
        for row in raw_rows
    ]
    winner_model = _resolve_winner_model(winner_input, tie_threshold_s=tie_threshold_s)
    comparison_path = root / "reports" / "models" / "comparison.csv"
    if comparison_path.is_file():
        comparison = pd.read_csv(comparison_path)
        validation = comparison.loc[comparison["split"].eq("validation")]
        published_runs = list(zip(validation["model"], validation["run_id"], strict=True))
        expected_runs = [(run.model, run.run_id) for run in LOCKED_RUN_DEFINITIONS]
        if sorted(published_runs) != expected_runs:
            raise ValueError("Validation comparison differs from the locked model runs")
        winners = validation.loc[validation["validation_winner"].eq(True), "model"].tolist()
        if winners != [winner_model]:
            raise ValueError("Validation winner differs from the locked model scores")
        by_model = validation.set_index("model")
        for row in raw_rows:
            published = by_model.loc[row["defn"].model]
            for column, field in (
                ("mae_s", "validation_mae_s"),
                ("rmse_s", "validation_rmse_s"),
                ("r2", "validation_r2"),
            ):
                if not math.isclose(row[field], published[column], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Validation metric {column} differs for {published.name}")
                row[field] = float(published[column])
        winner_model = winners[0]

    specs: list[ModelRunSpec] = []
    for row in raw_rows:
        defn = row["defn"]
        specs.append(
            ModelRunSpec(
                model=defn.model,
                run_id=defn.run_id,
                short_title=defn.short_title,
                algorithm_label=defn.algorithm_label,
                feature_group_summary=defn.feature_group_summary,
                added_features_label=defn.added_features_label,
                recovery_guide=defn.recovery_guide,
                features_list=row["features_list"],
                artifact_path=row["artifact_path"],
                artifact_sha256=row["artifact_sha256"],
                validation_mae_s=row["validation_mae_s"],
                validation_rmse_s=row["validation_rmse_s"],
                validation_r2=row["validation_r2"],
                train_mae_s=row["train_mae_s"],
                validation_example_row_id=row["validation_example_row_id"],
                validation_example_pred_s=row["validation_example_pred_s"],
                is_winner=(defn.model == winner_model),
            )
        )
    return specs


def load_verified_pipelines(
    repo_root: Path | str | None = None,
    *,
    artifacts_root: Path | str | None = None,
    specs: list[ModelRunSpec] | None = None,
) -> list[LoadedModelBundle]:
    """Verify artifact path and SHA-256 against metadata before loading each pipeline."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    art_root = Path(artifacts_root) if artifacts_root else root
    resolved_specs = specs if specs is not None else load_model_specs(root)
    bundles: list[LoadedModelBundle] = []

    for spec in resolved_specs:
        artifact_file = art_root / spec.artifact_path
        if not artifact_file.is_file():
            bundles.append(
                LoadedModelBundle(
                    spec=spec,
                    status="missing_artifact",
                    pipeline=None,
                    status_message=(
                        f"Thiếu file pipeline tại {spec.artifact_path.as_posix()}. "
                        f"Hướng dẫn: {spec.recovery_guide}."
                    ),
                )
            )
            continue

        try:
            actual_hash = sha256_file(artifact_file)
        except OSError:
            bundles.append(
                LoadedModelBundle(spec, "load_error", None, "Không đọc được file pipeline.")
            )
            continue
        if actual_hash != spec.artifact_sha256:
            bundles.append(
                LoadedModelBundle(
                    spec=spec,
                    status="hash_mismatch",
                    pipeline=None,
                    actual_sha256=actual_hash,
                    status_message=(
                        f"SHA-256 của {spec.artifact_path.as_posix()} không khớp metadata "
                        f"(nhận {actual_hash[:12]}..., kỳ vọng {spec.artifact_sha256[:12]}...). "
                        "Không nạp binary sai hash."
                    ),
                )
            )
            continue

        try:
            pipeline = joblib.load(artifact_file)
        except Exception as exc:  # noqa: BLE001 - report load failure cleanly per model
            bundles.append(
                LoadedModelBundle(
                    spec=spec,
                    status="load_error",
                    pipeline=None,
                    actual_sha256=actual_hash,
                    status_message=f"Nạp pipeline thất bại ({type(exc).__name__}): {exc}",
                )
            )
            continue

        bundles.append(
            LoadedModelBundle(
                spec=spec,
                status="ready",
                pipeline=pipeline,
                actual_sha256=actual_hash,
                status_message="Đã xác minh SHA-256 và sẵn sàng dự đoán.",
            )
        )

    return bundles


def load_form_options(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Load dropdown options from prepared train+validation data without reading final_test."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    base_csv = root / "data" / "processed" / "base.csv"
    splits_csv = root / "data" / "processed" / "splits.csv"

    if base_csv.is_file() and splits_csv.is_file():
        base_df = pd.read_csv(
            base_csv,
            usecols=["row_id", "EventName", "Compound", "Driver", "Team"],
            keep_default_na=False,
            na_values=[""],
        )
        splits_df = pd.read_csv(
            splits_csv,
            usecols=["row_id", "split"],
            keep_default_na=False,
            na_values=[""],
        )
        merged = base_df.merge(splits_df, on="row_id", how="inner")
        in_scope = merged[merged["split"].isin(["train", "validation"])]
        train_only = merged[merged["split"] == "train"]

        options: dict[str, list[str]] = {}
        train_categories: dict[str, frozenset[str]] = {}
        for col in ("EventName", "Compound", "Driver", "Team"):
            all_vals = sorted(in_scope[col].dropna().astype(str).unique().tolist())
            train_vals = frozenset(train_only[col].dropna().astype(str).unique().tolist())
            options[col] = all_vals
            train_categories[col] = train_vals
        return {"options": options, "train_categories": train_categories}

    fallback_options = {
        "EventName": list(DEFAULT_EVENT_OPTIONS),
        "Compound": list(DEFAULT_COMPOUND_OPTIONS),
        "Driver": list(DEFAULT_DRIVER_OPTIONS),
        "Team": list(DEFAULT_TEAM_OPTIONS),
    }
    fallback_train = {
        col: frozenset(vals) - TRAIN_UNSEEN_VALIDATION_LABELS.get(col, frozenset())
        for col, vals in fallback_options.items()
    }
    return {"options": fallback_options, "train_categories": fallback_train}


def map_prior_tyre_laps_to_tyre_life(prior_laps: float | None) -> float:
    """Convert prior tyre laps completed before this lap into raw TyreLife.

    Rules:
    - Blank / None -> NaN (pipeline imputes TyreLife_start using train median)
    - 0 -> 1.0 (pipeline subtracts 1.0 -> TyreLife_start = 0.0)
    - Valid x > 0 -> x + 1.0
    - Negative or non-finite -> ValueError
    """
    if prior_laps is None or (isinstance(prior_laps, float) and math.isnan(prior_laps)):
        return float("nan")
    val = float(prior_laps)
    if not math.isfinite(val):
        raise ValueError("Số vòng bộ lốp đã chạy trước vòng này phải là số hữu hạn.")
    if val < 0:
        raise ValueError(
            "Số vòng bộ lốp đã chạy trước vòng này không được âm (nhập >= 0 hoặc để trống)."
        )
    if val == 0.0:
        return 1.0
    return val + 1.0


def parse_and_validate_form_inputs(
    *,
    event_name: str | None,
    lap_number: int | float | str | None,
    compound: str | None,
    fresh_tyre: bool | None,
    stint: int | float | str | None,
    prior_tyre_laps_raw: str | int | float | None,
    driver: str | None,
    team: str | None,
    train_categories: dict[str, frozenset[str]] | None = None,
) -> FormValidationResult:
    """Validate all eight form inputs and map them to a single-row model input dictionary."""
    errors: dict[str, str] = {}

    def _clean_cat(value: str | None, field_key: str, label: str) -> str:
        text = "" if value is None else str(value).strip()
        if not text:
            errors[field_key] = f"Vui lòng chọn hoặc nhập {label}."
        return text

    clean_event = _clean_cat(event_name, "event_name", "Chặng đua (EventName)")
    clean_compound = str(compound or "").strip()
    clean_driver = _clean_cat(driver, "driver", "Tay đua (Driver)")
    clean_team = _clean_cat(team, "team", "Đội đua (Team)")

    parsed_lap: float | None = None
    try:
        if lap_number is None or str(lap_number).strip() == "":
            raise ValueError("missing")
        parsed_lap = float(lap_number)
        if not math.isfinite(parsed_lap) or parsed_lap < 1:
            raise ValueError("range")
    except (TypeError, ValueError):
        errors["lap_number"] = "Số vòng (LapNumber) phải là số hữu hạn từ 1 trở lên."

    parsed_stint = float("nan")
    if stint is not None and str(stint).strip():
        try:
            parsed_stint = float(stint)
            if not math.isfinite(parsed_stint) or parsed_stint < 1:
                raise ValueError("range")
        except (TypeError, ValueError):
            errors["stint"] = "Số thứ tự stint (Stint) phải từ 1 trở lên hoặc để trống."

    if not isinstance(fresh_tyre, bool):
        errors["fresh_tyre"] = "Trạng thái lốp mới/đã dùng (FreshTyre) phải là True hoặc False."

    prior_laps: float | None = None
    mapped_tyre_life: float = float("nan")
    raw_text = "" if prior_tyre_laps_raw is None else str(prior_tyre_laps_raw).strip()
    if raw_text == "":
        prior_laps = None
        mapped_tyre_life = float("nan")
    else:
        normalized_text = raw_text.replace(",", ".")
        try:
            prior_val = float(normalized_text)
        except ValueError:
            errors["prior_tyre_laps"] = (
                "Tuổi lốp trước vòng phải là số >= 0 (ví dụ: 0, 4) hoặc để trống nếu khuyết."
            )
        else:
            try:
                mapped_tyre_life = map_prior_tyre_laps_to_tyre_life(prior_val)
                prior_laps = prior_val
            except ValueError as err:
                errors["prior_tyre_laps"] = str(err)

    if errors:
        return FormValidationResult(
            ok=False,
            errors=errors,
            row_dict=None,
            prior_tyre_laps=prior_laps,
            mapped_tyre_life=None,
        )

    unseen_notes: list[str] = []
    if train_categories:
        checks = (
            ("EventName", clean_event, "Chặng đua"),
            ("Compound", clean_compound, "Loại lốp"),
            ("Driver", clean_driver, "Tay đua"),
            ("Team", clean_team, "Đội đua"),
        )
        for col, val, label in checks:
            known = train_categories.get(col)
            if known and val and val not in known:
                unseen_notes.append(
                    f"{label} '{val}' chưa xuất hiện trong tập train 2022–2023 "
                    "(pipeline mã hóa category mới bằng toàn bộ số 0 theo handle_unknown='ignore')."
                )

    row_dict = {
        "EventName": clean_event,
        "LapNumber": parsed_lap,
        "Compound": clean_compound or np.nan,
        "FreshTyre": bool(fresh_tyre),
        "Stint": parsed_stint,
        "TyreLife": mapped_tyre_life,
        "Driver": clean_driver,
        "Team": clean_team,
    }
    return FormValidationResult(
        ok=True,
        errors={},
        row_dict=row_dict,
        prior_tyre_laps=prior_laps,
        mapped_tyre_life=mapped_tyre_life,
        unseen_notes=unseen_notes,
    )


def build_single_row_dataframe(row_dict: dict[str, Any]) -> pd.DataFrame:
    """Construct a single-row DataFrame preserving numeric NaNs for missing TyreLife."""
    df = pd.DataFrame([row_dict])
    df["LapNumber"] = df["LapNumber"].astype(float)
    df["Stint"] = df["Stint"].astype(float)
    df["FreshTyre"] = df["FreshTyre"].astype(bool)
    df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="raise").astype(float)
    return df


def predict_all_models(
    row_dict: dict[str, Any],
    bundles: list[LoadedModelBundle],
) -> list[ModelPredictionResult]:
    """Run direct pipeline.predict on each available model using its exact input columns."""
    row_df = build_single_row_dataframe(row_dict)
    results: list[ModelPredictionResult] = []

    for bundle in bundles:
        spec = bundle.spec
        if bundle.status != "ready" or bundle.pipeline is None:
            results.append(
                ModelPredictionResult(
                    spec=spec,
                    status=bundle.status,
                    y_pred_s=None,
                    message=bundle.status_message,
                )
            )
            continue

        model_input = row_df[list(spec.features_list)]
        try:
            raw_pred = bundle.pipeline.predict(model_input)
            pred_val = float(raw_pred[0])
            if not np.isfinite(pred_val):
                raise ValueError(f"Non-finite prediction returned: {pred_val!r}")
        except Exception as exc:  # noqa: BLE001 - isolate failure per model
            results.append(
                ModelPredictionResult(
                    spec=spec,
                    status="predict_error",
                    y_pred_s=None,
                    message=f"Lỗi khi chạy predict ({type(exc).__name__}): {exc}",
                )
            )
            continue

        results.append(
            ModelPredictionResult(
                spec=spec,
                status="ok",
                y_pred_s=pred_val,
                message="Dự đoán thành công.",
            )
        )

    return results


# These IDs belong to F1-05 and are used in the demo and video.
FINAL_TEST_SAMPLE_ROW_ID = "2025_Bahrain_Grand_Prix_R_VER_2"
AGE_TITLE = "Tuổi lốp đầu vòng (vòng)"


@dataclass(frozen=True)
class FinalTestMetrics:
    n_laps: int
    mae_s: float
    within_2s_count: int
    within_2s_percent: float


def final_test_metrics(predictions: pd.DataFrame) -> FinalTestMetrics:
    """Calculate the displayed aggregates before any display rounding."""
    errors = (predictions["y_pred"] - predictions["y_true"]).abs()
    if errors.empty or not np.isfinite(errors).all():
        raise ValueError("Final test predictions must contain finite values")
    count = int(errors.le(2).sum())
    return FinalTestMetrics(len(errors), float(errors.mean()), count, 100 * count / len(errors))


def load_final_test_release(
    root: Path, winner: ModelRunSpec, laps: pd.DataFrame
) -> tuple[pd.DataFrame, FinalTestMetrics]:
    """Verify and join the published final pass to the F1-05 rows by row_id."""
    report = root / "reports" / "models" / winner.model / winner.run_id
    csv_path = report / "final_test_predictions.csv"
    summary = json.loads((report / "final_test_summary.json").read_text(encoding="utf-8"))
    release = {
        "run_id": winner.run_id,
        "model": winner.model,
        "split": "final_test",
        "artifact_sha256": winner.artifact_sha256,
        "predictions_sha256": sha256_file(csv_path),
    }
    if any(summary.get(key) != value for key, value in release.items()):
        raise ValueError("Final test release provenance differs from the locked run")

    saved = read_predictions(csv_path).set_index("row_id")
    actual = laps.set_index("row_id")
    if (
        not saved.index.is_unique
        or not actual.index.is_unique
        or len(saved) != len(actual)
        or not saved.index.isin(actual.index).all()
        or not saved["run_id"].eq(winner.run_id).all()
    ):
        raise ValueError("Final test row IDs or run ID differ from F1-06")
    saved = saved.loc[actual.index]
    if not np.array_equal(saved["y_true"], actual["LapTimeSec"]):
        raise ValueError("Final test targets differ from F1-05")
    metrics = final_test_metrics(saved)
    if any(
        not math.isclose(getattr(metrics, key), summary[key], rel_tol=0, abs_tol=1e-12)
        for key in ("n_laps", "mae_s", "within_2s_count", "within_2s_percent")
    ):
        raise ValueError("Final test metrics differ from the published summary")
    return actual.join(saved[["y_pred"]], validate="1:1"), metrics


def lap_form_values(lap: pd.Series) -> dict[str, Any]:
    """Keep F1-05 missing values when prefilling the editor."""
    return {
        "event_name": str(lap["EventName"]),
        "lap_number": int(lap["LapNumber"]),
        "compound": None if pd.isna(lap["Compound"]) else str(lap["Compound"]),
        "fresh_tyre": bool(lap["FreshTyre"]),
        "stint": None if pd.isna(lap["Stint"]) else int(lap["Stint"]),
        "prior_tyre_laps": "" if pd.isna(lap["TyreLife"]) else f"{lap['TyreLife'] - 1:g}",
        "driver": str(lap["Driver"]),
        "team": str(lap["Team"]),
    }


def observed_tyre_trend(laps: pd.DataFrame, event: str, compound: str) -> pd.DataFrame:
    """Summarize observed ages for the selected 2024 event and compound."""
    subset = laps.loc[
        laps["EventName"].eq(event) & laps["Compound"].eq(compound) & laps["TyreLife"].notna()
    ]
    return (
        subset.assign(age=subset["TyreLife"] - 1)
        .groupby("age", as_index=False)
        .agg(median_s=("LapTimeSec", "median"), n_laps=("LapTimeSec", "size"))
    )


def predict_tyre_trend(
    row: dict[str, Any], bundles: list[LoadedModelBundle], ages: Iterable[int]
) -> tuple[pd.DataFrame, dict[str, ModelPredictionResult]]:
    """Vary only TyreLife, preserving the estimator-specific predict path."""
    points = []
    failures = {}
    for age in ages:
        point = {"age": age}
        for result in predict_all_models(
            {**row, "TyreLife": map_prior_tyre_laps_to_tyre_life(age)}, bundles
        ):
            model = result.spec.model
            if result.y_pred_s is None:
                failures[model] = result
            else:
                point[model] = result.y_pred_s
        points.append(point)
    return pd.DataFrame(points), failures
