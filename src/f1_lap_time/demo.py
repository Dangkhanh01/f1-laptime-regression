"""Shared model loading, validation, and inference helpers for the F1-07 Streamlit demo."""

from __future__ import annotations

import json
import logging
import math
import re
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
    category_checks: list[CategoryCheck] = field(default_factory=list)
    tyre_domain_checks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def unseen_notes(self) -> list[str]:
        return [
            check.message
            for check in self.category_checks
            if check.status in {"unseen", "insufficient_data"}
        ]


@dataclass(frozen=True)
class CategoryCheck:
    field: str
    value: str
    model: str
    status: str  # seen | unseen | missing | insufficient_data | not_used
    handling: str

    @property
    def message(self) -> str:
        if self.status == "insufficient_data":
            return f"{self.model} · {self.field} '{self.value}': không đủ dữ liệu để kiểm tra."
        handling = {
            "all_zero": "encoder handle_unknown='ignore' mã hóa bằng toàn bộ số 0",
            "unknown": "chưa xác định được cách encoder xử lý",
            "error": "encoder từ chối nhãn mới",
        }.get(self.handling, self.handling)
        return f"{self.model} · {self.field} '{self.value}': {self.status}; {handling}."


def _category_status(value: str, known: frozenset[str] | None) -> str:
    if known is None:
        return "insufficient_data"
    return "seen" if value in known else "unseen"


def category_warnings(
    row: dict[str, Any],
    bundles: list[LoadedModelBundle],
    train_categories: dict[str, frozenset[str]] | None = None,
) -> list[CategoryCheck]:
    """Inspect fitted encoders; train-only categories are a fallback, never validation labels."""
    checks = []
    for bundle in bundles:
        encoders = {}
        fitted = False
        try:
            preprocess = bundle.pipeline.named_steps["preprocess"]
            transformers = preprocess.transformers_
            fitted = True
            for _, transformer, columns in transformers:
                if hasattr(transformer, "named_steps"):
                    encoder = transformer.named_steps.get("onehotencoder")
                    if encoder is not None and hasattr(encoder, "categories_"):
                        for col, categories in zip(columns, encoder.categories_, strict=True):
                            encoders[col] = (
                                frozenset(map(str, categories)),
                                encoder.handle_unknown,
                            )
        except (AttributeError, KeyError, TypeError, ValueError):
            logging.getLogger(__name__).debug("No fitted categories for %s", bundle.spec.model)
        for col in ("EventName", "Compound", "Driver", "Team"):
            value = row.get(col)
            if col not in bundle.spec.features_list:
                continue
            if fitted and col not in encoders:
                checks.append(
                    CategoryCheck(col, str(value), bundle.spec.model, "not_used", "dropped_feature")
                )
                continue
            if value is None or pd.isna(value) or str(value).strip() == "":
                checks.append(
                    CategoryCheck(col, "", bundle.spec.model, "missing", "pipeline_imputation")
                )
                continue
            known, policy = encoders.get(col, ((train_categories or {}).get(col), None))
            status = _category_status(str(value), known)
            handling = "all_zero" if policy == "ignore" else (policy or "unknown")
            checks.append(CategoryCheck(col, str(value), bundle.spec.model, status, handling))
    return checks


def observed_tyre_domains(laps: pd.DataFrame) -> pd.DataFrame:
    """Observed TyreLife_start intervals by split × EventName × Compound; exclude final test."""
    selected = laps.loc[laps["split"].isin(["train", "validation"])].copy()
    ages = pd.to_numeric(selected["TyreLife"], errors="raise") - 1
    selected = selected.assign(age=ages).loc[ages.notna() & np.isfinite(ages) & ages.ge(0)]
    return selected.groupby(["split", "EventName", "Compound"], as_index=False).agg(
        min_age=("age", "min"), max_age=("age", "max"), n_samples=("age", "size")
    )


def check_tyre_domain(
    domains: pd.DataFrame, event: str, compound: str, ages: Iterable[float | None], *, split: str
) -> pd.DataFrame:
    """Return interval membership for an input or sweep, with population and split provenance."""
    if split not in {"train", "validation"}:
        raise ValueError("Only train and validation domains may be inspected")
    subset = (
        domains
        if domains.empty
        else domains.loc[
            domains["split"].eq(split)
            & domains["EventName"].eq(event)
            & domains["Compound"].eq(compound)
        ]
    )
    interval = None if subset.empty else subset.iloc[0]
    points = []
    for age in ages:
        available = interval is not None and age is not None and math.isfinite(float(age))
        status = "insufficient_data"
        if available:
            status = "inside" if interval.min_age <= age <= interval.max_age else "outside"
        points.append(
            {
                "age": age,
                "split": split,
                "EventName": event,
                "Compound": compound,
                "status": status,
                "n_samples": 0 if interval is None else int(interval.n_samples),
                "min_age": None if interval is None else float(interval.min_age),
                "max_age": None if interval is None else float(interval.max_age),
            }
        )
    return pd.DataFrame(points)


def load_model_specs(
    repo_root: Path | str | None = None,
    *,
    models: Iterable[str] | None = None,
    errors: dict[str, str] | None = None,
) -> list[ModelRunSpec]:
    """Load each locked run independently; M4 remains the published winner.

    With errors supplied, quarantine invalid runs and return the valid ones.
    Selection never runs again on a reduced set of models.
    """
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    selected = set(models) if models is not None else {d.model for d in LOCKED_RUN_DEFINITIONS}
    specs = []
    for defn in LOCKED_RUN_DEFINITIONS:
        if defn.model not in selected:
            continue
        run_dir = root / "reports/models" / defn.model / defn.run_id
        try:
            meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            if meta["model"] != defn.model or meta["run_id"] != defn.run_id:
                raise ValueError(f"Metadata mismatch: {run_dir}")
            artifact = Path(meta["artifact_path"])
            expected_path = Path("artifacts") / defn.model / defn.run_id / "pipeline.joblib"
            if artifact != expected_path or not re.fullmatch(
                r"[0-9a-f]{64}", meta["artifact_sha256"]
            ):
                raise ValueError(f"Invalid artifact path/checksum: {run_dir}")
            scores = pd.read_csv(run_dir / "scores.csv").set_index("split")
            if not scores.index.is_unique:
                raise ValueError(f"Duplicate score split in {run_dir}")
            val, train = scores.loc["validation"], scores.loc["train"]
            comparison = pd.read_csv(root / "reports/models/comparison.csv")
            published = comparison.loc[
                comparison["split"].eq("validation") & comparison["model"].eq(defn.model)
            ]
            if len(published) != 1:
                raise ValueError(f"Expected one published validation row for {defn.model}")
            row = published.iloc[0]
            if row.run_id != defn.run_id or row.validation_winner != (defn.model == "M4"):
                raise ValueError(f"Locked run/winner mismatch: {defn.model}")
            for col in ("mae_s", "rmse_s", "r2"):
                if not math.isfinite(float(val[col])) or not math.isclose(
                    float(val[col]), float(row[col]), rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"Validation metric {col} differs for {defn.model}")
            features = tuple(meta["features_list"])
            if not features or len(set(features)) != len(features):
                raise ValueError(f"Invalid features_list: {run_dir}")
            example = meta.get("validation_example", {})
            specs.append(
                ModelRunSpec(
                    model=defn.model,
                    run_id=defn.run_id,
                    short_title=defn.short_title,
                    algorithm_label=defn.algorithm_label,
                    feature_group_summary=defn.feature_group_summary,
                    added_features_label=defn.added_features_label,
                    recovery_guide=(
                        "Nhận pipeline gốc và chạy uv run python -m scripts.restore_pipelines "
                        "--source-dir <thu-muc-ban-giao>"
                    ),
                    features_list=features,
                    artifact_path=artifact,
                    artifact_sha256=meta["artifact_sha256"],
                    validation_mae_s=float(row.mae_s),
                    validation_rmse_s=float(row.rmse_s),
                    validation_r2=float(row.r2),
                    train_mae_s=float(train.mae_s),
                    validation_example_row_id=str(example.get("row_id", "")),
                    validation_example_pred_s=(
                        float(example["y_pred_s"]) if "y_pred_s" in example else None
                    ),
                    is_winner=defn.model == "M4",
                )
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logging.getLogger(__name__).exception("Invalid %s metadata at %s", defn.model, run_dir)
            if errors is None:
                raise
            errors[defn.model] = f"{run_dir}: {type(exc).__name__}: {exc}"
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
                        f"{spec.model}/{spec.run_id}: thiếu file pipeline tại {artifact_file}. "
                        f"Hướng dẫn: {spec.recovery_guide}."
                    ),
                )
            )
            continue

        try:
            actual_hash = sha256_file(artifact_file)
        except OSError as exc:
            logging.getLogger(__name__).exception(
                "Cannot read %s pipeline: %s", spec.model, artifact_file
            )
            bundles.append(
                LoadedModelBundle(
                    spec, "load_error", None, f"{spec.model}: không đọc được {artifact_file}: {exc}"
                )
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
                        f"Không nạp binary sai hash. {spec.model}: {spec.recovery_guide}."
                    ),
                )
            )
            continue

        try:
            pipeline = joblib.load(artifact_file)
        except Exception as exc:  # noqa: BLE001 - report load failure cleanly per model
            logging.getLogger(__name__).exception("Cannot load %s at %s", spec.model, artifact_file)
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

    try:
        from f1_lap_time.data_preparation import load_prepared_data

        merged, _ = load_prepared_data(root)
        in_scope = merged[merged["split"].isin(["train", "validation"])]
        train_only = merged[merged["split"] == "train"]
        options = {}
        train_categories = {}
        for col in ("EventName", "Compound", "Driver", "Team"):
            options[col] = sorted(in_scope[col].dropna().astype(str).unique().tolist())
            if not train_only.empty:
                train_categories[col] = frozenset(train_only[col].dropna().astype(str))
        return {
            "options": options,
            "train_categories": train_categories,
            "status": "ready",
            "tyre_domains": observed_tyre_domains(merged),
            "error": None,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.getLogger(__name__).exception(
            "Cannot load form options: %s, %s", base_csv, splits_csv
        )
        return {
            "options": {
                "EventName": list(DEFAULT_EVENT_OPTIONS),
                "Compound": list(DEFAULT_COMPOUND_OPTIONS),
                "Driver": list(DEFAULT_DRIVER_OPTIONS),
                "Team": list(DEFAULT_TEAM_OPTIONS),
            },
            "train_categories": {},
            "status": "unavailable",
            "tyre_domains": pd.DataFrame(),
            "error": f"{type(exc).__name__}: {exc}",
        }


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
    if not val.is_integer():
        raise ValueError("Tuổi lốp đầu vòng phải là số nguyên không âm hoặc để trống.")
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
        if not math.isfinite(parsed_lap) or parsed_lap < 1 or not parsed_lap.is_integer():
            raise ValueError("range")
    except (TypeError, ValueError):
        errors["lap_number"] = "Số vòng (LapNumber) phải là số nguyên dương hữu hạn."

    parsed_stint = float("nan")
    if stint is not None and str(stint).strip():
        try:
            parsed_stint = float(stint)
            if not math.isfinite(parsed_stint) or parsed_stint < 1 or not parsed_stint.is_integer():
                raise ValueError("range")
        except (TypeError, ValueError):
            errors["stint"] = "Số thứ tự stint (Stint) phải là số nguyên dương hoặc để trống."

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
                if not math.isfinite(prior_val):
                    raise ValueError("Tuổi lốp đầu vòng phải là số hữu hạn hoặc để trống.")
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
            if val and _category_status(val, known) == "unseen":
                unseen_notes.append(
                    f"{label} '{val}' chưa xuất hiện trong tập train 2022–2023 "
                    "(cách encoder xử lý được kiểm tra theo từng pipeline khi dự đoán)."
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
    *,
    warning_context: dict[str, Any] | None = None,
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

        context = warning_context or {}
        checks = category_warnings(row_dict, [bundle], context.get("train_categories"))
        try:
            model_input = row_df[list(spec.features_list)]
            raw_pred = bundle.pipeline.predict(model_input)
            pred_val = float(raw_pred[0])
            if not np.isfinite(pred_val):
                raise ValueError(f"Non-finite prediction returned: {pred_val!r}")
        except Exception as exc:  # noqa: BLE001 - isolate failure per model
            logging.getLogger(__name__).exception(
                "Prediction failed for %s/%s", spec.model, spec.run_id
            )
            results.append(
                ModelPredictionResult(
                    spec=spec,
                    status="predict_error",
                    y_pred_s=None,
                    message=f"Lỗi khi chạy predict ({type(exc).__name__}): {exc}",
                    category_checks=checks,
                )
            )
            continue

        domain_checks = []
        for split in ("train", "validation"):
            domain_checks.extend(
                check_tyre_domain(
                    context.get("tyre_domains", pd.DataFrame()),
                    row_dict.get("EventName"),
                    row_dict.get("Compound"),
                    [float(row_dict["TyreLife"]) - 1],
                    split=split,
                ).to_dict("records")
            )
        results.append(
            ModelPredictionResult(
                spec=spec,
                status="ok",
                y_pred_s=pred_val,
                message="Dự đoán thành công.",
                category_checks=checks,
                tyre_domain_checks=domain_checks,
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
    if winner.model != "M4" or not winner.is_winner:
        raise ValueError("Final test is reserved for the locked M4 run")
    report = root / "reports" / "models" / winner.model / winner.run_id
    meta = json.loads((report / "metadata.json").read_text(encoding="utf-8"))
    for path, expected in (
        (root / meta["config_path"], meta["config_sha256"]),
        (root / meta["model_config_path"], meta["model_config_sha256"]),
        (root / "data/processed/base.csv", meta["processed_base_sha256"]),
        (root / "data/processed/splits.csv", meta["processed_splits_sha256"]),
    ):
        if sha256_file(path) != expected:
            raise ValueError(f"Final test input provenance differs from release: {path}")
    if not laps["Year"].eq(2025).all() or not laps["split"].eq("test").all():
        raise ValueError("Final test population differs from release")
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
    # Preserve the published complete summary only after the release has passed verification.
    squared = (saved["y_pred"] - saved["y_true"]) ** 2
    total = ((saved["y_true"] - saved["y_true"].mean()) ** 2).sum()
    extra = {
        "mse_s2": float(squared.mean()),
        "rmse_s": float(squared.mean() ** 0.5),
        "r2": float(1 - squared.sum() / total) if total > 0 else None,
    }
    for key, value in extra.items():
        if key in summary and (
            value is None or not math.isclose(value, float(summary[key]), rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError(f"Final test {key} differs from the published summary")
    joined = actual.join(saved[["y_pred"]], validate="1:1")
    joined.attrs["final_test_summary"] = summary
    return joined, metrics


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
    row: dict[str, Any],
    bundles: list[LoadedModelBundle],
    ages: Iterable[int],
    *,
    warning_context: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, ModelPredictionResult]]:
    """Vary only TyreLife, preserving the estimator-specific predict path."""
    points = []
    failures = {}
    ages = list(ages)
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
    frame = pd.DataFrame(points)
    domains = (warning_context or {}).get("tyre_domains", pd.DataFrame())
    frame.attrs["tyre_domain_checks"] = {
        split: check_tyre_domain(
            domains, row.get("EventName"), row.get("Compound"), ages, split=split
        ).to_dict("records")
        for split in ("train", "validation")
    }
    return frame, failures
