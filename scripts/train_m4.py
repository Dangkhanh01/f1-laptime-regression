"""Fit the F1-06 M4 Ridge Regression pipeline on train, sweep alpha, and score predictions."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.evaluation import ROOT, load_evaluation_data, read_predictions, score_predictions
from f1_lap_time.m4 import (
    build_m4,
    select_best_alpha_run,
    summarize_unseen_categories,
    summarize_validation_by_event,
)
from f1_lap_time.protocol import sha256_file
from scripts.prepare_data import get_git_info

MODEL_CONFIG = "configs/models/m4.json"
SWEEP_COMMAND = "uv run python -m scripts.train_m4"


def _format_alpha_slug(alpha: float) -> str:
    text = f"{alpha:g}"
    return text.replace("-", "m").replace(".", "p")


def _to_json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _extract_feature_scales(pipeline: Any) -> list[dict[str, Any]]:
    preprocess = pipeline.named_steps["preprocess"]
    rows: list[dict[str, Any]] = []
    for branch_name in ("numeric", "tyre_life"):
        if branch_name not in preprocess.named_transformers_:
            continue
        branch = preprocess.named_transformers_[branch_name]
        if branch == "drop" or not hasattr(branch, "named_steps"):
            continue
        imputer = branch.named_steps["simpleimputer"]
        scaler = branch.named_steps["standardscaler"]
        names = branch[:-1].get_feature_names_out()
        if branch_name == "tyre_life":
            names = ["TyreLife_start"]
        for idx, name in enumerate(names):
            rows.append(
                {
                    "feature": str(name),
                    "train_median_imputed": float(imputer.statistics_[idx]),
                    "train_mean": float(scaler.mean_[idx]),
                    "train_std": float(scaler.scale_[idx]),
                }
            )
    return rows


def _run_single_alpha(
    *,
    root: Path,
    config: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    reference_df: pd.DataFrame,
    release: dict[str, Any],
    alpha: float,
    command: str,
    commit: str | None,
    dirty: bool | None,
    write_detailed_analysis: bool = False,
) -> dict[str, Any]:
    features = config["features"]
    train, val = frames["train"], frames["validation"]
    now = datetime.now(timezone.utc)
    run_id = f"m4-a{_format_alpha_slug(alpha)}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"

    pipeline = build_m4(config, alpha=alpha).fit(train[features], train[TARGET_COLUMN])
    artifact_dir = root / "artifacts/M4" / run_id
    report_dir = root / "reports/models/M4" / run_id
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=artifact_dir.parent) as work:
        stage = Path(work)
        binary = stage / "artifacts"
        reports = stage / "reports"
        binary.mkdir()
        reports.mkdir()

        joblib.dump(pipeline, binary / "pipeline.joblib")
        tables = []
        for frame in frames.values():
            table = frame[["row_id", "split", TARGET_COLUMN]].rename(
                columns={TARGET_COLUMN: "y_true"}
            )
            table["y_pred"] = pipeline.predict(frame[features])
            tables.append(table)
        pd.concat(tables).to_csv(binary / "predictions.csv", index=False, lineterminator="\n")

        saved = read_predictions(binary / "predictions.csv")
        scores = score_predictions(
            saved, model=config["model"], run_id=run_id, reference=reference_df
        )
        scores.to_csv(reports / "scores.csv", index=False, lineterminator="\n")

        reloaded = joblib.load(binary / "pipeline.joblib")
        np.testing.assert_array_equal(
            reloaded.predict(val[features]), tables[1]["y_pred"].to_numpy()
        )

        sample_row_id = config.get("validation_sample_row_id")
        if sample_row_id:
            sample = val.loc[val["row_id"] == sample_row_id]
            if len(sample) != 1:
                raise ValueError(f"Expected 1 row for sample_row_id={sample_row_id!r}")
        else:
            sample = val.iloc[[0]]

        sample_input = {
            col: _to_json_scalar(val) for col, val in sample[features].to_dict("records")[0].items()
        }
        sample_pred = float(reloaded.predict(pd.DataFrame([sample_input]))[0])

        preprocess = pipeline.named_steps["preprocess"]
        ridge = pipeline.named_steps["ridge"]
        feature_names_out = list(preprocess.get_feature_names_out())
        feature_scales = _extract_feature_scales(pipeline)

        if write_detailed_analysis:
            _write_detailed_reports(
                reports=reports,
                train=train,
                val=val,
                saved=saved,
                categorical_features=list(config["categorical_features"]),
                feature_names_out=feature_names_out,
                ridge=ridge,
                feature_scales=feature_scales,
                run_id=run_id,
            )

        code_paths = [
            "src/f1_lap_time/m4.py",
            "src/f1_lap_time/evaluation.py",
            "scripts/train_m4.py",
            "scripts/score_predictions.py",
            "src/f1_lap_time/data_preparation.py",
            "src/f1_lap_time/protocol.py",
            "scripts/prepare_data.py",
        ]
        metadata = {
            "model": config["model"],
            "run_id": run_id,
            "timestamp_utc": now.isoformat(),
            "data_source_sha256": release["source_sha256"],
            "processed_base_sha256": release["hashes"]["base_csv_sha256"],
            "processed_splits_sha256": release["hashes"]["splits_csv_sha256"],
            "split_version": "F1-05:" + release["hashes"]["splits_csv_sha256"],
            "config_path": "configs/experiment.json",
            "config_sha256": release["config_sha256"],
            "model_config_path": MODEL_CONFIG,
            "model_config_sha256": sha256_file(root / MODEL_CONFIG),
            "model_config": config,
            "command": command,
            "git_commit_hash": commit,
            "git_dirty_flag": dirty,
            "code_files_sha256": {p: sha256_file(root / p) for p in code_paths},
            "uv_lock_sha256": sha256_file(root / "uv.lock"),
            "python_version": platform.python_version(),
            "library_versions": {
                p: version(p) for p in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")
            },
            "model_class": type(ridge).__name__,
            "hyperparameters": ridge.get_params(),
            "random_seed": None,
            "features_list": features,
            "n_output_features": len(feature_names_out),
            "feature_scales": feature_scales,
            "metrics": scores.to_dict("records"),
            "artifact_path": (artifact_dir / "pipeline.joblib").relative_to(root).as_posix(),
            "artifact_sha256": sha256_file(binary / "pipeline.joblib"),
            "predictions_sha256": sha256_file(binary / "predictions.csv"),
            "validation_example": {
                "row_id": str(sample["row_id"].iat[0]),
                "input": sample_input,
                "y_pred_s": sample_pred,
                "y_true_s": float(sample[TARGET_COLUMN].iat[0]),
            },
        }
        (reports / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        binary.rename(artifact_dir)
        try:
            reports.rename(report_dir)
        except OSError:
            artifact_dir.rename(binary)
            raise

    scores_by_split = scores.set_index("split")
    return {
        "alpha": float(alpha),
        "run_id": run_id,
        "artifact_dir": artifact_dir,
        "report_dir": report_dir,
        "pipeline": pipeline,
        "saved_predictions": saved,
        "feature_names_out": feature_names_out,
        "feature_scales": feature_scales,
        "train_n_laps": int(scores_by_split.at["train", "n_laps"]),
        "train_mae_s": float(scores_by_split.at["train", "mae_s"]),
        "train_rmse_s": float(scores_by_split.at["train", "rmse_s"]),
        "train_mse_s2": float(scores_by_split.at["train", "mse_s2"]),
        "train_r2": float(scores_by_split.at["train", "r2"]),
        "val_n_laps": int(scores_by_split.at["validation", "n_laps"]),
        "val_mae_s": float(scores_by_split.at["validation", "mae_s"]),
        "val_rmse_s": float(scores_by_split.at["validation", "rmse_s"]),
        "val_mse_s2": float(scores_by_split.at["validation", "mse_s2"]),
        "val_r2": float(scores_by_split.at["validation", "r2"]),
    }


def _write_detailed_reports(
    *,
    reports: Path,
    train: pd.DataFrame,
    val: pd.DataFrame,
    saved: pd.DataFrame,
    categorical_features: list[str],
    feature_names_out: list[str],
    ridge: Any,
    feature_scales: list[dict[str, Any]],
    run_id: str,
) -> None:
    events = summarize_validation_by_event(val, saved, train, run_id=run_id)
    events.to_csv(reports / "validation_by_event.csv", lineterminator="\n")

    unseen_summary, unseen_details = summarize_unseen_categories(
        val, saved, train, categorical_features=categorical_features, run_id=run_id
    )
    unseen_summary.to_csv(
        reports / "validation_unseen_categories.csv", index=False, lineterminator="\n"
    )
    unseen_details.to_csv(
        reports / "validation_unseen_category_details.csv", index=False, lineterminator="\n"
    )

    coefficients = pd.DataFrame({"feature": feature_names_out, "coefficient_s": ridge.coef_})
    coefficients.loc[len(coefficients)] = ["intercept", float(ridge.intercept_)]
    coefficients.assign(run_id=run_id).to_csv(
        reports / "coefficients.csv", index=False, lineterminator="\n"
    )

    pd.DataFrame(feature_scales).assign(run_id=run_id).to_csv(
        reports / "scaler_statistics.csv", index=False, lineterminator="\n"
    )


def train_m4(root: Path, *, single_alpha: float | None = None) -> Path:
    """Train M4 across the configured alpha grid (or a single alpha) and select one run."""
    frames, release = load_evaluation_data(root)
    reference_df = pd.concat(frames.values(), ignore_index=True)
    config = json.loads((root / MODEL_CONFIG).read_text("utf-8"))
    commit, dirty = get_git_info(root)

    if single_alpha is not None:
        result = _run_single_alpha(
            root=root,
            config=config,
            frames=frames,
            reference_df=reference_df,
            release=release,
            alpha=float(single_alpha),
            command=f"{SWEEP_COMMAND} --alpha {single_alpha:g}",
            commit=commit,
            dirty=dirty,
            write_detailed_analysis=True,
        )
        return result["report_dir"]

    alpha_grid = [float(a) for a in config["estimator"]["alpha_grid"]]
    tie_threshold = float(config["selection_rule"]["tie_breaking_threshold_seconds"])
    results = [
        _run_single_alpha(
            root=root,
            config=config,
            frames=frames,
            reference_df=reference_df,
            release=release,
            alpha=alpha,
            command=SWEEP_COMMAND,
            commit=commit,
            dirty=dirty,
            write_detailed_analysis=False,
        )
        for alpha in alpha_grid
    ]

    winner, reason = select_best_alpha_run(results, tie_threshold_s=tie_threshold)
    _write_detailed_reports(
        reports=winner["report_dir"],
        train=frames["train"],
        val=frames["validation"],
        saved=winner["saved_predictions"],
        categorical_features=list(config["categorical_features"]),
        feature_names_out=winner["feature_names_out"],
        ridge=winner["pipeline"].named_steps["ridge"],
        feature_scales=winner["feature_scales"],
        run_id=winner["run_id"],
    )

    min_val_mae = min(r["val_mae_s"] for r in results)
    mae_tied = [r for r in results if r["val_mae_s"] - min_val_mae <= tie_threshold]
    min_tie_rmse = min(r["val_rmse_s"] for r in mae_tied)

    sweep_rows = []
    for r in results:
        sweep_rows.append(
            {
                "model": config["model"],
                "run_id": r["run_id"],
                "alpha": r["alpha"],
                "train_n_laps": r["train_n_laps"],
                "train_mae_s": r["train_mae_s"],
                "train_rmse_s": r["train_rmse_s"],
                "train_mse_s2": r["train_mse_s2"],
                "train_r2": r["train_r2"],
                "val_n_laps": r["val_n_laps"],
                "val_mae_s": r["val_mae_s"],
                "val_rmse_s": r["val_rmse_s"],
                "val_mse_s2": r["val_mse_s2"],
                "val_r2": r["val_r2"],
                "val_mae_diff_from_best_s": r["val_mae_s"] - min_val_mae,
                "within_mae_tie_threshold": (r["val_mae_s"] - min_val_mae) <= tie_threshold,
                "val_rmse_diff_from_tie_best_s": r["val_rmse_s"] - min_tie_rmse,
                "selected": r["run_id"] == winner["run_id"],
                "report_dir": r["report_dir"].relative_to(root).as_posix(),
                "artifact_path": (r["artifact_dir"] / "pipeline.joblib")
                .relative_to(root)
                .as_posix(),
            }
        )

    m4_report_root = root / "reports/models/M4"
    pd.DataFrame(sweep_rows).to_csv(
        m4_report_root / "alpha_sweep.csv", index=False, lineterminator="\n"
    )
    selection_summary = {
        "model": config["model"],
        "selected_run_id": winner["run_id"],
        "selected_alpha": winner["alpha"],
        "reproduce_sweep_command": SWEEP_COMMAND,
        "reproduce_selected_command": f"{SWEEP_COMMAND} --alpha {winner['alpha']:g}",
        "tie_breaking_threshold_seconds": tie_threshold,
        "selection_reason": reason,
        "selected_report_dir": winner["report_dir"].relative_to(root).as_posix(),
        "selected_artifact_path": (winner["artifact_dir"] / "pipeline.joblib")
        .relative_to(root)
        .as_posix(),
        "alpha_grid": alpha_grid,
        "candidates": [
            {
                "alpha": r["alpha"],
                "run_id": r["run_id"],
                "val_mae_s": r["val_mae_s"],
                "val_rmse_s": r["val_rmse_s"],
                "val_mse_s2": r["val_mse_s2"],
                "val_r2": r["val_r2"],
                "selected": r["run_id"] == winner["run_id"],
            }
            for r in results
        ],
    }
    (m4_report_root / "selection_summary.json").write_text(
        json.dumps(selection_summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return winner["report_dir"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Optional single alpha to train and score instead of sweeping alpha_grid.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(train_m4(ROOT, single_alpha=args.alpha))
