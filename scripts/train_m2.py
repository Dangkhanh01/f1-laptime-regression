"""Fit F1-06 M2 on train and report scores from its saved predictions."""

import json
import platform
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.evaluation import ROOT, load_evaluation_data, read_predictions, score_predictions
from f1_lap_time.m2 import build_m2
from f1_lap_time.protocol import sha256_file
from scripts.prepare_data import get_git_info

MODEL_CONFIG = "configs/models/m2.json"
COMMAND = "uv run python -m scripts.train_m2"
CODE_PATHS = (
    "src/f1_lap_time/m2.py",
    "src/f1_lap_time/evaluation.py",
    "scripts/train_m2.py",
    "scripts/score_predictions.py",
    "src/f1_lap_time/data_preparation.py",
    "src/f1_lap_time/protocol.py",
    "scripts/prepare_data.py",
)


def _write_validation_reports(
    reports: Path,
    train: pd.DataFrame,
    val: pd.DataFrame,
    predictions: pd.DataFrame,
    config: dict[str, Any],
    run_id: str,
) -> None:
    categories = config["categorical_features"]
    fill = config["categorical_imputer"]["fill_value"]
    compared = val[["row_id", *categories]].merge(
        predictions.loc[predictions["split"] == "validation"], on="row_id", validate="1:1"
    )
    train_labels = train[categories].fillna(fill)
    validation_labels = compared[categories].fillna(fill)
    compared["EventName"] = validation_labels["EventName"]
    compared["error"] = compared["y_pred"] - compared["y_true"]
    compared["absolute_error"] = compared["error"].abs()
    events = (
        compared.groupby("EventName", as_index=False)
        .agg(
            n_laps=("error", "size"),
            mae_s=("absolute_error", "mean"),
            mean_error_s=("error", "mean"),
        )
        .sort_values("mae_s", ascending=False)
    )
    events["seen_in_train"] = events["EventName"].isin(train_labels["EventName"])
    events.assign(run_id=run_id).to_csv(
        reports / "validation_by_event.csv", index=False, lineterminator="\n"
    )

    unseen = ~validation_labels.isin({name: train_labels[name].unique() for name in categories})
    unseen_values = {
        name: sorted(validation_labels.loc[unseen[name], name].unique()) for name in categories
    }
    groups = [(name, unseen[name], unseen_values[name]) for name in categories]
    groups.append(("ANY_CATEGORICAL", unseen.any(axis=1), unseen_values))
    rows = []
    for name, mask, values in groups:
        laps = compared.loc[mask]
        rows.append(
            {
                "column": name,
                "n_laps": len(laps),
                "mae_s": laps["absolute_error"].mean(),
                "mean_error_s": laps["error"].mean(),
                "unseen_values": json.dumps(values, ensure_ascii=False),
                "run_id": run_id,
            }
        )
    pd.DataFrame(rows).to_csv(
        reports / "validation_unseen_categories.csv", index=False, lineterminator="\n"
    )


def _write_scaler_statistics(reports: Path, preprocess: ColumnTransformer, run_id: str) -> None:
    rows = []
    for name, branch, columns in preprocess.transformers_:
        if name not in ("numeric", "tyre_life") or not columns:
            continue
        transformer, imputer, scaler = (step for _, step in branch.steps)
        for feature, mean, scale, median in zip(
            transformer.get_feature_names_out(columns),
            scaler.mean_,
            scaler.scale_,
            imputer.statistics_,
            strict=True,
        ):
            rows.append((feature, mean, scale, median, run_id))
    pd.DataFrame(rows, columns=["feature", "mean", "scale", "median_imputed", "run_id"]).to_csv(
        reports / "scaler_statistics.csv", index=False, lineterminator="\n"
    )


def _reference_categories(preprocess: ColumnTransformer) -> dict[str, str]:
    _, branch, columns = preprocess.transformers_[2]
    if not columns:
        return {}
    encoder = branch[-1]
    return {
        name: labels[index]
        for name, labels, index in zip(columns, encoder.categories_, encoder.drop_idx_, strict=True)
    }


def train_m2(root: Path) -> Path:
    return train_tyre_ols(root, MODEL_CONFIG, COMMAND, CODE_PATHS, build_m2)


def train_tyre_ols(
    root: Path,
    model_config: str,
    command: str,
    code_paths: tuple[str, ...],
    build_pipeline: Callable[[dict[str, Any]], Pipeline],
) -> Path:
    frames, release = load_evaluation_data(root)
    config = json.loads((root / model_config).read_text("utf-8"))
    model = config["model"]
    features = config["features"]
    train, val = frames["train"], frames["validation"]
    sample_id = config["validation_sample_row_id"]
    sample = val.loc[val["row_id"] == sample_id]
    if len(sample) != 1:
        raise ValueError(f"Expected one validation lap with row_id {sample_id!r}")
    now = datetime.now(timezone.utc)
    run_id = f"{model.lower()}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    commit, dirty = get_git_info(root)
    pipeline = build_pipeline(config).fit(train[features], train[TARGET_COLUMN])
    artifact_dir = root / "artifacts" / model / run_id
    report_dir = root / "reports/models" / model / run_id
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=artifact_dir.parent) as work:
        binary = Path(work) / "artifacts"
        reports = Path(work) / "reports"
        binary.mkdir()
        reports.mkdir()
        artifact = binary / "pipeline.joblib"
        predictions_path = binary / "predictions.csv"
        joblib.dump(pipeline, artifact)
        tables = {}
        for split, frame in (("train", train), ("validation", val)):
            table = frame[["row_id", "split", TARGET_COLUMN]].rename(
                columns={TARGET_COLUMN: "y_true"}
            )
            table["y_pred"] = pipeline.predict(frame[features])
            tables[split] = table
        pd.concat(tables.values()).to_csv(predictions_path, index=False, lineterminator="\n")
        saved = read_predictions(predictions_path)
        scores = score_predictions(
            saved, model=config["model"], run_id=run_id, reference=pd.concat([train, val])
        )
        scores.to_csv(reports / "scores.csv", index=False, lineterminator="\n")
        _write_validation_reports(reports, train, val, saved, config, run_id)

        preprocess = pipeline.named_steps["preprocess"]
        ols = pipeline.named_steps["ols"]
        coefficients = pd.DataFrame(
            {"feature": preprocess.get_feature_names_out(), "coefficient_s": ols.coef_}
        )
        coefficients.loc[len(coefficients)] = ["intercept", ols.intercept_]
        coefficients.assign(run_id=run_id).to_csv(
            reports / "coefficients.csv", index=False, lineterminator="\n"
        )
        _write_scaler_statistics(reports, preprocess, run_id)

        reloaded = joblib.load(artifact)
        np.testing.assert_array_equal(
            reloaded.predict(val[features]), tables["validation"]["y_pred"].to_numpy()
        )
        example = float(reloaded.predict(sample[features])[0])
        sample_input = sample[features].astype(object)
        splits_sha256 = release["hashes"]["splits_csv_sha256"]
        metadata = {
            "model": config["model"],
            "run_id": run_id,
            "timestamp_utc": now.isoformat(),
            "data_source_sha256": release["source_sha256"],
            "processed_base_sha256": release["hashes"]["base_csv_sha256"],
            "processed_splits_sha256": splits_sha256,
            "split_version": f"F1-05:{splits_sha256}",
            "config_path": "configs/experiment.json",
            "config_sha256": release["config_sha256"],
            "model_config_path": model_config,
            "model_config_sha256": sha256_file(root / model_config),
            "model_config": config,
            "command": command,
            "git_commit_hash": commit,
            "git_dirty_flag": dirty,
            "code_files_sha256": {path: sha256_file(root / path) for path in code_paths},
            "uv_lock_sha256": sha256_file(root / "uv.lock"),
            "python_version": platform.python_version(),
            "library_versions": {
                name: version(name)
                for name in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")
            },
            "model_class": type(ols).__name__,
            "hyperparameters": ols.get_params(),
            "random_seed": None,
            "features_list": features,
            "metrics": scores.to_dict("records"),
            "reference_categories": _reference_categories(preprocess),
            "artifact_path": (artifact_dir / artifact.name).relative_to(root).as_posix(),
            "artifact_sha256": sha256_file(artifact),
            "predictions_sha256": sha256_file(predictions_path),
            "validation_example": {
                "row_id": sample_id,
                "input": sample_input.where(sample_input.notna(), None).to_dict("records")[0],
                "y_pred_s": example,
                "y_true_s": sample[TARGET_COLUMN].iat[0],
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
    return report_dir


if __name__ == "__main__":
    print(train_m2(ROOT))
