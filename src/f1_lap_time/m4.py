"""F1-06 M4 Ridge Regression pipeline, alpha selection, and validation analysis."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1_lap_time.m2 import DeriveTyreLifeStart, NumericFloatTransformer, observed_columns

EXPECTED_M4_FEATURES: tuple[str, ...] = (
    "EventName",
    "LapNumber",
    "Compound",
    "FreshTyre",
    "Stint",
    "TyreLife",
    "Driver",
    "Team",
)


def build_m4(config: dict[str, Any], *, alpha: float) -> Pipeline:
    """Build the complete scikit-learn Pipeline for M4 Ridge Regression."""
    if config.get("model") != "M4":
        raise ValueError(f"Expected model='M4', got {config.get('model')!r}")
    if set(config.get("features", [])) != set(EXPECTED_M4_FEATURES) or len(
        config.get("features", [])
    ) != len(EXPECTED_M4_FEATURES):
        raise ValueError(f"M4 expects exact features {list(EXPECTED_M4_FEATURES)}")
    if config.get("scaler") != "StandardScaler":
        raise ValueError("M4 expects StandardScaler")

    encoder_cfg = config["encoder"]
    if (
        encoder_cfg.get("drop") is not None
        or encoder_cfg.get("handle_unknown") != "ignore"
        or encoder_cfg.get("sparse_output") is not False
    ):
        raise ValueError(
            "M4 OneHotEncoder must use drop=None, handle_unknown='ignore', sparse_output=False"
        )

    estimator_cfg = config["estimator"]
    if estimator_cfg.get("fit_intercept") is not True:
        raise ValueError("M4 Ridge must use fit_intercept=True")

    alpha_val = float(alpha)
    if not np.isfinite(alpha_val) or alpha_val <= 0:
        raise ValueError(f"M4 Ridge alpha must be positive and finite, got {alpha!r}")

    numeric_features = list(config["numeric_features"])
    tyre_life_feature = str(config["tyre_life_feature"])
    categorical_features = list(config["categorical_features"])

    if (
        numeric_features != ["LapNumber", "Stint", "FreshTyre"]
        or tyre_life_feature != "TyreLife"
        or categorical_features != ["EventName", "Compound", "Driver", "Team"]
    ):
        raise ValueError("Invalid M4 numeric, tyre life or categorical feature groups")

    numeric_pipe = make_pipeline(
        NumericFloatTransformer(),
        SimpleImputer(**config["numeric_imputer"]),
        StandardScaler(),
    )
    tyre_life_pipe = make_pipeline(
        SimpleImputer(**config["numeric_imputer"]),
        StandardScaler(),
    )
    categorical_pipe = make_pipeline(
        SimpleImputer(missing_values=pd.NA, **config["categorical_imputer"]),
        OneHotEncoder(**encoder_cfg),
    )

    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_pipe, partial(observed_columns, names=numeric_features)),
            ("tyre_life", tyre_life_pipe, partial(observed_columns, names=["TyreLife_start"])),
            (
                "categorical",
                categorical_pipe,
                partial(observed_columns, names=categorical_features),
            ),
        ]
    )
    return Pipeline(
        [
            ("derive_tyre_life", DeriveTyreLifeStart()),
            ("preprocess", preprocess),
            ("ridge", Ridge(alpha=alpha_val, fit_intercept=True)),
        ]
    )


def select_best_alpha_run(
    candidates: list[dict[str, Any]],
    tie_threshold_s: float = 0.005,
) -> tuple[dict[str, Any], str]:
    """Select one M4 run using unrounded validation MAE and the protocol tie-breaker."""
    if not candidates:
        raise ValueError("No candidate runs to select from")

    min_mae = min(float(c["val_mae_s"]) for c in candidates)
    mae_tied = [c for c in candidates if float(c["val_mae_s"]) - min_mae <= tie_threshold_s]

    if len(mae_tied) == 1:
        winner = mae_tied[0]
        next_best = min(
            (float(c["val_mae_s"]) for c in candidates if c["run_id"] != winner["run_id"]),
            default=float(winner["val_mae_s"]),
        )
        margin = next_best - float(winner["val_mae_s"])
        reason = (
            f"alpha={winner['alpha']} achieves the lowest unrounded validation MAE "
            f"({winner['val_mae_s']:.6f} s), beating the next-best alpha by {margin:.6f} s "
            f"(> {tie_threshold_s:.3f} s tie threshold)."
        )
        return winner, reason

    min_rmse = min(float(c["val_rmse_s"]) for c in mae_tied)
    rmse_tied = [c for c in mae_tied if float(c["val_rmse_s"]) - min_rmse <= tie_threshold_s]
    if len(rmse_tied) == 1:
        winner = rmse_tied[0]
        reason = (
            f"Multiple alphas fell within {tie_threshold_s:.3f} s of minimum validation MAE "
            f"({min_mae:.6f} s); alpha={winner['alpha']} was selected by tie-breaker #1 "
            f"(lowest validation RMSE = {winner['val_rmse_s']:.6f} s)."
        )
        return winner, reason

    # All M4 candidates share the exact same feature matrix structure; stronger L2 regularization
    # (larger alpha) yields lower effective complexity when both MAE and RMSE tie within 0.005 s.
    winner = max(rmse_tied, key=lambda c: float(c["alpha"]))
    reason = (
        f"Alphas {[c['alpha'] for c in rmse_tied]} tied within {tie_threshold_s:.3f} s on both "
        f"validation MAE (min={min_mae:.6f} s) and validation RMSE (min={min_rmse:.6f} s); "
        f"alpha={winner['alpha']} was selected for stronger L2 regularization (simpler effective model)."
    )
    return winner, reason


def summarize_validation_by_event(
    val_df: pd.DataFrame,
    val_predictions: pd.DataFrame,
    train_df: pd.DataFrame,
    run_id: str,
) -> pd.DataFrame:
    """Compute per-event validation lap counts, MAE, and mean signed error (y_pred - y_true)."""
    merged = val_df[["row_id", "EventName"]].merge(
        val_predictions.loc[
            val_predictions["split"] == "validation", ["row_id", "y_true", "y_pred"]
        ],
        on="row_id",
        validate="1:1",
    )
    merged["error_s"] = merged["y_pred"] - merged["y_true"]
    merged["abs_error_s"] = merged["error_s"].abs()
    summary = (
        merged.groupby("EventName")
        .agg(
            n_laps=("error_s", "size"),
            mae_s=("abs_error_s", "mean"),
            mean_error_s=("error_s", "mean"),
        )
        .sort_values("mae_s", ascending=False)
    )
    summary["seen_in_train"] = summary.index.isin(set(train_df["EventName"].dropna()))
    summary["run_id"] = run_id
    return summary


def summarize_unseen_categories(
    val_df: pd.DataFrame,
    val_predictions: pd.DataFrame,
    train_df: pd.DataFrame,
    categorical_features: list[str],
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize validation errors on laps with category labels unseen during training.

    Returns:
        - summary_df: per-column rows plus a deduplicated 'ANY_CATEGORICAL' union row
          where each validation lap with >=1 unseen label is counted once.
        - label_detail_df: per-(column, unseen_label) breakdown.
    """
    merged = val_df[["row_id", *categorical_features]].merge(
        val_predictions.loc[
            val_predictions["split"] == "validation", ["row_id", "y_true", "y_pred"]
        ],
        on="row_id",
        validate="1:1",
    )
    merged["error_s"] = merged["y_pred"] - merged["y_true"]
    merged["abs_error_s"] = merged["error_s"].abs()

    summary_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    any_unseen_mask = pd.Series(False, index=merged.index)

    for col in categorical_features:
        train_observed = set(train_df[col].dropna().astype(str))
        val_non_null = merged[col].notna()
        val_str = merged[col].astype(str)
        unseen_mask = val_non_null & (~val_str.isin(train_observed))
        any_unseen_mask = any_unseen_mask | unseen_mask

        subset = merged.loc[unseen_mask]
        unseen_labels = sorted(subset[col].astype(str).unique().tolist())
        summary_rows.append(
            {
                "scope": col,
                "unseen_labels": "|".join(unseen_labels),
                "n_laps": int(len(subset)),
                "mae_s": float(subset["abs_error_s"].mean()) if len(subset) else np.nan,
                "mean_error_s": float(subset["error_s"].mean()) if len(subset) else np.nan,
                "run_id": run_id,
            }
        )
        for label in unseen_labels:
            label_sub = subset.loc[subset[col].astype(str) == label]
            label_rows.append(
                {
                    "column": col,
                    "label": label,
                    "n_laps": int(len(label_sub)),
                    "mae_s": float(label_sub["abs_error_s"].mean()),
                    "mean_error_s": float(label_sub["error_s"].mean()),
                    "run_id": run_id,
                }
            )

    union_sub = merged.loc[any_unseen_mask]
    summary_rows.append(
        {
            "scope": "ANY_CATEGORICAL_DEDUP",
            "unseen_labels": "union_deduplicated_laps",
            "n_laps": int(len(union_sub)),
            "mae_s": float(union_sub["abs_error_s"].mean()) if len(union_sub) else np.nan,
            "mean_error_s": float(union_sub["error_s"].mean()) if len(union_sub) else np.nan,
            "run_id": run_id,
        }
    )

    return pd.DataFrame(summary_rows), pd.DataFrame(label_rows)
