"""F1-06 M4 Ridge Regression pipeline, alpha selection, and validation analysis."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def observed_columns(frame: pd.DataFrame, names: tuple[str, ...] | list[str]) -> list[str]:
    """Return columns with at least one non-null observation during fit."""
    return [name for name in names if frame[name].notna().any()]


def _to_1d_series(X: pd.DataFrame | pd.Series | np.ndarray, name: str) -> pd.Series:
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError(f"Expected 1 column for {name}, got {X.shape[1]}")
        return X.iloc[:, 0]
    if isinstance(X, pd.Series):
        return X
    arr = np.asarray(X)
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected 1 column for {name}, got {arr.shape[1]}")
        arr = arr[:, 0]
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D single-column input for {name}, got shape {arr.shape}")
    return pd.Series(arr)


def _validate_and_convert_tyrelife(series: pd.Series) -> np.ndarray:
    """Validate observed TyreLife values are finite numbers >= 1.0 and subtract 1.0."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError("TyreLife must be numeric, got boolean dtype")

    result = np.full(len(series), np.nan, dtype=np.float64)
    non_null_mask = ~pd.isna(series).to_numpy(dtype=bool)
    if not non_null_mask.any():
        return result.reshape(-1, 1)

    observed = series.iloc[non_null_mask]
    if pd.api.types.is_bool_dtype(observed):
        raise ValueError("TyreLife must be numeric, got boolean values")

    values = np.empty(len(observed), dtype=np.float64)
    for idx, val in enumerate(observed.tolist()):
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"TyreLife must be numeric, got boolean value {val!r}")
        if not isinstance(val, (int, float, np.number)):
            raise ValueError(f"TyreLife must be numeric, got non-numeric value {val!r}")
        fval = float(val)
        if not np.isfinite(fval):
            raise ValueError(f"TyreLife contains non-finite value {val!r}")
        if fval < 1.0:
            raise ValueError(
                f"TyreLife contains value {fval} < 1.0; protocol requires TyreLife >= 1.0"
            )
        values[idx] = fval - 1.0

    result[non_null_mask] = values
    return result.reshape(-1, 1)


class TyreLifeToStartTransformer(BaseEstimator, TransformerMixin):
    """Validate observed TyreLife >= 1.0 and transform to TyreLife_start = TyreLife - 1.0."""

    def fit(self, X: Any, y: Any = None) -> TyreLifeToStartTransformer:
        series = _to_1d_series(X, "TyreLife")
        _validate_and_convert_tyrelife(series)
        self.n_features_in_ = 1
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        series = _to_1d_series(X, "TyreLife")
        return _validate_and_convert_tyrelife(series)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(["TyreLife_start"], dtype=object)


class NumericFloatTransformer(BaseEstimator, TransformerMixin):
    """Convert numeric and boolean columns to float64 while preserving missing values as NaN."""

    def fit(self, X: Any, y: Any = None) -> NumericFloatTransformer:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self._convert_to_float(frame)
        self.n_features_in_ = frame.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return self._convert_to_float(frame)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

    @staticmethod
    def _convert_to_float(frame: pd.DataFrame) -> np.ndarray:
        out = np.full(frame.shape, np.nan, dtype=np.float64)
        for col_idx in range(frame.shape[1]):
            col = frame.iloc[:, col_idx]
            non_null_mask = ~pd.isna(col).to_numpy(dtype=bool)
            if not non_null_mask.any():
                continue
            observed = col.iloc[non_null_mask]
            try:
                converted = observed.astype(np.float64).to_numpy(dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Numeric/boolean column '{col.name}' contains non-numeric values"
                ) from exc
            if not np.isfinite(converted).all():
                raise ValueError(f"Numeric/boolean column '{col.name}' contains infinite values")
            out[non_null_mask, col_idx] = converted
        return out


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

    configured_union = numeric_features + [tyre_life_feature] + categorical_features
    if set(configured_union) != set(EXPECTED_M4_FEATURES) or len(configured_union) != len(
        EXPECTED_M4_FEATURES
    ):
        raise ValueError("Feature groups in M4 config do not partition the 8 M4 features cleanly")

    numeric_pipe = make_pipeline(
        NumericFloatTransformer(),
        SimpleImputer(**config["numeric_imputer"]),
        StandardScaler(),
    )
    tyre_life_pipe = make_pipeline(
        TyreLifeToStartTransformer(),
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
            ("tyre_life", tyre_life_pipe, partial(observed_columns, names=[tyre_life_feature])),
            (
                "categorical",
                categorical_pipe,
                partial(observed_columns, names=categorical_features),
            ),
        ]
    )
    return Pipeline(
        [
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
