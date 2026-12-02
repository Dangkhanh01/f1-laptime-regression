"""F1-06 OLS with event, lap number, tyre and stint features."""

from functools import partial
from numbers import Number
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXPECTED_M2_FEATURES: tuple[str, ...] = (
    "EventName",
    "LapNumber",
    "Compound",
    "FreshTyre",
    "Stint",
    "TyreLife",
)


def observed_columns(frame: pd.DataFrame, names: tuple[str, ...] | list[str]) -> list[str]:
    return [name for name in names if frame[name].notna().any()]


def _as_finite_float(frame: pd.DataFrame, *, allow_bool: bool) -> np.ndarray:
    values = np.asarray(frame, dtype=object)
    missing = pd.isna(values)
    observed = values[~missing]
    for value in observed:
        if isinstance(value, (bool, np.bool_)):
            if allow_bool:
                continue
        elif isinstance(value, Number) and not isinstance(value, (complex, np.complexfloating)):
            continue
        raise ValueError("Expected real numeric values in " + ", ".join(frame.columns))

    try:
        converted = observed.astype(np.float64)
    except (TypeError, OverflowError) as error:
        raise ValueError("Expected values representable as float64") from error
    if not np.isfinite(converted).all():
        raise ValueError("Expected finite values in " + ", ".join(frame.columns))
    result = np.full(values.shape, np.nan, dtype=np.float64)
    result[~missing] = converted
    return result


class TyreLifeToStartTransformer(TransformerMixin, BaseEstimator):
    def fit(self, frame: pd.DataFrame, y: Any = None) -> "TyreLifeToStartTransformer":
        self.transform(frame)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = _as_finite_float(frame, allow_bool=False)
        if (values < 1.0).any():
            raise ValueError("TyreLife must be at least 1.0")
        return values - 1.0

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(["TyreLife_start"], dtype=object)


class DeriveTyreLifeStart(TransformerMixin, BaseEstimator):
    """Validate and replace TyreLife in the input frame before selecting columns."""

    def fit(self, frame: pd.DataFrame, y: Any = None) -> "DeriveTyreLifeStart":
        self.transform(frame)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        values = TyreLifeToStartTransformer().transform(frame[["TyreLife"]])
        return frame.drop(columns=["TyreLife", "TyreLife_start"], errors="ignore").assign(
            TyreLife_start=values[:, 0]
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = self.feature_names_in_ if input_features is None else input_features
        original = [name for name in names if name not in ("TyreLife", "TyreLife_start")]
        return np.asarray([*original, "TyreLife_start"], dtype=object)


class NumericFloatTransformer(TransformerMixin, BaseEstimator):
    def fit(self, frame: pd.DataFrame, y: Any = None) -> "NumericFloatTransformer":
        self.transform(frame)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return _as_finite_float(frame, allow_bool=True)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = self.feature_names_in_ if input_features is None else input_features
        return np.asarray(names, dtype=object)


def build_m2(config: dict[str, Any]) -> Pipeline:
    return build_tyre_ols(config, model="M2", identity_features=())


def build_tyre_ols(
    config: dict[str, Any], *, model: str, identity_features: tuple[str, ...]
) -> Pipeline:
    expected = (*EXPECTED_M2_FEATURES, *identity_features)
    features = config.get("features", [])
    if (
        config.get("model") != model
        or not isinstance(features, list)
        or len(features) != len(expected)
        or any(features.count(name) != 1 for name in expected)
    ):
        raise ValueError(f"{model} requires each expected feature exactly once")
    numeric_features = config.get("numeric_features")
    tyre_life_feature = config.get("tyre_life_feature")
    categorical_features = config.get("categorical_features")
    if (
        numeric_features != ["LapNumber", "Stint", "FreshTyre"]
        or tyre_life_feature != "TyreLife"
        or categorical_features != ["EventName", "Compound", *identity_features]
    ):
        raise ValueError(f"Invalid {model} numeric, tyre life or categorical feature groups")

    estimator = config.get("estimator", {})
    encoder = config.get("encoder", {})
    if config.get("scaler") != "StandardScaler" or estimator.get("fit_intercept") is not True:
        raise ValueError(f"{model} requires StandardScaler and OLS with an intercept")
    if (
        encoder.get("drop") != "first"
        or encoder.get("handle_unknown") != "ignore"
        or encoder.get("sparse_output") is not False
    ):
        raise ValueError(
            f"{model} requires dense drop-first encoding that ignores unknown categories"
        )

    numeric = make_pipeline(
        NumericFloatTransformer(), SimpleImputer(**config["numeric_imputer"]), StandardScaler()
    )
    tyre_life = make_pipeline(SimpleImputer(**config["numeric_imputer"]), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(missing_values=pd.NA, **config["categorical_imputer"]),
        OneHotEncoder(**encoder),
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, partial(observed_columns, names=numeric_features)),
            ("tyre_life", tyre_life, partial(observed_columns, names=["TyreLife_start"])),
            ("categorical", categorical, partial(observed_columns, names=categorical_features)),
        ]
    )
    return Pipeline(
        [
            ("derive_tyre_life", DeriveTyreLifeStart()),
            ("preprocess", preprocess),
            ("ols", LinearRegression(**estimator)),
        ]
    )
