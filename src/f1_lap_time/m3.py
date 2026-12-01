"""Khang's OLS model adds driver and team to the released M2 design."""

from typing import Any

from sklearn.pipeline import Pipeline

from f1_lap_time.m2 import build_tyre_ols


def build_m3(config: dict[str, Any]) -> Pipeline:
    return build_tyre_ols(config, model="M3", identity_features=("Driver", "Team"))
