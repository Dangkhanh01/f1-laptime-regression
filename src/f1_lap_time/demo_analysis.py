"""Read-only analysis of locked F1-06 reports and controlled pipeline contrasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1_lap_time.demo import ModelRunSpec, check_tyre_domain, predict_all_models


def report_table(root: Path, spec: ModelRunSpec, name: str, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(root / "reports/models" / spec.model / spec.run_id / name)
    if not set(columns).issubset(frame.columns) or frame.empty:
        raise ValueError(f"{name}: thiếu cột hoặc không có dữ liệu")
    if "run_id" in frame and not frame.run_id.eq(spec.run_id).all():
        raise ValueError(f"{name}: sai run_id")
    return frame


def comparison_table(root: Path, specs: list[ModelRunSpec]) -> tuple[pd.DataFrame, dict]:
    published = pd.read_csv(root / "reports/models/comparison.csv")
    tables, errors = [], {}
    metrics = ["mae_s", "rmse_s", "mse_s2", "r2"]
    for spec in specs:
        try:
            scores = report_table(root, spec, "scores.csv", ["split", "run_id", *metrics])
            scores = scores.set_index("split").loc[["train", "validation"]].reset_index()
            reference = published.loc[published.model.eq(spec.model)].set_index("split")
            if len(scores) != 2 or not reference.index.is_unique:
                raise ValueError("Trùng split")
            for row in scores.itertuples():
                ref = reference.loc[row.split]
                if ref.run_id != spec.run_id or not np.allclose(
                    [getattr(row, m) for m in metrics],
                    ref[metrics].astype(float),
                    rtol=0,
                    atol=1e-12,
                ):
                    raise ValueError("Metric khác comparison.csv")
            if not np.isfinite(scores[metrics].to_numpy()).all():
                raise ValueError("Metric không hữu hạn")
            tables.append(
                scores.assign(
                    model=spec.model,
                    algorithm=spec.algorithm_label,
                    features=", ".join(spec.features_list),
                    added=spec.added_features_label,
                    winner=spec.is_winner,
                )
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors[spec.model] = str(exc)
    return (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()), errors


def event_table(root: Path, spec: ModelRunSpec) -> pd.DataFrame:
    frame = report_table(
        root,
        spec,
        "validation_by_event.csv",
        ["EventName", "n_laps", "mae_s", "mean_error_s", "seen_in_train", "run_id"],
    )
    if frame.EventName.duplicated().any() or not frame.seen_in_train.isin([True, False]).all():
        raise ValueError("Khóa chặng hoặc nhãn seen_in_train không hợp lệ")
    if not np.isfinite(frame[["n_laps", "mae_s", "mean_error_s"]]).all().all():
        raise ValueError("Sai số không hữu hạn")
    return frame.assign(
        train_status=frame.seen_in_train.map(
            {True: "Đã gặp trong train", False: "Chưa gặp trong train"}
        )
    )


def event_comparison(root: Path, m4: ModelRunSpec, m3: ModelRunSpec) -> pd.DataFrame:
    frame = report_table(
        root,
        m4,
        "comparison_with_m3.csv",
        ["scope", "group", "m3_run_id", "m4_run_id", "delta_mae_s"],
    )
    if not frame.m3_run_id.eq(m3.run_id).all() or not frame.m4_run_id.eq(m4.run_id).all():
        raise ValueError("Đối chiếu M3/M4 sai run")
    frame = frame.loc[frame.scope.eq("event")].copy()
    if frame.empty or frame.group.duplicated().any():
        raise ValueError("Đối chiếu chặng không hợp lệ")
    if not np.allclose(frame.m4_mae_s - frame.m3_mae_s, frame.delta_mae_s, atol=1e-12):
        raise ValueError("Delta MAE không nhất quán")
    return frame


def alpha_reports(root: Path, spec: ModelRunSpec) -> tuple[pd.DataFrame, dict]:
    directory = root / "reports/models/M4"
    summary = json.loads((directory / "selection_summary.json").read_text("utf-8"))
    if summary["selected_run_id"] != spec.run_id or summary["selected_alpha"] != 10:
        raise ValueError("Selection summary khác run M4 đã khóa")
    candidates = pd.DataFrame(summary["candidates"])
    sweep = pd.read_csv(directory / "alpha_sweep.csv")
    official = sweep.loc[sweep.run_id.isin(candidates.run_id)].copy()
    if (
        official.run_id.duplicated().any()
        or len(official) != len(candidates)
        or candidates.run_id.duplicated().any()
    ):
        raise ValueError("Sweep thiếu hoặc trùng run chính thức")
    checked = official.merge(candidates, on="run_id", suffixes=("", "_summary"), validate="1:1")
    for col in ["alpha", "val_mae_s", "val_rmse_s", "val_mse_s2", "val_r2"]:
        if not np.allclose(checked[col], checked[col + "_summary"], rtol=0, atol=1e-12):
            raise ValueError("Sweep khác selection summary")
    if (
        not official.model.eq("M4").all()
        or not official.alpha.gt(0).all()
        or official.loc[official.selected, "run_id"].tolist() != [spec.run_id]
    ):
        raise ValueError("Sweep selection không hợp lệ")
    return official.sort_values("alpha"), summary


def coefficient_tables(root: Path, spec: ModelRunSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    coef = report_table(root, spec, "coefficients.csv", ["feature", "coefficient_s", "run_id"])
    scales = report_table(root, spec, "scaler_statistics.csv", ["feature", "train_std", "run_id"])
    if (
        coef.feature.duplicated().any()
        or scales.feature.duplicated().any()
        or not np.isfinite(coef.coefficient_s).all()
        or not np.isfinite(scales.train_std).all()
        or not scales.train_std.gt(0).all()
    ):
        raise ValueError("Hệ số/scale không hợp lệ")
    numeric = coef.loc[coef.feature.str.startswith(("numeric__", "tyre_life__"))].copy()
    numeric["feature"] = numeric.feature.str.split("__").str[-1]
    numeric = numeric.merge(scales, on="feature", validate="1:1")
    if len(numeric) != 4:
        raise ValueError("Thiếu scale cho biến số M4")
    # train_m4._write_analysis exports ridge.coef_ on standardized numeric inputs.
    # train_std is scaler.scale_ (not a recomputed sample standard deviation).
    numeric["seconds_per_unit"] = numeric.coefficient_s / numeric.train_std
    categorical = coef.loc[coef.feature.str.startswith("categorical__")].copy()
    categorical["field"] = (
        categorical.feature.str.removeprefix("categorical__").str.split("_").str[0]
    )
    categorical["label"] = (
        categorical.feature.str.removeprefix("categorical__").str.split("_", n=1).str[1]
    )
    return numeric, categorical


def category_contrast(frame: pd.DataFrame, field: str, a: str, b: str) -> float:
    values = frame.loc[frame.field.eq(field)].set_index("label").coefficient_s
    return float(values.loc[b] - values.loc[a])


def filtered_final(frame: pd.DataFrame, event: str | None = None) -> tuple[pd.DataFrame, dict]:
    selected = frame if event is None else frame.loc[frame.EventName.eq(event)]
    selected = selected.copy()
    selected["residual_s"] = selected.y_pred - selected.LapTimeSec
    selected["absolute_error_s"] = selected.residual_s.abs()
    if not np.isfinite(selected[["y_pred", "LapTimeSec"]]).all().all():
        raise ValueError("Dự đoán/thực tế không hữu hạn")
    errors = selected.absolute_error_s
    return selected, {
        "n_laps": len(selected),
        "median_s": None if errors.empty else float(errors.median()),
        "p90_s": None if errors.empty else float(errors.quantile(0.9)),
    }


def sweep_ages(row: dict, domains: pd.DataFrame) -> list[int]:
    bounds = [0.0, float(row["TyreLife"]) - 1]
    for split in ("train", "validation"):
        check = check_tyre_domain(domains, row["EventName"], row["Compound"], [0], split=split)
        point = check.iloc[0]
        if point.n_samples:
            bounds.extend([point.min_age, point.max_age])
    finite = [v for v in bounds if np.isfinite(v)]
    high = max(finite) if finite else 0
    # Include current input and a visible extrapolation margin, without a validation ceiling.
    maximum = int(np.ceil(high + max(3, high * 0.1)))
    step = max(1, int(np.ceil(maximum / 180)))
    return sorted(set([*range(0, maximum + 1, step), maximum, *map(int, finite)]))


def driver_pairs(laps: pd.DataFrame, event: str) -> list[tuple[str, str]]:
    subset = laps.loc[laps.Year.eq(2024) & laps.EventName.eq(event)]
    return sorted(map(tuple, subset[["Driver", "Team"]].dropna().drop_duplicates().to_numpy()))


def predict_contrast(row: dict, bundles: list, a: dict, b: dict, context: dict):
    left = predict_all_models({**row, **a}, bundles, warning_context=context)
    right = predict_all_models({**row, **b}, bundles, warning_context=context)
    points, failures, checks = [], [], []
    for ra, rb in zip(left, right, strict=True):
        checks.extend([ra, rb])
        if ra.y_pred_s is None or rb.y_pred_s is None:
            failures.extend(r for r in (ra, rb) if r.y_pred_s is None)
            continue
        points.append(
            {
                "model": ra.spec.model,
                "prediction_A_s": ra.y_pred_s,
                "prediction_B_s": rb.y_pred_s,
                "delta_s": rb.y_pred_s - ra.y_pred_s,
            }
        )
    return pd.DataFrame(points), failures, checks


def lap_compound_sweep(
    row: dict, bundles: list, compounds: tuple[str, str], laps: list[int], context: dict
):
    points, failures, checks = [], [], []
    for lap in laps:
        frame, failed, current = predict_contrast(
            {**row, "LapNumber": lap},
            bundles,
            {"Compound": compounds[0]},
            {"Compound": compounds[1]},
            context,
        )
        if not frame.empty:
            points.append(frame.assign(LapNumber=lap))
        failures.extend(failed)
        if not checks:
            checks = current
    return (pd.concat(points, ignore_index=True) if points else pd.DataFrame()), failures, checks
