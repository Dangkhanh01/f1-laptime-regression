"""Compare Khang's M3 against Nguyen's released M2 on identical validation laps."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.evaluation import ROOT, load_evaluation_data, read_predictions, score_predictions
from f1_lap_time.m2 import build_m2
from f1_lap_time.protocol import sha256_file

M2_RELEASE = "m2-20261201T002932Z-2bb61fc8"
METRICS = ["n_laps", "mae_s", "rmse_s", "mse_s2", "r2"]


def paired_summary(train: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """Count each validation row once per group, including overlapping novel identities."""
    new_driver = ~paired["Driver"].isin(train["Driver"].dropna()) & paired["Driver"].notna()
    new_team = ~paired["Team"].isin(train["Team"].dropna()) & paired["Team"].notna()
    known = paired["Driver"].isin(train["Driver"].dropna()) & paired["Team"].isin(
        train["Team"].dropna()
    )
    subsets = [
        ("overall", "all", paired),
        ("identity", "unseen_driver", paired.loc[new_driver]),
        ("identity", "unseen_team", paired.loc[new_team]),
        ("identity", "unseen_driver_or_team", paired.loc[new_driver | new_team]),
        ("identity", "seen_driver_and_team", paired.loc[known]),
    ]
    subsets.extend(("event", event, group) for event, group in paired.groupby("EventName"))
    rows = []
    for kind, label, laps in subsets:
        row = {"group_type": kind, "group": label, "n_laps": len(laps)}
        for model in ("m2", "m3"):
            error = laps[model] - laps[TARGET_COLUMN]
            row[f"{model}_mae_s"] = error.abs().mean()
            row[f"{model}_mean_error_s"] = error.mean()
        row["delta_mae_s"] = row["m3_mae_s"] - row["m2_mae_s"]
        rows.append(row)
    return pd.DataFrame(rows)


def compare_m3(root: Path, run_id: str) -> Path:
    if Path(run_id).name != run_id or not run_id.startswith("m3-"):
        raise ValueError("Expected a local M3 run ID")
    reports = root / "reports/models"
    out = reports / "M3" / run_id
    m3 = json.loads((out / "metadata.json").read_text("utf-8"))
    m2_dir = reports / "M2" / M2_RELEASE
    m2 = json.loads((m2_dir / "metadata.json").read_text("utf-8"))
    frames, release = load_evaluation_data(root)
    train, val = frames["train"], frames["validation"]
    reference = pd.concat(frames.values(), ignore_index=True)
    for model, meta, expected_id in (("M2", m2, M2_RELEASE), ("M3", m3, run_id)):
        if (
            meta["model"] != model
            or meta["run_id"] != expected_id
            or meta["config_sha256"] != release["config_sha256"]
            or meta["processed_base_sha256"] != release["hashes"]["base_csv_sha256"]
            or meta["processed_splits_sha256"] != release["hashes"]["splits_csv_sha256"]
        ):
            raise ValueError(f"{model} run differs from the expected data release or run ID")
    m3_path = root / m3["artifact_path"]
    saved_path = m3_path.with_name("predictions.csv")
    if sha256_file(saved_path) != m3["predictions_sha256"]:
        raise ValueError("M3 prediction checksum mismatch")
    saved = read_predictions(saved_path)
    score_predictions(saved, model="M3", run_id=run_id, reference=reference)

    # Binary artifacts stay local. Reproduce M2 and check the published results
    # before using its per-lap predictions on subgroups absent from its report.
    config = m2["model_config"]
    features = config["features"]
    baseline = build_m2(config).fit(train[features], train[TARGET_COLUMN])
    tables = []
    for frame in frames.values():
        table = frame[["row_id", "split", TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "y_true"})
        table["y_pred"] = baseline.predict(frame[features])
        tables.append(table)
    replay = pd.concat(tables, ignore_index=True)
    digest = hashlib.sha256(replay.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    metrics = score_predictions(replay, model="M2", run_id=M2_RELEASE, reference=reference)
    expected = pd.DataFrame(m2["metrics"]).set_index("split").loc[metrics["split"], METRICS]
    np.testing.assert_allclose(metrics[METRICS], expected, rtol=1e-10, atol=1e-10)
    # Backends can differ slightly. Verify coefficients, including their labels,
    # before accepting a numerically equivalent replay with a different CSV hash.
    preprocess = baseline.named_steps["preprocess"]
    coefs = pd.Series(baseline["ols"].coef_, index=preprocess.get_feature_names_out())
    coefs.loc["intercept"] = baseline["ols"].intercept_
    published = pd.read_csv(m2_dir / "coefficients.csv").set_index("feature")["coefficient_s"]
    pd.testing.assert_series_equal(coefs, published, check_names=False, rtol=1e-10, atol=1e-10)
    stats = pd.read_csv(m2_dir / "scaler_statistics.csv").set_index("feature")
    for name, branch, columns in preprocess.transformers_:
        if name in {"numeric", "tyre_life"}:
            labels = branch[0].get_feature_names_out(columns)
            for actual, field in (
                (branch[-2].statistics_, "median_imputed"),
                (branch[-1].mean_, "mean"),
                (branch[-1].scale_, "scale"),
            ):
                np.testing.assert_allclose(actual, stats.loc[labels, field], atol=1e-10, rtol=1e-10)
    design = baseline[:-1].transform(val[features])
    from_published = (
        design @ published.loc[preprocess.get_feature_names_out()].to_numpy()
        + published["intercept"]
    )
    validation_replay = tables[1]["y_pred"].to_numpy()
    np.testing.assert_allclose(validation_replay, from_published, atol=1e-9, rtol=0)
    max_difference = float(np.max(np.abs(validation_replay - from_published)))
    paired = val[["row_id", "EventName", "Driver", "Team", TARGET_COLUMN]].set_index("row_id")
    for name, predictions in (("m2", replay), ("m3", saved)):
        per_lap = predictions.loc[predictions["split"] == "validation"].set_index("row_id")
        paired[name] = per_lap.loc[paired.index, "y_pred"]
    summary = paired_summary(train, paired)
    summary["m2_run_id"] = M2_RELEASE
    summary["m3_run_id"] = run_id
    summary["m2_replay_predictions_sha256"] = digest
    summary["m2_max_diff_from_published_coefficients_s"] = max_difference
    summary["m2_matches_published_hash"] = digest == m2["predictions_sha256"]
    output = out / "comparison_with_m2.csv"
    with TemporaryDirectory(dir=out) as work:
        staged = Path(work) / output.name
        summary.to_csv(staged, index=False, lineterminator="\n")
        staged.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(compare_m3(ROOT, parser.parse_args().run_id))
