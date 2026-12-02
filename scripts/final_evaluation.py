"""Verify the F1-06 handoff or record the locked winner's single final prediction pass."""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from f1_lap_time.data_preparation import load_prepared_data
from f1_lap_time.evaluation import ROOT, read_predictions
from f1_lap_time.protocol import sha256_file

REPORTS = ROOT / "reports/models"
SAMPLE = "2024_Bahrain_Grand_Prix_R_VER_2"


def verify_pipelines() -> dict:
    comparison = pd.read_csv(REPORTS / "comparison.csv")
    selected = comparison.loc[comparison["split"] == "validation"].set_index("model")
    if sorted(selected.index) != ["M1", "M2", "M3", "M4"] or selected.validation_winner.sum() != 1:
        raise ValueError("Expected four released models and one validation winner")
    for model, row in selected.iterrows():
        report = REPORTS / model / row.run_id
        meta = json.loads((report / "metadata.json").read_text("utf-8"))
        artifact = ROOT / meta["artifact_path"]
        if meta["run_id"] != row.run_id or sha256_file(artifact) != meta["artifact_sha256"]:
            raise ValueError(f"Artifact differs from the released {model} run")
        sample = meta["validation_example"]
        prediction = joblib.load(artifact).predict(pd.DataFrame([sample["input"]])).item()
        if sample["row_id"] != SAMPLE or not abs(prediction - sample["y_pred_s"]) < 1e-9:
            raise ValueError(f"{model} does not reproduce the released validation example")
        print(model, row.run_id, SAMPLE, prediction)
        if row.validation_winner:
            winner = meta
    return winner


def summarize(table: pd.DataFrame, reference: pd.DataFrame, run_id: str) -> dict:
    expected = reference.set_index("row_id")["LapTimeSec"]
    actual = table.set_index("row_id")
    if not actual.index.is_unique or not expected.index.is_unique:
        raise ValueError("Duplicate final test row IDs")
    if len(expected) != len(actual) or not expected.index.isin(actual.index).all():
        raise ValueError("Final test row IDs differ from F1-05")
    actual = actual.loc[expected.index]
    if not actual["run_id"].eq(run_id).all() or not np.array_equal(actual["y_true"], expected):
        raise ValueError("Wrong run or final targets")
    y, pred = actual["y_true"], actual["y_pred"]
    mse = mean_squared_error(y, pred)
    within = int((abs(y - pred) <= 2).sum())
    return {
        "run_id": run_id,
        "split": "final_test",
        "n_laps": len(y),
        "mae_s": float(mean_absolute_error(y, pred)),
        "rmse_s": float(np.sqrt(mse)),
        "mse_s2": float(mse),
        "r2": float(r2_score(y, pred)),
        "within_2s_count": within,
        "within_2s_percent": 100 * within / len(y),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Record the official release")
    args = parser.parse_args()
    winner = verify_pipelines()
    run_id = winner["run_id"]
    report = REPORTS / winner["model"] / run_id
    predictions = report / "final_test_predictions.csv"
    summary = report / "final_test_summary.json"
    release = json.loads((ROOT / "reports/data-preparation/checks.json").read_text("utf-8"))
    if sha256_file(ROOT / winner["config_path"]) != winner["config_sha256"]:
        raise ValueError("Experiment config changed after selection")
    if sha256_file(ROOT / winner["model_config_path"]) != winner["model_config_sha256"]:
        raise ValueError("Model config changed after selection")
    frame, data = load_prepared_data(ROOT, split="final_test")
    for file, field in [
        ("base_csv", "processed_base_sha256"),
        ("splits_csv", "processed_splits_sha256"),
    ]:
        digest = data["processed_outputs"][file]["sha256"]
        if digest != winner[field] or digest != release["hashes"][file + "_sha256"]:
            raise ValueError(f"Final test input differs from release: {file}")
    if len(frame) != release["split_counts"]["test"] or not frame["Year"].eq(2025).all():
        raise ValueError("Final test population differs from release")

    if args.record and not predictions.exists() and not summary.exists():
        artifact = ROOT / winner["artifact_path"]
        pipeline = joblib.load(artifact)
        # Reserve this run before inference. Keep the reservation if writing is interrupted.
        artifact.with_name("final_test.started").touch(exist_ok=False)
        table = frame[["row_id", "LapTimeSec"]].rename(columns={"LapTimeSec": "y_true"})
        table["run_id"] = run_id
        table["y_pred"] = pipeline.predict(frame[winner["features_list"]])
        pending = predictions.with_suffix(".pending")
        table.to_csv(pending, index=False, lineterminator="\n", mode="x")
        os.replace(pending, predictions)

    result = summarize(read_predictions(predictions), frame, run_id)
    result.update(
        model=winner["model"],
        artifact_sha256=winner["artifact_sha256"],
        predictions_sha256=sha256_file(predictions),
        metadata_file="metadata.json",
    )
    if args.record and not summary.exists():
        with summary.open("x", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(result, indent=2) + "\n")
    stored = json.loads(summary.read_text("utf-8"))
    if stored.keys() != result.keys():
        raise ValueError("Final test summary schema differs from the release")
    for key, value in result.items():
        matches = (
            np.isclose(stored[key], value, rtol=0, atol=1e-12)
            if isinstance(value, float)
            else stored[key] == value
        )
        if not matches:
            raise ValueError(f"Final test summary mismatch: {key}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
