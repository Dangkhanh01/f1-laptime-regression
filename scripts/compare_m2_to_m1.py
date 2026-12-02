"""Compare two F1-06 runs on the same validation laps."""

import argparse
import json
from pathlib import Path

import pandas as pd

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.evaluation import ROOT, load_evaluation_data, read_predictions, score_predictions
from f1_lap_time.protocol import sha256_file


def compare_runs(root: Path, m1_metadata: Path, m2_metadata: Path) -> pd.DataFrame:
    frames, _ = load_evaluation_data(root)
    reference = pd.concat(frames.values(), ignore_index=True)
    paired = frames["validation"][["row_id", "EventName", TARGET_COLUMN]]
    run_ids = {}
    for model, metadata_path in (("m1", m1_metadata), ("m2", m2_metadata)):
        metadata = json.loads((root / metadata_path).read_text("utf-8"))
        run_id = metadata["run_id"]
        run_ids[f"{model}_run_id"] = run_id
        if metadata["model"] != model.upper():
            raise ValueError(f"Expected {model.upper()} metadata at {metadata_path}")
        predictions_path = (root / metadata["artifact_path"]).with_name("predictions.csv")
        if sha256_file(predictions_path) != metadata["predictions_sha256"]:
            raise ValueError(f"Prediction SHA-256 mismatch for {run_id}: {predictions_path}")
        predictions = read_predictions(predictions_path)
        score_predictions(predictions, model=model.upper(), run_id=run_id, reference=reference)
        validation = predictions.loc[predictions["split"] == "validation", ["row_id", "y_pred"]]
        paired = paired.merge(
            validation.rename(columns={"y_pred": model}), on="row_id", validate="1:1"
        )
        paired[f"{model}_error_s"] = paired[model] - paired[TARGET_COLUMN]
        paired[f"{model}_abs_error_s"] = paired[f"{model}_error_s"].abs()
    paired["m2_improved"] = paired["m2_abs_error_s"] < paired["m1_abs_error_s"]
    aggregations = {
        "n_laps": ("row_id", "size"),
        "m1_mae_s": ("m1_abs_error_s", "mean"),
        "m2_mae_s": ("m2_abs_error_s", "mean"),
        "m1_mean_error_s": ("m1_error_s", "mean"),
        "m2_mean_error_s": ("m2_error_s", "mean"),
        "n_laps_improved": ("m2_improved", "sum"),
    }
    summary = (
        pd.concat(
            [
                paired.assign(EventName="ALL_VALIDATION").groupby("EventName").agg(**aggregations),
                paired.groupby("EventName").agg(**aggregations),
            ]
        )
        .reset_index()
        .assign(**run_ids)
    )
    return summary.assign(delta_mae_s=summary["m2_mae_s"] - summary["m1_mae_s"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1-metadata", required=True, type=Path)
    parser.add_argument("--m2-metadata", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="New CSV path (default: stdout)")
    args = parser.parse_args()
    try:
        table = compare_runs(ROOT, args.m1_metadata, args.m2_metadata)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.output, index=False, mode="x", lineterminator="\n")
        print(table.to_csv(index=False, lineterminator="\n"), end="")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Cannot compare M1 and M2: {exc}\n")


if __name__ == "__main__":
    main()
