"""Compare the released M3 and an M4 run on matching F1-05 validation laps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from f1_lap_time.data_preparation import TARGET_COLUMN
from f1_lap_time.evaluation import ROOT, load_evaluation_data, read_predictions, score_predictions
from f1_lap_time.protocol import sha256_file

M3_RELEASE = "m3-20261201T051944Z-e3b0c430"


def compare_m4(root: Path, run_id: str) -> Path:
    """Rescore both saved CSVs before pairing validation rows by row_id."""
    if Path(run_id).name != run_id or not run_id.startswith("m4-"):
        raise ValueError("Expected a local M4 run ID")

    frames, release = load_evaluation_data(root)
    reference = pd.concat(frames.values(), ignore_index=True)
    paired = frames["validation"].set_index("row_id")[[TARGET_COLUMN, "EventName"]].copy()
    provenance = {}
    for model, model_run in (("M3", M3_RELEASE), ("M4", run_id)):
        report_dir = root / "reports/models" / model / model_run
        meta = json.loads((report_dir / "metadata.json").read_text("utf-8"))
        if (
            meta["model"] != model
            or meta["run_id"] != model_run
            or meta["data_source_sha256"] != release["source_sha256"]
            or meta["config_sha256"] != release["config_sha256"]
            or meta["processed_base_sha256"] != release["hashes"]["base_csv_sha256"]
            or meta["processed_splits_sha256"] != release["hashes"]["splits_csv_sha256"]
        ):
            raise ValueError(f"{model} run differs from the expected F1-05 release or run ID")

        path = root / "artifacts" / model / model_run / "predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Restore the predictions CSV for {model_run}: {path}")
        digest = sha256_file(path)
        if digest != meta["predictions_sha256"]:
            raise ValueError(f"{model} prediction checksum mismatch")
        predictions = read_predictions(path)
        score_predictions(predictions, model=model, run_id=model_run, reference=reference)
        validation = predictions.loc[predictions["split"] == "validation"].set_index("row_id")
        # The scorer checks membership, uniqueness, target and split before alignment.
        paired[model] = validation.loc[paired.index, "y_pred"]
        provenance[f"{model.lower()}_run_id"] = model_run
        provenance[f"{model.lower()}_predictions_sha256"] = digest

    rows = []
    groups = [("overall", "all", paired)]
    groups.extend(("event", event, laps) for event, laps in paired.groupby("EventName"))
    for scope, label, laps in groups:
        row = {"scope": scope, "group": label, "n_laps": len(laps)}
        for model in ("M3", "M4"):
            error = laps[model] - laps[TARGET_COLUMN]
            row[f"{model.lower()}_mae_s"] = error.abs().mean()
            row[f"{model.lower()}_rmse_s"] = np.sqrt(error.pow(2).mean())
            row[f"{model.lower()}_mean_error_s"] = error.mean()
        row["delta_mae_s"] = row["m4_mae_s"] - row["m3_mae_s"]
        row["delta_rmse_s"] = row["m4_rmse_s"] - row["m3_rmse_s"]
        rows.append({**row, **provenance})

    output = root / "reports/models/M4" / run_id / "comparison_with_m3.csv"
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / output.name
        pd.DataFrame(rows).to_csv(staged, index=False, lineterminator="\n")
        staged.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(compare_m4(ROOT, parser.parse_args().run_id))
