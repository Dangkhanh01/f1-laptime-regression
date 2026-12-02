"""Rebuild missing F1-06 demo pipelines from released training code and verify their hashes."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from f1_lap_time.evaluation import ROOT
from f1_lap_time.protocol import sha256_file
from scripts.prepare_data import run_data_preparation

# M1 trained with uncommitted changes. This commit contains its released trainer.
M1_SOURCE = "ce97c828b768eb200c185e3d3fbfada4f4bc0eb6"
DATA_FILES = ("base.csv", "splits.csv", "metadata.json")


def restore(root: Path, meta: dict) -> None:
    model = meta["model"]
    destination = root / meta["artifact_path"]
    expected = meta["artifact_sha256"]
    if destination.exists():
        if sha256_file(destination) != expected:
            raise ValueError(f"Existing file differs from released {model}: {destination}")
        print(f"{model}: verified {destination}")
        return

    revision = M1_SOURCE if model == "M1" else meta["git_commit_hash"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        checkout = Path(temp) / "src"
        subprocess.run(
            ["git", "clone", "-q", "--no-checkout", str(root), str(checkout)], check=True
        )
        subprocess.run(["git", "checkout", "-q", "--detach", revision], cwd=checkout, check=True)
        processed = checkout / "data/processed"
        processed.mkdir(parents=True, exist_ok=True)
        for name in DATA_FILES:
            shutil.copyfile(root / "data/processed" / name, processed / name)
        command = [sys.executable, "-m", f"scripts.train_{model.lower()}"]
        if model == "M4":
            command.extend(["--alpha", str(meta["hyperparameters"]["alpha"])])
        subprocess.run(
            command,
            cwd=checkout,
            env={**os.environ, "PYTHONPATH": str(checkout / "src")},
            check=True,
        )
        (binary,) = (checkout / "artifacts" / model).glob("*/pipeline.joblib")
        if sha256_file(binary) != expected:
            raise ValueError(
                f"Rebuilt {model} differs from release. Check Python, platform and uv.lock."
            )
        with TemporaryDirectory(dir=destination.parent) as stage:
            verified = Path(stage) / "pipeline.joblib"
            shutil.copyfile(binary, verified)
            verified.replace(destination)
    print(f"{model}: restored {destination}")


def main() -> None:
    if not all((ROOT / "data/processed" / name).is_file() for name in DATA_FILES):
        run_data_preparation(ROOT)
    with (ROOT / "reports/models/comparison.csv").open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "validation"]
    if sorted(row["model"] for row in rows) != ["M1", "M2", "M3", "M4"]:
        raise ValueError("Expected one released validation run for each of M1–M4")
    for row in rows:
        report = ROOT / "reports/models" / row["model"] / row["run_id"]
        meta = json.loads((report / "metadata.json").read_text("utf-8"))
        if (meta["model"], meta["run_id"]) != (row["model"], row["run_id"]):
            raise ValueError(f"Run differs from validation table: {report}")
        restore(ROOT, meta)


if __name__ == "__main__":
    main()
