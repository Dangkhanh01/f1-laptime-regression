"""Verify or import original F1-06 pipelines; rebuilding is an explicit, separate attempt."""

import argparse
import csv
import json
import os
import re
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


def restore(
    root: Path, meta: dict, *, source_dir: Path | None = None, rebuild: bool = False
) -> None:
    model = meta["model"]
    relative = Path(meta["artifact_path"])
    expected_path = Path("artifacts") / model / meta["run_id"] / "pipeline.joblib"
    if relative != expected_path:
        raise ValueError(f"Wrong model/run artifact path for {model}: {relative}")
    destination = root / relative
    expected = meta["artifact_sha256"]
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"{model}: invalid SHA-256 for {destination}; obtain released metadata")
    if destination.exists():
        if sha256_file(destination) != expected:
            raise ValueError(f"Existing file differs from released {model}: {destination}")
        print(f"{model}: verified {destination}")
        return

    if source_dir is not None:
        candidates = [
            source_dir / relative,
            source_dir / model / meta["run_id"] / "pipeline.joblib",
        ]
        binary = next((path for path in candidates if path.is_file()), candidates[0])
        if not binary.is_file():
            raise FileNotFoundError(f"{model}/{meta['run_id']}: original missing at {binary}")
        sidecar = binary.with_name("metadata.json")
        if sidecar.is_file():
            received = json.loads(sidecar.read_text("utf-8"))
            if any(
                received.get(key) != meta[key] for key in ("model", "run_id", "artifact_sha256")
            ):
                raise ValueError(f"{model}: handoff metadata differs: {sidecar}")
        if sha256_file(binary) != expected:
            raise ValueError(
                f"{model}: SHA-256 mismatch at {binary}; obtain original {meta['run_id']} ({expected})"
            )
        install_verified(binary, destination, expected)
        print(f"{model}: imported original {destination}")
        return
    if not rebuild:
        raise FileNotFoundError(
            f"{model}/{meta['run_id']}: missing {destination}. Receive original with "
            "--source-dir <handoff-directory>; retraining does not establish binary equivalence."
        )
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
                f"Rebuilt {model} SHA-256 differs from release for {destination}. "
                "Training success is not binary verification. Obtain the original using --source-dir."
            )
        install_verified(binary, destination, expected)
    print(f"{model}: rebuilt and SHA-256 verified {destination}")


def install_verified(binary: Path, destination: Path, expected: str) -> None:
    """Stage and recheck bytes, then exclusively create without replacing an existing file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        verified = Path(stage) / "pipeline.joblib"
        shutil.copyfile(binary, verified)
        if sha256_file(verified) != expected:
            raise ValueError(f"SHA-256 changed while copying {binary} to {destination}")
        with destination.open("xb") as output:
            try:
                with verified.open("rb") as source:
                    shutil.copyfileobj(source, output)
            except OSError:
                output.close()
                destination.unlink()
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--source-dir",
        type=Path,
        help="Original files under artifacts/<model>/<run_id>/ or <model>/<run_id>/",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Attempt training separately; accept only exact released SHA-256",
    )
    args = parser.parse_args()
    if args.rebuild and not all((ROOT / "data/processed" / name).is_file() for name in DATA_FILES):
        run_data_preparation(ROOT)
    with (ROOT / "reports/models/comparison.csv").open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "validation"]
    if sorted(row["model"] for row in rows) != ["M1", "M2", "M3", "M4"]:
        raise ValueError("Expected one released validation run for each of M1–M4")
    failures = []
    for row in rows:
        report = ROOT / "reports/models" / row["model"] / row["run_id"]
        try:
            meta = json.loads((report / "metadata.json").read_text("utf-8"))
            if (meta["model"], meta["run_id"]) != (row["model"], row["run_id"]):
                raise ValueError(f"Run differs from validation table: {report}")
            restore(ROOT, meta, source_dir=args.source_dir, rebuild=args.rebuild)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            failures.append(f"{row['model']}/{row['run_id']} at {report}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
