"""Train Khang's M3 on the F1-05 training split and score train and validation."""

from pathlib import Path

from f1_lap_time.evaluation import ROOT
from f1_lap_time.m3 import build_m3
from scripts.train_m2 import CODE_PATHS, train_tyre_ols


def train_m3(root: Path) -> Path:
    return train_tyre_ols(
        root,
        "configs/models/m3.json",
        "uv run python -m scripts.train_m3",
        (*CODE_PATHS, "src/f1_lap_time/m3.py", "scripts/train_m3.py"),
        build_m3,
    )


if __name__ == "__main__":
    print(train_m3(ROOT))
