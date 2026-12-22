"""Where things live, and the device to use."""

import os
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
# kd.sbatch sets both for the batch system
DATA = Path(os.environ.get("KD_DATA", REPO / "data"))  # only read from
RUNS = Path(os.environ.get("KD_RUNS", REPO / "runs"))


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
