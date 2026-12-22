"""Where things live, and the device to use."""

import os
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("KD_RUNS", REPO / "runs"))  # set by kd.sbatch


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
