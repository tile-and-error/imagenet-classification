"""Runs one KD experiment, from the repository root:

    python -m experiments.kd.run e1               # sweep: its ROWS below
    python -m experiments.kd.run e1 --as-written  # e1.yml alone, to confirm

Each trial writes to runs/<name>/<time>/t<row>_s<seed>/.
"""

import sys
from pathlib import Path

from experiments.utils.data.images import ImageData
from experiments.utils.data.splits import make_split
from experiments.utils.models.teachers import TEACHERS
from experiments.utils.runner import run
from lwfm.util.hyperparameters import cartesian, grid, vstack

# The settings each sweep tries, one trial per row
ROWS = {
    "smoke": {"ce.weight": [1.0, 0.1], "kd.weight": [0.0, 0.9]},  # baseline, KD
    "e1": vstack(
        {  # baseline: no teacher signal
            "ce.weight": [1.0],
            "kd.weight": [0.0],
            "kd.T": [4.0],
            "kd.class_weighted": [False],
        },
        cartesian(
            {"ce.weight": [0.5, 0.1], "kd.weight": [0.5, 0.9]},
            grid({"kd.T": [1.0, 2.0, 4.0], "kd.class_weighted": [False, True]}),
        ),
    ),
    "e2": {  # KD (set to E1's best), DKD, DKD with a large beta, DIST
        "ce.weight": [0.1, 1.0, 1.0, 1.0],
        "kd.weight": [0.9, 0.0, 0.0, 0.0],
        "dkd.weight": [0.0, 1.0, 1.0, 0.0],
        "dkd.beta": [0.5, 0.5, 8.0, 0.5],
        "dist.weight": [0.0, 0.0, 0.0, 1.0],
    },
    "e3": {  # CE + cos, CE + MSE, KD (set to E1's best) + cos, cos only (no labels)
        "ce.weight": [1.0, 1.0, 0.1, 0.0],
        "kd.weight": [0.0, 0.0, 0.9, 0.0],
        "cos.weight": [1.0, 0.0, 1.0, 1.0],
        "mse.weight": [0.0, 1.0, 0.0, 0.0],
    },
    "e4": {"teacher.name": list(TEACHERS)},
}


def main(name: str, *flags: str) -> None:
    split = make_split(  # 10 named classes, and 40 more merged into "other"
        "tiny-imagenet",
        keep=[f"{i:03d}" for i in range(10)],
        num_other=40,
        train_fraction=0.7,
    )
    run(
        Path(__file__).with_name(f"{name}.yml"),
        ImageData("tiny-imagenet", split),
        None if "--as-written" in flags else ROWS[name],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
