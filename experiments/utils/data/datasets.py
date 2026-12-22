"""The datasets: where each lives, its transforms and its ImageNet-1k classes."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torchvision.transforms import v2

from experiments.utils.paths import REPO


@dataclass(frozen=True)
class DatasetSpec:
    """Images at root/{train,test}/<class folder>/, as float tensors in [0, 1]: each
    model normalises its own input, so teacher and student can share one view."""

    root: Path
    image_size: int
    train_transform: v2.Transform
    eval_transform: v2.Transform
    imagenet_index: Callable[[str], int | None]  # class folder -> ImageNet-1k index


@cache
def tiny_mapping() -> dict[str, dict[str, int | None]]:
    # imagenet_1k is null for the 18 classes that are not in ImageNet-1k
    return json.loads((REPO / "download/imagenet_mapping.json").read_text())


TO_FLOAT = v2.ToDtype(torch.float32, scale=True)


DATASETS = {
    "tiny-imagenet": DatasetSpec(
        REPO / "data/tiny-imagenet",
        image_size=64,
        train_transform=v2.Compose(
            [
                v2.RandomResizedCrop(64, scale=(0.25, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                TO_FLOAT,
            ]
        ),
        eval_transform=TO_FLOAT,
        imagenet_index=lambda folder: tiny_mapping()[folder]["imagenet_1k"],
    ),
    "imagenet-1k": DatasetSpec(
        REPO / "data/imagenet-1k",
        image_size=224,
        train_transform=v2.Compose(
            [
                v2.RandomResizedCrop(224, antialias=True),
                v2.RandomHorizontalFlip(),
                TO_FLOAT,
            ]
        ),
        eval_transform=v2.Compose(
            [v2.Resize(256, antialias=True), v2.CenterCrop(224), TO_FLOAT]
        ),
        imagenet_index=int,  # folders 000-999 are in ImageNet-1k's order
    ),
}
