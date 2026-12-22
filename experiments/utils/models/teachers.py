"""Frozen pretrained teachers, with logits mapped to the student's classes."""

import math
from collections.abc import Callable
from functools import cache
from typing import cast

import torch
from torch import Tensor, nn
from torchmetrics.functional.classification import multiclass_f1_score
from torchvision.models import (
    ResNet34_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet34,
    resnet50,
    vit_b_16,
)
from torchvision.transforms import v2

from experiments.utils.data.images import ImageData
from experiments.utils.models.backbones import (
    NORMALIZE,
    DinoV2Classifier,
    DinoV2WithEmbed,
    ResNetWithEmbed,
    ViTWithEmbed,
)
from experiments.utils.paths import RUNS, pick_device


def dinov2_b14() -> nn.Module:
    # ":main" pins the branch, so a cached copy loads without internet access
    net = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14_lc")
    return DinoV2WithEmbed(cast(DinoV2Classifier, net))


TEACHERS: dict[str, Callable[[], nn.Module]] = {  # all read 224 px; ImageNet-1k top-1
    "resnet50": lambda: ResNetWithEmbed(  # 80.9, D = 2048
        resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    ),
    "resnet34": lambda: ResNetWithEmbed(  # 73.3, D = 512
        resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    ),
    "vit_b16": lambda: ViTWithEmbed(  # 81.1, D = 768
        vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    ),
    "vit_b16_swag": lambda: ViTWithEmbed(  # 81.9, D = 768
        vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)
    ),
    "dinov2_b14": dinov2_b14,  # 84.5, D = 768, self-supervised
}


def imagenet_teacher(name: str) -> nn.Sequential:
    resize = v2.Resize((224, 224), antialias=True)
    return nn.Sequential(resize, NORMALIZE, TEACHERS[name]())


@cache  # one pass per teacher and split, not one per trial
@torch.no_grad()
@torch.random.fork_rng()  # only the first trial runs this: keep its RNG like the rest
def teacher_outputs(data: ImageData, name: str, split: str) -> dict[str, Tensor]:
    """The teacher's ImageNet logits and embed, and the labels, for a whole split
    without augmentation."""
    device = pick_device()
    model = imagenet_teacher(name).eval().to(device)
    parts: dict[str, list[Tensor]] = {"logits": [], "embed": [], "labels": []}
    for batch in data.loader(split):
        for key, value in model(batch["inputs"]["image"].to(device)).items():
            parts[key].append(value.float().cpu())
        parts["labels"].append(batch["targets"]["class"])
    return {key: torch.cat(values) for key, values in parts.items()}


class ToStudentClasses(nn.Module):
    """Maps ImageNet logits to the student's classes: the `keep` logits in label
    order, then logsumexp(z[other]) - shift as "other". Merging n classes makes
    "other" likelier before the image is even seen; the shift corrects for that."""

    keep: Tensor
    other: Tensor

    def __init__(self, keep: list[int], other: list[int], shift: float):
        super().__init__()
        self.shift = shift
        self.register_buffer("keep", torch.tensor(keep), persistent=False)
        self.register_buffer(
            "other", torch.tensor(other, dtype=torch.long), persistent=False
        )

    def forward(self, out: dict[str, Tensor]) -> dict[str, Tensor]:
        z = out["logits"]
        logits = z[:, self.keep]
        if len(self.other) > 0:
            other = torch.logsumexp(z[:, self.other], dim=1, keepdim=True) - self.shift
            logits = torch.cat([logits, other], dim=1)
        return out | {"logits": logits}


@cache
def best_other_shift(data: ImageData, name: str) -> float:
    """The shift with the best val macro-F1, of 13 from 0 to 1.5 log n."""
    keep, other = data.teacher_classes()
    out = teacher_outputs(data, name, "val")

    def macro_f1(shift: float) -> float:
        logits = ToStudentClasses(keep, other, shift)(out)["logits"]
        return multiclass_f1_score(logits, out["labels"], data.num_classes).item()

    return max((i / 8 * math.log(len(other)) for i in range(13)), key=macro_f1)


HEADS: dict[str, Callable[[int, int], nn.Module]] = {
    "linear": nn.Linear,
    "mlp": lambda d, k: nn.Sequential(
        nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, k)
    ),
}


class TaskHead(nn.Module):
    """Logits from a head fitted on the teacher's embed (by old_kd's E0c)."""

    def __init__(self, data: ImageData, teacher: str, kind: str):
        super().__init__()
        path = RUNS / "cache" / f"head_{kind}_{teacher}_{data.name}.pt"
        saved = torch.load(path, weights_only=False)
        self.head = HEADS[kind](saved["dim"], saved["num_classes"])
        self.head.load_state_dict(saved["state_dict"])

    def forward(self, out: dict[str, Tensor]) -> dict[str, Tensor]:
        return out | {"logits": self.head(out["embed"])}


def make_teacher(data: ImageData, *, name: str, variant: str) -> nn.Module:
    if variant != "logits":
        return imagenet_teacher(name).append(TaskHead(data, name, variant))
    shift = best_other_shift(data, name) if data.has_other else 0.0
    mapped = ToStudentClasses(*data.teacher_classes(), shift)
    return imagenet_teacher(name).append(mapped)
