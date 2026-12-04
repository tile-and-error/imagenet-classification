import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

from collections.abc import Iterable
from functools import partial

import torch
import torchvision.models
from torch import nn
from torchmetrics.classification import MulticlassAccuracy
from torchvision.transforms import v2

from experiments.datamodule.fakeclassification import FakeClassificationDataModule
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.hyperparameters import HyperParameters

## == START YOUR CONFIG HERE == ##


# Factories: one per YAML entry, keyed by entry name; required kwargs are its params
def make_student() -> nn.Module:
    normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return nn.Sequential(normalize, torchvision.models.resnet18(num_classes=10))


def make_sgd(parameters: Iterable[nn.Parameter], *, lr: float) -> torch.optim.SGD:
    return torch.optim.SGD(parameters, lr=lr)


model_factories = {"student": make_student}
loss_factories = {"ce": nn.CrossEntropyLoss}
metric_factories = {
    "top1": partial(MulticlassAccuracy, num_classes=10, top_k=1, average="micro"),
    "top5": partial(MulticlassAccuracy, num_classes=10, top_k=5, average="micro"),
}

# Data comes from Python, shared by every trial
data_module = FakeClassificationDataModule(
    seed=42,
    num_classes=10,
    num_train=32,
    num_val=16,
    image_size=(64, 64),
    batch_size=8,
)

# One trial per row; names are <entry>.<param> addresses
hyperparameters = HyperParameters({"optimizer.lr": [0.01, 0.001]})

## == END YOUR CONFIG HERE   == ##

yaml_path = Path.cwd().parent / "configs/experiments/smoke.yaml"

experiment = ExperimentBuilder.build_from_yaml(
    yaml_path,
    hyperparameters,
    data_module=data_module,
    model_factories=model_factories,
    loss_factories=loss_factories,
    metric_factories=metric_factories,
    optimizer_factory=make_sgd,
    scheduler_factory=torch.optim.lr_scheduler.CosineAnnealingLR,
    device="cpu",
    sinks=["local", "console"],
    output_root=Path.cwd().parent / "runs",
)

experiment.run()
