import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

from lwfm.orchestration.builder import ExperimentBuilder

## == START YOUR CONFIG HERE == ##
from torch import nn
import torchvision.models
import torch
from torchmetrics.classification import MulticlassAccuracy

# Import required classes
from experiments.datamodule.fakeclassification import FakeClassificationDataModule

# Define mappings for YAML File
model_mappings = {
    "resnet18": torchvision.models.resnet18
}

data_module_mappings = {
    "fake_classification": FakeClassificationDataModule
}

preprocessing_mappings = {} # Only required for custom preprocessing

loss_mappings = {
    "cross_entropy": nn.CrossEntropyLoss
}

metric_mappings = {
    "topk_accuracy": MulticlassAccuracy
}

optimizer_mappings = {
    "sgd": torch.optim.SGD
}

scheduler_mappings = {
    "cosine_annealing_lr": torch.optim.lr_scheduler.CosineAnnealingLR
}

## == END YOUR CONFIG HERE   == ##

## == FOR NOTEBOOK USE ONLY == ##

yaml_path = Path.cwd().parent / "configs/experiments/smoke.yaml"

## == END NOTEBOOK USE ONLY == ##

with ExperimentBuilder.build(
    model_mappings,
    data_module_mappings,
    preprocessing_mappings,
    loss_mappings,
    metric_mappings,
    optimizer_mappings,
    scheduler_mappings,
    yaml_path=yaml_path
) as experiment:
    experiment.run()