import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

import torch
import torchvision.models

## == START YOUR CONFIG HERE == ##
from torch import nn
from torchmetrics.classification import MulticlassAccuracy

# Import required classes
from experiments.datamodule.fakeclassification import FakeClassificationDataModule
from lwfm.orchestration.builder import ExperimentBuilder

# Define mappings for YAML File
model_mappings = {"resnet18": torchvision.models.resnet18}

data_module_mappings = {"fake_classification": FakeClassificationDataModule}

preprocessing_mappings = {}  # Only required for custom preprocessing

loss_mappings = {"cross_entropy": nn.CrossEntropyLoss}

metric_mappings = {"topk_accuracy": MulticlassAccuracy}

optimizer_mappings = {"sgd": torch.optim.SGD}

scheduler_mappings = {"cosine_annealing_lr": torch.optim.lr_scheduler.CosineAnnealingLR}

## == END YOUR CONFIG HERE   == ##

## == FOR NOTEBOOK USE ONLY == ##

yaml_path = Path.cwd().parent / "configs/experiments/smoke.yaml"

## == END NOTEBOOK USE ONLY == ##

with ExperimentBuilder.build_from_yaml(
    yaml_path,
    hyperparameters={},  # no hyperparameter table yet
    model_mappings=model_mappings,
    data_module_mappings=data_module_mappings,
    preprocessing_mappings=preprocessing_mappings,
    loss_mappings=loss_mappings,
    metric_mappings=metric_mappings,
    optimizer_mappings=optimizer_mappings,
    scheduler_mappings=scheduler_mappings,
) as experiment:
    experiment.run()
