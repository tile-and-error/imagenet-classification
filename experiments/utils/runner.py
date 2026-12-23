"""Runs a YAML experiment. The factories below are keyed by YAML entry name, and take
that entry's `params`; add a model, loss or metric by adding it here."""

from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import TypedDict

import yaml
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import Metric
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from torchmetrics.regression import CosineSimilarity

from experiments.utils.data.images import ImageData
from experiments.utils.models.heads import Probe, make_projector
from experiments.utils.models.students import make_student
from experiments.utils.models.teachers import make_teacher
from experiments.utils.paths import RUNS, pick_device
from experiments.utils.training.losses import make_ce, make_dkd, make_kd, make_mse
from experiments.utils.training.optim import make_optimizer, make_scheduler
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.hyperparameters import HyperParameters, HyperparameterTable
from lwfm.orchestration.runcontext import RunRecord
from lwfm.techniques.distillation import DIST, EmbedCos


def model_factories(data: ImageData) -> dict[str, Callable[..., nn.Module]]:
    return {
        "student": partial(make_student, data),
        "teacher": partial(make_teacher, data),
        "projector": make_projector,
        "probe": partial(Probe, out_features=data.num_classes),
    }


def loss_factories(data: ImageData) -> dict[str, Callable[..., nn.Module]]:
    return {
        "ce": partial(make_ce, data),
        "kd": partial(make_kd, data),
        "dkd": partial(make_dkd, data),
        "dist": DIST,
        "cos": EmbedCos,
        "mse": partial(make_mse, data),
        "probe_ce": partial(make_ce, data),
    }


def metric_factories(data: ImageData) -> dict[str, Callable[..., Metric]]:
    k = data.num_classes
    return {
        "bal_acc": partial(MulticlassAccuracy, k, average="macro"),
        "macro_f1": partial(MulticlassF1Score, k, average="macro"),
        "top1": partial(MulticlassAccuracy, k, average="micro"),
        "probe_bal_acc": partial(MulticlassAccuracy, k, average="macro"),
        "embed_cos": partial(CosineSimilarity, reduction="mean"),
    }


def _used[T](factories: Mapping[str, T], entries: Iterable[str]) -> dict[str, T]:
    # Unknown entries are left for the builder to report
    return {name: factories[name] for name in entries if name in factories}


def run(path: Path, data: ImageData, rows: HyperparameterTable | None = None) -> None:
    """Runs a YAML experiment: a trial per row and seed, or as written without rows."""
    run_config(load_config(path), data, rows)


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))


class Setup(TypedDict):
    data_module: ImageData
    model_factories: Mapping[str, Callable[..., nn.Module]]
    loss_factories: Mapping[str, Callable[..., nn.Module]]
    metric_factories: Mapping[str, Callable[..., Metric]]
    optimizer_factory: Callable[..., Optimizer]
    scheduler_factory: Callable[..., LRScheduler]
    device: str
    sinks: list[str]
    output_root: Path


def _setup(config: ExperimentConfig, data: ImageData) -> Setup:
    """What a trial needs beyond its config, whether new or resumed."""
    return {
        "data_module": data,
        "model_factories": _used(model_factories(data), config.models),
        "loss_factories": _used(loss_factories(data), config.losses),
        "metric_factories": _used(metric_factories(data), config.metrics),
        "optimizer_factory": make_optimizer,
        "scheduler_factory": make_scheduler,
        "device": str(pick_device()),
        "sinks": ["local", "console"],
        "output_root": RUNS,
    }


def run_config(
    config: ExperimentConfig, data: ImageData, rows: HyperparameterTable | None = None
) -> None:
    ExperimentBuilder.build(
        config,
        None if rows is None else HyperParameters(rows),
        **_setup(config, data),
    ).run()


def resume_trial(trial: Path, data: ImageData) -> None:
    """Carries on one stopped trial, in a new folder. `trial` is its folder, relative
    to RUNS. Its config and seed are read from there, but `data` is not recorded: it
    must be what the trial was started with."""
    trial_dir = RUNS / trial
    config = RunRecord.load(trial_dir).config
    with ExperimentBuilder.resume(trial_dir, **_setup(config, data)) as resumed:
        resumed.run()
