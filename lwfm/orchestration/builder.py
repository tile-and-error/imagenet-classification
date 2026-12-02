from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path

import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import Metric
from torchvision.transforms import v2

from lwfm.core.config import (
    DataConfig,
    LossConfig,
    MetricConfig,
    ModelConfig,
    OptimizerConfig,
    PreprocessingConfig,
    SchedulerConfig,
)
from lwfm.core.graph import ModelNode
from lwfm.core.yamlutil import load_yaml_config
from lwfm.data.modules import DataModule
from lwfm.evaluation.metrics import MetricBinding
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.orchestration.experiment import Experiment, Trial
from lwfm.orchestration.hyperparameters import HyperparameterTable


class ExperimentBuilder:
    @staticmethod
    def _build_preprocessing(config: PreprocessingConfig) -> list[nn.Module]:
        preprocessing = []

        if config.resize is not None:
            preprocessing.append(v2.Resize(tuple(config.resize), antialias=True))
        if config.normalization is not None:
            preprocessing.append(
                v2.Normalize(config.normalization.mean, config.normalization.std)
            )

        return preprocessing

    @staticmethod
    def _build_model(
        mappings: Mapping[str, Callable[..., nn.Module]], config: ModelConfig
    ) -> ModelNode:
        model_name = config.name

        if model_name not in mappings:
            raise ValueError(f"Model mapping not provied for type {model_name}")

        base_model = mappings[model_name](weights=None, num_classes=config.num_classes)

        preprocessing = config.preprocess

        if preprocessing is not None:
            model_with_preprocessing = ExperimentBuilder._build_preprocessing(
                preprocessing
            ) + [base_model]
            model = nn.Sequential(*model_with_preprocessing)
        else:
            model = base_model

        model_node = ModelNode(
            name=config.node, module=model, inputs=config.inputs, outputs=config.outputs
        )

        return model_node

    @staticmethod
    def _build_data_module(
        mappings: Mapping[str, Callable[..., DataModule]], config: DataConfig, seed: int
    ) -> DataModule:
        if config.type not in mappings:
            raise ValueError(f"Data Module mapping not provided for {config.type}")

        return mappings[config.type](
            seed,
            config.num_classes,
            config.num_train,
            config.num_val,
            config.image_size,
            config.batch_size,
            config.num_workers,
        )

    @staticmethod
    def _build_loss_binding(
        mappings: Mapping[str, Callable[..., nn.Module]], config: LossConfig
    ) -> LossBinding:
        if config.type not in mappings:
            raise ValueError(f"Loss mapping not proivded for {config.type}")

        loss = mappings[config.type]()

        return LossBinding(config.name, loss, config.inputs, config.weight)

    @staticmethod
    def _build_loss_composer(
        mappings: Mapping[str, Callable[..., nn.Module]], config: list[LossConfig]
    ) -> LossComposer:
        loss_bindings = [
            ExperimentBuilder._build_loss_binding(mappings, loss_config)
            for loss_config in config
        ]

        return LossComposer(loss_bindings)

    @staticmethod
    def _build_metric(
        mappings: Mapping[str, Callable[..., Metric]], config: MetricConfig
    ) -> Metric:
        if config.type not in mappings:
            raise ValueError(f"Metric mapping not provided for {config.type}")

        return mappings[config.type](**config.kwargs)

    @staticmethod
    def _build_metric_bindings(
        mappings: Mapping[str, Callable[..., Metric]], config: list[MetricConfig]
    ) -> list[MetricBinding]:
        metric_bindings = [
            MetricBinding(
                metric_config.name,
                ExperimentBuilder._build_metric(mappings, metric_config),
                metric_config.inputs,
            )
            for metric_config in config
        ]

        return metric_bindings

    @staticmethod
    def _build_optimizer(
        mappings: Mapping[str, Callable[..., Optimizer]],
        config: OptimizerConfig,
        parameters: Iterable[nn.Parameter],
    ) -> Optimizer:
        if config.name not in mappings:
            raise ValueError(f"Optimizer mapping not provided for {config.name}")

        optimizer = mappings[config.name](parameters, lr=config.lr)

        return optimizer

    @staticmethod
    def _build_scheduler(
        mappings: Mapping[str, Callable[..., LRScheduler]],
        config: SchedulerConfig,
        optimizer: Optimizer,
        epochs: int,
        train_len: int,
    ) -> LRScheduler:
        if config.name not in mappings:
            raise ValueError(f"Scheduler mapping not provided for {config.name}")

        scheduler = mappings[config.name](optimizer, T_max=epochs * train_len)

        return scheduler

    @classmethod
    def _build_trial(
        cls,
        config,
        model_mappings: Mapping[str, Callable[..., nn.Module]],
        data_module_mappings: Mapping[str, Callable[..., DataModule]],
        preprocessing_mappings: Mapping[str, Callable[..., nn.Module]],
        loss_mappings: Mapping[str, Callable[..., nn.Module]],
        metric_mappings: Mapping[str, Callable[..., Metric]],
        optimizer_mappings: Mapping[str, Callable[..., Optimizer]],
        scheduler_mappings: Mapping[str, Callable[..., LRScheduler]],
    ) -> Trial:

        models = [cls._build_model(model_mappings, config.model)]
        data_module = cls._build_data_module(
            data_module_mappings, config.data, config.seed
        )
        loss_composer = cls._build_loss_composer(loss_mappings, config.losses)
        metric_bindings = cls._build_metric_bindings(metric_mappings, config.metrics)
        optimizer = partial(
            cls._build_optimizer, optimizer_mappings, config.training.optimizer
        )
        if config.training.scheduler is not None:
            scheduler = partial(
                cls._build_scheduler, scheduler_mappings, config.training.scheduler
            )
        else:
            scheduler = None

        return Trial(
            config,
            models=models,
            data_module=data_module,
            loss_composer=loss_composer,
            metric_bindings=metric_bindings,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    @classmethod
    def _build_from_yaml(
        cls,
        yaml_path: Path,
        *,
        hyperparameters: HyperparameterTable,
        model_mappings: Mapping[str, Callable[..., nn.Module]],
        data_module_mappings: Mapping[str, Callable[..., DataModule]],
        preprocessing_mappings: Mapping[str, Callable[..., nn.Module]],
        loss_mappings: Mapping[str, Callable[..., nn.Module]],
        metric_mappings: Mapping[str, Callable[..., Metric]],
        optimizer_mappings: Mapping[str, Callable[..., Optimizer]],
        scheduler_mappings: Mapping[str, Callable[..., LRScheduler]],
    ) -> Experiment:
        config = load_yaml_config(yaml_path)

        trials = (
            cls._build_trial(
                config,
                model_mappings,
                data_module_mappings,
                preprocessing_mappings,
                loss_mappings,
                metric_mappings,
                optimizer_mappings,
                scheduler_mappings
            )
            # for something in HyperparameterTable
        )

        return Experiment(trials)
