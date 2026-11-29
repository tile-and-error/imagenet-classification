from typing import Any, Callable

from lwfm.core.args import get_yaml_file
from lwfm.core.yamlutil import load_yaml_config
from lwfm.core.graph import ModelNode
from lwfm.core.config import *
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.data.modules import DataModule
from lwfm.evaluation.metrics import MetricBinding
from torchmetrics import Metric
from lwfm.orchestration.experiment import Experiment

import torch.nn as nn
from torchvision.transforms import v2

from functools import partial

class ExperimentBuilder:
    @staticmethod
    def build_preprocessing(config: PreprocessingConfig) -> list[nn.Module]:
        preprocessing = []

        if config.resize is not None:
            preprocessing.append(v2.Resize(tuple(config.resize), antialias=True))
        if config.normalization is not None:
            preprocessing.append(
                v2.Normalize(
                    config.normalization.mean, config.normalization.std
                )
            )

        return preprocessing

    @staticmethod
    def build_model(mappings: dict[str, Callable[..., nn.Module]], config: ModelConfig) -> ModelNode:
        model_name = config.name

        if model_name not in mappings:
            raise ValueError(f"Model mapping not provied for type {model_name}")

        base_model = mappings[model_name](
            weights=None,
            num_classes=config.num_classes
        )

        preprocessing = config.preprocess

        if preprocessing is not None:
            model_with_preprocessing = ExperimentBuilder.build_preprocessing(preprocessing) + [base_model]
            model = nn.Sequential(*model_with_preprocessing)
        else:
            model = base_model

        model_node = ModelNode(
            name=config.node,
            module=model,
            inputs=config.inputs,
            outputs=config.outputs
        )

        return model_node

    @staticmethod
    def build_data_module(mappings: dict[str, Callable[..., DataModule]], config: DataConfig, seed: int) -> DataModule:
        if config.type not in mappings:
            raise ValueError(f"Data Module mapping not provided for {config.type}")

        return mappings[config.type](
            seed,
            config.num_classes,
            config.num_train,
            config.num_val,
            config.image_size,
            config.batch_size,
            config.num_workers
        )

    @staticmethod
    def build_loss_binding(mappings: dict[str, Callable[..., nn.Module]], config: LossConfig) -> LossBinding:
        if config.type not in mappings:
            raise ValueError(f"Loss mapping not proivded for {config.type}")

        loss = mappings[config.type]()

        return LossBinding(config.name, loss, config.inputs, config.weight)

    @staticmethod
    def build_loss_composer(mappings: dict[str, Callable[..., nn.Module]], config: list[LossConfig]) -> LossComposer:
        loss_bindings = [ExperimentBuilder.build_loss_binding(mappings, loss_config) for loss_config in config]

        return LossComposer(loss_bindings)

    @staticmethod
    def build_metric(mappings: dict[str, Callable[..., Metric]], config: MetricConfig) -> Metric:
        if config.type not in mappings:
            raise ValueError(f"Metric mapping not provided for {config.type}")

        return mappings[config.type](**config.kwargs)

    @staticmethod
    def build_metric_bindings(mappings: dict[str, Callable[..., Metric]], config: list[MetricConfig]) -> list[MetricBinding]:
        metric_bindings = [
            MetricBinding(
                metric_config.name, ExperimentBuilder.build_metric(mappings, metric_config), metric_config.inputs
            )
            for metric_config in config
        ]

        return metric_bindings

    @staticmethod
    def build_optimizer(mappings: dict[str, Callable[..., nn.Module]], config: OptimizerConfig, parameters) -> nn.Module:
        if config.name not in mappings:
            raise ValueError(f"Optimizer mapping not provided for {config.name}")

        optimizer = mappings[config.name](
            parameters,
            lr=config.lr
        )

        return optimizer

    @staticmethod
    def build_scheduler(mappings: dict[str, Callable[..., nn.Module]], config: SchedulerConfig, optimizer, epochs, train_len) -> nn.Module:
        if config.name not in mappings:
            raise ValueError(f"Scheduler mapping not provided for {config.name}")

        scheduler = mappings[config.name](
            optimizer,
            T_max=epochs * train_len
        )

        return scheduler

    @classmethod
    def build(cls,
              model_mappings,
              data_module_mappings,
              preprocessing_mappings,
              loss_mappings,
              metric_mappings,
              optimizer_mappings,
              scheduler_mappings,
              yaml_path=None
    ) -> Experiment:
        if yaml_path is None:
            yaml_path = get_yaml_file()
        config = load_yaml_config(yaml_path)

        models = [cls.build_model(model_mappings, config.model)]
        data_module = cls.build_data_module(data_module_mappings, config.data, config.seed)
        loss_composer = cls.build_loss_composer(loss_mappings, config.losses)
        metric_bindings = cls.build_metric_bindings(metric_mappings, config.metrics)
        optimizer = partial(cls.build_optimizer, optimizer_mappings, config.training.optimizer)
        if config.training.scheduler is not None:
            scheduler = partial(cls.build_scheduler, scheduler_mappings, config.training.scheduler)
        else:
            scheduler = None

        return Experiment(
            config,
            models,
            data_module,
            loss_composer,
            metric_bindings,
            optimizer,
            scheduler
        )