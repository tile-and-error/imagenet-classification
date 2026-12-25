import secrets
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import torch.nn as nn
import yaml
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import Metric

from lwfm.core.config import (
    BenchmarkConfig,
    BenchmarkStep,
    EvaluateStep,
    ExperimentConfig,
    FitStep,
    RecipeStep,
    named_weights,
)
from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.core.types import Batch
from lwfm.data.modules import DataModule
from lwfm.evaluation.evaluator import Evaluator
from lwfm.evaluation.metrics import MetricBinding
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.orchestration.experiment import Experiment, Trial
from lwfm.orchestration.hyperparameters import HyperParameters
from lwfm.orchestration.recipe import Recipe
from lwfm.orchestration.runcontext import RunContext, RunRecord
from lwfm.orchestration.stages import (
    BenchmarkStage,
    EvaluateStage,
    FitStage,
    Stage,
    checkpoint_dir,
)
from lwfm.results.router import OutputRouter
from lwfm.results.sinks import ConsoleSink, LocalFileSink, OutputSink
from lwfm.training.trainer import JsonValue, Trainer, seed_everything


class ExperimentBuilder:
    @classmethod
    def build(
        cls,
        config: ExperimentConfig,
        hyperparameters: HyperParameters | None = None,
        *,
        data_module: DataModule,
        model_factories: Mapping[str, Callable[..., nn.Module]],
        loss_factories: Mapping[str, Callable[..., nn.Module]],
        metric_factories: Mapping[str, Callable[..., Metric]],
        optimizer_factory: Callable[..., Optimizer],
        scheduler_factory: Callable[..., LRScheduler] | None = None,
        device: str = "cpu",
        sinks: Sequence[str] = ("console",),
        output_root: Path = Path("runs"),
        manifest: Mapping[str, JsonValue] | None = None,
    ) -> Experiment:
        """One trial per row of `hyperparameters` and seed in `config.seeds`.

        Each row sets `<entry>.<param>` addresses (e.g. `optimizer.lr`) in the config,
        and every row is checked before anything is built. Without `hyperparameters`,
        the config runs as written. Factories are keyed by entry name and called with
        the entry's `params`. The `local` sink adds the fields of `manifest` to every
        trial's `manifest.json`. Use it for what the config does not hold, e.g. the
        dataset."""
        _check_buildable(
            config, model_factories, loss_factories, metric_factories, scheduler_factory
        )
        if hyperparameters is not None and len(hyperparameters) == 0:
            raise ValueError("hyperparameters has no rows")
        if hyperparameters is not None and "test" in _splits(config.recipe):
            raise ValueError("an experiment with hyperparameters may not use test")
        configs = (
            [config]
            if hyperparameters is None
            else [config.with_values(row) for row in hyperparameters]
        )

        started_at = datetime.now(UTC)
        experiment_dir = output_root / config.name / f"{started_at:%Y-%m-%d_%H-%M-%S}"

        def trials() -> Iterator[Trial]:
            for index, trial_config in enumerate(configs):
                for seed in trial_config.seeds:
                    yield cls._build_trial(
                        trial_config,
                        seed,
                        experiment_dir / f"t{index:03d}_s{seed}",
                        data_module=data_module,
                        model_factories=model_factories,
                        loss_factories=loss_factories,
                        metric_factories=metric_factories,
                        optimizer_factory=optimizer_factory,
                        scheduler_factory=scheduler_factory,
                        device=device,
                        sinks=sinks,
                        manifest=manifest,
                    )

        return Experiment(trials())

    @classmethod
    def build_from_yaml(
        cls,
        yaml_path: Path,
        hyperparameters: HyperParameters | None = None,
        *,
        data_module: DataModule,
        model_factories: Mapping[str, Callable[..., nn.Module]],
        loss_factories: Mapping[str, Callable[..., nn.Module]],
        metric_factories: Mapping[str, Callable[..., Metric]],
        optimizer_factory: Callable[..., Optimizer],
        scheduler_factory: Callable[..., LRScheduler] | None = None,
        device: str = "cpu",
        sinks: Sequence[str] = ("console",),
        output_root: Path = Path("runs"),
    ) -> Experiment:
        return cls.build(
            _load_yaml_config(yaml_path),
            hyperparameters,
            data_module=data_module,
            model_factories=model_factories,
            loss_factories=loss_factories,
            metric_factories=metric_factories,
            optimizer_factory=optimizer_factory,
            scheduler_factory=scheduler_factory,
            device=device,
            sinks=sinks,
            output_root=output_root,
        )

    @classmethod
    def resume(
        cls,
        trial_dir: Path,
        *,
        data_module: DataModule,
        model_factories: Mapping[str, Callable[..., nn.Module]],
        loss_factories: Mapping[str, Callable[..., nn.Module]],
        metric_factories: Mapping[str, Callable[..., Metric]],
        optimizer_factory: Callable[..., Optimizer],
        scheduler_factory: Callable[..., LRScheduler] | None = None,
        device: str = "cpu",
        sinks: Sequence[str] = ("console",),
        output_root: Path = Path("runs"),
        manifest: Mapping[str, JsonValue] | None = None,
    ) -> Trial:
        """Carries on the trial that wrote `trial_dir` in a new folder, with the config
        and seed it recorded. Completed stages are restored rather than run again, and
        an unfinished fit carries on exactly from its last checkpoint. The factories
        must build what they built for that trial. `manifest` is as in `build`, and the
        fields recorded in `trial_dir` are not carried over."""
        record = RunRecord.load(trial_dir)
        config = record.config
        _check_buildable(
            config, model_factories, loss_factories, metric_factories, scheduler_factory
        )
        if len(record.completed_stages) == len(config.recipe):
            raise ValueError(f"{trial_dir} completed every stage: nothing to resume")
        _check_best_saved(trial_dir, config, record.completed_stages)
        started_at = datetime.now(UTC)
        output_dir = (
            output_root
            / config.name
            / f"{started_at:%Y-%m-%d_%H-%M-%S}"
            / trial_dir.name
        )
        if output_dir.exists():  # e.g. resumed within a second of being written
            raise FileExistsError(f"{output_dir} exists")

        return cls._build_trial(
            config,
            record.seed,
            output_dir,
            data_module=data_module,
            model_factories=model_factories,
            loss_factories=loss_factories,
            metric_factories=metric_factories,
            optimizer_factory=optimizer_factory,
            scheduler_factory=scheduler_factory,
            device=device,
            sinks=sinks,
            manifest=manifest,
            resumed_from=trial_dir,
            completed_stages=record.completed_stages,
        )

    @classmethod
    def _build_trial(
        cls,
        config: ExperimentConfig,
        seed: int,
        output_dir: Path,
        *,
        data_module: DataModule,
        model_factories: Mapping[str, Callable[..., nn.Module]],
        loss_factories: Mapping[str, Callable[..., nn.Module]],
        metric_factories: Mapping[str, Callable[..., Metric]],
        optimizer_factory: Callable[..., Optimizer],
        scheduler_factory: Callable[..., LRScheduler] | None,
        device: str,
        sinks: Sequence[str],
        manifest: Mapping[str, JsonValue] | None,
        resumed_from: Path | None = None,
        completed_stages: Sequence[str] = (),
    ) -> Trial:
        seed_everything(seed)  # before any factory, so weights depend on the seed
        training = config.training
        models = [
            ModelNode(
                name,
                model_factories[name](**model.params),
                inputs=model.inputs or [],
                outputs=model.outputs or [],
                frozen=model.frozen,
            )
            for name, model in config.models.items()
        ]
        losses = [
            LossBinding(
                name,
                loss_factories[name](**loss.factory_params),
                loss.inputs,
                loss.weight,
            )
            for name, loss in config.losses.items()
            if loss.weight > 0  # a zero weight removes the term entirely
        ]
        metrics = [
            MetricBinding(name, metric_factories[name](**metric.params), metric.inputs)
            for name, metric in config.metrics.items()
        ]
        scheduler_builder = None
        if config.scheduler is not None and scheduler_factory is not None:
            scheduler_builder = partial(scheduler_factory, **config.scheduler.params)

        # Before the sinks open, as a trial that can't be built must leave no folder
        # that says it is running
        loss_composer = LossComposer(losses)
        recipe = Recipe([_build_stage(step, config) for step in config.recipe])

        context = RunContext(
            experiment_name=config.name,
            config=config,
            run_id=1_000_000_000 + secrets.randbelow(9_000_000_000),
            run_dir=Path.cwd(),
            output_dir=output_dir,
            execution_graph=ExecutionGraph(
                models, preflight_sample=_preflight_sample(data_module)
            ),
            trainer=Trainer(
                device=device,
                max_epochs=training.max_epochs,
                max_steps=training.max_steps,
                precision=training.precision,
                accumulate_grad_batches=training.accumulate_grad_batches,
                gradient_clip_norm=training.clip_grad_norm,
                val_every_n_steps=training.val_every_n_steps,
            ),
            evaluator=Evaluator(),
            output_router=OutputRouter(*_build_sinks(sinks, output_dir, manifest)),
            data_module=data_module,
            loss_composer=loss_composer,
            metric_bindings=metrics,
            optimizer_builder=partial(optimizer_factory, **config.optimizer.params),
            scheduler_builder=scheduler_builder,
            seed=seed,
            started_at=datetime.now(UTC),
            resumed_from=resumed_from,
            completed_stages=list(completed_stages),
        )

        return Trial(context, recipe)


def _load_yaml_config(path: Path) -> ExperimentConfig:
    with path.open("r") as yaml_file:
        raw_config = yaml.safe_load(yaml_file)
    if raw_config is None:
        raise ValueError(f"{path} is empty YAML")

    return ExperimentConfig.model_validate(raw_config)


def _check_buildable(
    config: ExperimentConfig,
    model_factories: Mapping[str, Callable[..., nn.Module]],
    loss_factories: Mapping[str, Callable[..., nn.Module]],
    metric_factories: Mapping[str, Callable[..., Metric]],
    scheduler_factory: Callable[..., LRScheduler] | None,
) -> None:
    _check_factories("models", config.models, model_factories)
    _check_factories("losses", config.losses, loss_factories)
    _check_factories("metrics", config.metrics, metric_factories)
    if config.scheduler is not None and scheduler_factory is None:
        raise ValueError("the config has a scheduler but no scheduler_factory")
    if any(model.ema_of is not None for model in config.models.values()):
        raise NotImplementedError("ema_of nodes are not supported yet")
    for step in config.recipe:
        if isinstance(step, BenchmarkStep):
            _benchmark_node(step.benchmark, config)


def _check_best_saved(
    trial_dir: Path, config: ExperimentConfig, completed_stages: Sequence[str]
) -> None:
    remaining = config.recipe[len(completed_stages) :]
    for weights in sorted(named_weights(remaining)):
        fit, _, output = weights.partition(".")
        if output != "best" or fit not in completed_stages:
            continue
        paths = [checkpoint_dir(fit) / n / "best.pt" for n in config.trained_nodes]
        missing = [str(path) for path in paths if not (trial_dir / path).exists()]
        if len(missing) > 0:
            raise FileNotFoundError(
                f"{trial_dir} can't be resumed: {weights} needs {missing}. It "
                "was run before lwfm saved the best weights, so start it again"
            )


def _check_factories(
    section: str, entries: Iterable[str], factories: Iterable[str]
) -> None:
    if set(entries) != set(factories):
        missing = sorted(set(entries) - set(factories))
        extra = sorted(set(factories) - set(entries))
        raise ValueError(
            f"{section}: every entry needs exactly one factory "
            f"(missing {missing}, no entry for {extra})"
        )


def _preflight_sample(data_module: DataModule) -> Batch:
    data_module.setup("fit")
    return next(iter(data_module.train_dataloader()))


def _build_sinks(
    names: Sequence[str],
    output_dir: Path,
    manifest: Mapping[str, JsonValue] | None,
) -> list[OutputSink]:
    sinks: list[OutputSink] = []
    for name in names:
        if name == "local":
            sinks.append(LocalFileSink(output_dir, manifest))
        elif name == "console":
            sinks.append(ConsoleSink())
        else:
            raise ValueError(f"Incorrect sink type {name}")
    return sinks


def _splits(recipe: Iterable[RecipeStep]) -> set[str]:
    splits: set[str] = set()
    for step in recipe:
        match step:
            case FitStep(fit=fit):
                splits.update({fit.train_split, fit.val_split or fit.train_split})
            case EvaluateStep(evaluate=evaluate):
                splits.add(evaluate.split)
            case BenchmarkStep():
                pass
    return splits


def _benchmark_node(benchmark: BenchmarkConfig, config: ExperimentConfig) -> str:
    """The node to measure, either `benchmark.node` or the only deployed node."""
    deployed = config.deployed_nodes
    if benchmark.node is None and len(deployed) > 1:
        raise ValueError(f"{benchmark.name}: set node to one of {deployed}")
    node = deployed[0] if benchmark.node is None else benchmark.node
    if node not in deployed:
        raise ValueError(f"{benchmark.name}: {node} is not a deployed node {deployed}")
    inputs = config.models[node].inputs or []
    if len(inputs) != 1 or not inputs[0].startswith("inputs."):
        raise ValueError(
            f"{benchmark.name}: {node} must read one batch input to be measured "
            f"alone, not {inputs}"
        )
    return node


def _build_stage(step: RecipeStep, config: ExperimentConfig) -> Stage:
    match step:
        case FitStep(fit=fit):
            return FitStage(fit.name, fit.train_split, fit.val_split)
        case EvaluateStep(evaluate=evaluate):
            return EvaluateStage(
                evaluate.name, evaluate.split, evaluate.weights, evaluate.metrics
            )
        case BenchmarkStep(benchmark=benchmark):
            return BenchmarkStage(
                benchmark.name,
                _benchmark_node(benchmark, config),
                benchmark.weights,
                batch_sizes=benchmark.batch_sizes,
                weight_bits=benchmark.weight_bits,
            )
