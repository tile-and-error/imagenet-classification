import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

import torch

from lwfm.core.config import (
    ExperimentConfig,
    OutputConfig,
    RecipeConfig,
    TrainingConfig,
)
from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.data.modules import DataModule
from lwfm.evaluation.evaluator import Evaluator
from lwfm.evaluation.metrics import MetricBinding
from lwfm.loss.losses import LossComposer
from lwfm.orchestration.recipe import Recipe
from lwfm.orchestration.runcontext import (
    OptimizerFactory,
    RunContext,
    RunRecord,
    SchedulerFactory,
)
from lwfm.orchestration.stages import (
    BenchmarkStage,
    EvaluateStage,
    FitStage,
    Stage,
    StageResult,
)
from lwfm.results.router import OutputRouter
from lwfm.results.sinks import ConsoleSink, LocalFileSink, OutputSink, flatten
from lwfm.training.trainer import Trainer


class Experiment:
    """Runs a recipe's stages on one set of models, data and losses.

    `run()` starts a new run. `resume(output_dir)` carries on one that stopped:
    stages it completed are restored, not run again, and an unfinished fit carries
    on exactly from its `checkpoints/last.pt`. Either way the run gets a new output
    folder, holding `experiment.json` (its config and completed stages) for a later
    resume. Both train the models given here, so an Experiment runs once.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        models: list[ModelNode],
        data_module: DataModule,
        loss_composer: LossComposer,
        metric_bindings: list[MetricBinding],
        optimizer: OptimizerFactory,
        scheduler: SchedulerFactory | None = None,
    ) -> None:
        self.config = config

        batch = {
            "inputs": {"image": torch.rand(8, 3, 96, 96)},  # floats in [0, 1]
            "targets": {"class": torch.randint(0, 10, (8,))},
            "meta": {"sample_id": [f"s{i}" for i in range(8)]},
        }

        self.pipeline = ExecutionGraph(models, preflight_sample=batch)
        self.data_module = data_module
        self.loss_composer = loss_composer
        self.metric_bindings = metric_bindings
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.recipe = _build_recipe(config.recipe)
        self.context: RunContext | None = None  # set by run() or resume()

    def run(self) -> list[StageResult]:
        return self._execute(self._new_context())

    def resume(self, output_dir: str | Path) -> list[StageResult]:
        """Carries on the run that wrote `output_dir`, with the same config."""
        output_dir = Path(output_dir)
        record = RunRecord.load(output_dir)
        differences = config_differences(record.config, self.config)
        if len(differences) > 0:
            raise ValueError(
                f"the config differs from the one {output_dir} ran with:\n  "
                + "\n  ".join(differences)
            )
        if len(record.completed_stages) == len(self.recipe.stages):
            raise ValueError(f"{output_dir} completed every stage: nothing to resume")

        return self._execute(self._new_context(output_dir, record.completed_stages))

    def _new_context(
        self,
        resumed_from: Path | None = None,
        completed_stages: Sequence[str] = (),
    ) -> RunContext:
        """A new output folder, and the context the stages run in. Set as
        `self.context`, so a second run or resume is refused."""
        if self.context is not None:
            raise RuntimeError(
                "an Experiment runs once, as running trains its models: build a new one"
            )
        time_utc = datetime.now(UTC)
        # Not from `random`: seeding, or resuming a fit, would repeat earlier ids
        run_id = secrets.randbelow(9_000_000_000) + 1_000_000_000
        output_name = (
            f"{time_utc.strftime('%Y-%m-%d_%H-%M-%S')}_{self.config.name}_{run_id}"
        )
        output_dir = Path().cwd().parent / self.config.outputs.root / output_name

        self.context = RunContext(
            experiment_name=self.config.name,
            config=self.config,
            run_id=run_id,
            run_dir=Path.cwd(),
            output_dir=output_dir,
            execution_graph=self.pipeline,
            trainer=_build_trainer(self.config.training, self.config.device),
            evaluator=Evaluator(),
            output_router=OutputRouter(
                *_build_routers(self.config.outputs, output_dir)
            ),
            data_module=self.data_module,
            loss_composer=self.loss_composer,
            metric_bindings=self.metric_bindings,
            optimizer_builder=self.optimizer,
            scheduler_builder=self.scheduler,
            started_at=time_utc,
            resumed_from=resumed_from,
            completed_stages=list(completed_stages),
        )
        return self.context

    def _execute(self, context: RunContext) -> list[StageResult]:
        context.save_record()  # before any stage, so even an early crash can resume
        # The router records the run's status (and the traceback of a crash), then
        # closes its sinks
        with context.output_router:
            return self.recipe.execute(context)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Nothing to clean up, as run() and resume() close their sinks; kept so
        `with Experiment(...) as experiment:` still works."""


def config_differences(old: ExperimentConfig, new: ExperimentConfig) -> list[str]:
    """Each setting that differs, as `"training.optimizer.lr: 0.1 -> 0.05"`."""
    old_settings = flatten(old.model_dump(mode="json"))
    new_settings = flatten(new.model_dump(mode="json"))
    return [
        f"{key}: {old_settings.get(key)!r} -> {new_settings.get(key)!r}"
        for key in sorted(old_settings.keys() | new_settings.keys())
        if old_settings.get(key) != new_settings.get(key)
    ]


def _build_trainer(config: TrainingConfig, device: str) -> Trainer:  # noqa: ANN001
    return Trainer(
        device=device,
        max_epochs=config.max_epochs,
        max_steps=config.max_steps,
    )


def _build_routers(outputs: OutputConfig, file_dir: Path) -> list[OutputSink]:
    routers = []
    for i in range(len(outputs.sinks)):
        if outputs.sinks[i] == "local":
            routers.append(LocalFileSink(file_dir))
        elif outputs.sinks[i] == "console":
            routers.append(ConsoleSink())
        else:
            raise ValueError("Incorrect Router Type")
    return routers


STAGE_TYPES = {"fit": FitStage, "evaluate": EvaluateStage, "benchmark": BenchmarkStage}


def _build_stage(stage) -> Stage:  # noqa: ANN001
    if stage.type not in STAGE_TYPES:
        raise ValueError(f"Incorrect stage type {stage.type}")
    else:
        return STAGE_TYPES[stage.type]()


def _build_recipe(recipe: RecipeConfig) -> Recipe:  # noqa: ANN001
    stages = [_build_stage(stage) for stage in recipe.stages]
    return Recipe(stages)
