import shutil
from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch.utils.data import DataLoader

from lwfm.core.config import named_weights
from lwfm.core.graph import ModelNode
from lwfm.core.names import resolve_all
from lwfm.data.modules import DataModule
from lwfm.evaluation.benchmarks import inference_cost, weight_dtypes
from lwfm.orchestration.runcontext import RunContext
from lwfm.results.events import RunEvent
from lwfm.training.callbacks import ModelCheckpoint


@dataclass
class StageResult:
    artifacts: dict[str, str]  # name -> path inside the run directory
    measurements: Mapping[str, float | int | str]
    status: str = "completed"


class Stage(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def execute(self, ctx: RunContext) -> StageResult: ...

    def restore(self, ctx: RunContext) -> None:
        """Replaces `execute` when resuming a run that completed this stage, and leaves
        `ctx` as `execute` would have. Most stages change nothing later stages use, so
        there is nothing to restore."""
        return None


def split_loader(data_module: DataModule, split: str) -> DataLoader:
    loaders = {
        "train": data_module.train_dataloader,
        "val": data_module.val_dataloader,
        "test": data_module.test_dataloader,
    }
    if split not in loaders:
        raise ValueError(f"Incorrect split {split}")
    return loaders[split]()


def checkpoint_dir(fit: str) -> Path:
    """Within the run directory, with a folder in it per node. There is one per fit
    (stage names are unique), so a later fit keeps an earlier one's checkpoints."""
    return Path("checkpoints", fit)


@contextmanager
def loaded_weights(ctx: RunContext, weights: str) -> Generator[None]:
    """Gives the graph `<fit>.best` or `<fit>.last` for the length of a `with` block.
    Its own weights then return, so a later fit starts where it would have anyway.

    Loads every trained node, not only the deployed ones, so a metric on a training-only
    node (e.g. a probe) scores it at the same step as the student."""
    fit, _, output = weights.partition(".")
    graph = ctx.execution_graph
    own_weights = graph.state_dict()
    for name, value in own_weights.items():
        # On the CPU because the graph and its teachers may take room the stage needs
        own_weights[name] = value.to("cpu", copy=True)
    try:
        if output == "last":
            _load_last(ctx, fit)
        else:
            for node in ctx.config.trained_nodes:
                best = ctx.output_dir / checkpoint_dir(fit) / node / "best.pt"
                graph.deployable_model(node).load_state_dict(
                    torch.load(best, map_location="cpu", weights_only=True)
                )
        yield
    finally:
        graph.load_state_dict(own_weights)


def _load_last(ctx: RunContext, fit: str) -> None:
    last = torch.load(
        ctx.output_dir / _last_path(ctx, fit), map_location="cpu", weights_only=True
    )
    ctx.execution_graph.load_state_dict(last["graph"])


def _last_path(ctx: RunContext, fit: str) -> Path:
    # Every deployed node's last.pt holds the same training state, so read the first
    return checkpoint_dir(fit) / ctx.config.deployed_nodes[0] / "last.pt"


class FitStage(Stage):
    def __init__(
        self, name: str, train_split: str = "train", val_split: str | None = None
    ) -> None:
        super().__init__(name)
        self.train_split = train_split
        self.val_split = val_split

    def execute(self, ctx: RunContext) -> StageResult:
        graph = ctx.execution_graph
        ctx.data_module.setup("fit")
        train_loader = split_loader(ctx.data_module, self.train_split)
        val_loader = None  # metrics are only computed on validation
        if self.val_split is not None:
            val_loader = split_loader(ctx.data_module, self.val_split)
        graph.to(ctx.trainer.device)  # first, as some optimizers make state at init
        optimizer = ctx.optimizer_builder(
            p for p in graph.parameters() if p.requires_grad
        )

        extra_config = {}
        if ctx.config.scheduler is not None:
            if ctx.scheduler_builder is None:
                raise ValueError("scheduler is set but no scheduler builder was given")
            extra_config["scheduler"] = ctx.scheduler_builder(optimizer)
            extra_config["scheduler_interval"] = ctx.config.scheduler.interval

        # Saved even after a crash. Each deployed node gets its last weights and the
        # training state (last.pt) to resume from. With validation, it also gets its
        # best weights, as do the training-only nodes if a stage will load them
        deployed = ctx.config.deployed_nodes
        nodes = list(deployed)
        best_is_needed = f"{self.name}.best" in named_weights(ctx.config.recipe)
        if best_is_needed:
            nodes += [n for n in ctx.config.trained_nodes if n not in deployed]
        objective = ctx.config.objective
        checkpoints = [
            ModelCheckpoint(
                ctx.output_dir,
                node,
                monitored_metric=None
                if val_loader is None
                else objective.metric.removeprefix("val/"),
                goal=objective.goal,
                subdir=str(checkpoint_dir(self.name) / node),
                save_last=node in deployed,
            )
            for node in nodes
        ]
        resume_from = None
        if ctx.resumed_from is not None:
            last = ctx.resumed_from / _last_path(ctx, self.name)
            if last.exists():  # else killed before it was saved, so start again
                resume_from = last
                self._copy_best(ctx.resumed_from, ctx.output_dir, nodes)
                best = checkpoint_dir(self.name) / deployed[0] / "best.pt"
                if best_is_needed and not (ctx.resumed_from / best).exists():
                    # Stopped before it validated, or run before lwfm saved best.pt
                    message = (
                        f"{ctx.resumed_from} has no {best}: {self.name}.best is the "
                        "best validation after this resume, whatever came before"
                    )
                    ctx.output_router.write(
                        RunEvent("message", "resume/no_best", message, stage=self.name)
                    )
        result = ctx.trainer.fit(
            graph,
            train_loader,
            ctx.loss_composer,
            optimizer,
            val_loader=val_loader,
            metrics=ctx.metric_bindings if val_loader is not None else (),
            output_sink=ctx.output_router,
            callbacks=checkpoints,
            resume_from=resume_from,
            **extra_config,
        )
        # Paths relative to the output folder, so it can be moved
        artefacts = {"state": str(_last_path(ctx, self.name))} | {
            node: str(checkpoint_dir(self.name) / node / "last_weights.pt")
            for node in deployed
        }

        return StageResult(
            artefacts,
            {
                "global_step": result.global_step,
                "epochs_completed": result.epochs_completed,
                "stop_reason": result.stop_reason,
            },
            "completed",
        )

    def restore(self, ctx: RunContext) -> None:
        # The trained weights, for later stages; the checkpoints, so this run's
        # folder holds them too (and can itself be resumed)
        assert ctx.resumed_from is not None
        fit_dir = checkpoint_dir(self.name)
        shutil.copytree(ctx.resumed_from / fit_dir, ctx.output_dir / fit_dir)
        _load_last(ctx, self.name)
        ctx.execution_graph.to(ctx.trainer.device)

    def _copy_best(self, source: Path, target: Path, nodes: Sequence[str]) -> None:
        # last.pt holds the best value so far, but not the weights that reached it
        for node in nodes:
            best = checkpoint_dir(self.name) / node / "best.pt"
            if (source / best).exists():  # else killed before the first validation
                (target / best).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / best, target / best)


class EvaluateStage(Stage):
    def __init__(
        self,
        name: str,
        split: str,
        weights: str,  # <fit>.best or <fit>.last
        metrics: Sequence[str] | None = None,  # None means all
    ) -> None:
        super().__init__(name)
        self.split = split
        self.weights = weights
        self.metrics = metrics

    def execute(self, ctx: RunContext) -> StageResult:
        ctx.data_module.setup("test" if self.split == "test" else "val")
        # Starting a loader draws a seed. Forked, so a later fit is the same without
        # this stage
        with loaded_weights(ctx, self.weights), torch.random.fork_rng([]):
            result = ctx.evaluator.evaluate(
                ctx.execution_graph,
                split_loader(ctx.data_module, self.split),
                [
                    binding
                    for binding in ctx.metric_bindings
                    if self.metrics is None or binding.name in self.metrics
                ],
                device=ctx.trainer.device,  # the trainer's, one per trial
                output_sink=ctx.output_router,
                split_name=self.split,
            )

        measurements = {
            f"{self.split}/{name}": value
            for name, value in result.metric_values.items()
        }

        return StageResult({}, measurements, "completed")


class BenchmarkStage(Stage):
    """Writes `node`'s `inference_cost` on one val sample, on the trainer's device,
    as the scalars `benchmark/<metric>`, and that device and the weights' dtypes as
    the message `benchmark/measured_on`. `node` must read one batch input."""

    def __init__(
        self,
        name: str,
        node: str,
        weights: str,  # <fit>.best or <fit>.last
        *,
        batch_sizes: Sequence[int] | None = None,  # None means powers of 2 up to 1024
        weight_bits: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(name)
        self.node = node
        self.weights = weights
        self.measure = partial(inference_cost, weight_bits=weight_bits)
        if batch_sizes is not None:
            self.measure = partial(self.measure, batch_sizes=batch_sizes)

    def execute(self, ctx: RunContext) -> StageResult:
        node = cast(ModelNode, ctx.execution_graph.nodes[self.node])
        ctx.data_module.setup("val")
        with torch.random.fork_rng([]):  # as in EvaluateStage
            batch = next(iter(split_loader(ctx.data_module, "val")))
        [inputs] = resolve_all(node.inputs, batch, {})
        image = inputs[:1].to(ctx.trainer.device)
        measured_on = f"{image.device}, {', '.join(weight_dtypes(node.module))}"
        ctx.output_router.write(
            RunEvent("message", "benchmark/measured_on", measured_on)
        )
        with loaded_weights(ctx, self.weights):
            cost = self.measure(node.module, image)
        measurements = {f"benchmark/{metric}": value for metric, value in cost.items()}
        for name, value in measurements.items():
            ctx.output_router.write(RunEvent("scalar", name, value))

        return StageResult({}, measurements, "completed")
