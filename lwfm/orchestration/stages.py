import shutil
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch.utils.data import DataLoader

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
        """Instead of `execute`, when resuming a run that completed this stage:
        leaves `ctx` as `execute` would have. Most stages change nothing later
        stages use, so there is nothing to restore."""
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
        graph.to(ctx.trainer.device)  # first: some optimizers make state at init
        optimizer = ctx.optimizer_builder(
            p for p in graph.parameters() if p.requires_grad
        )

        extra_config = {}
        if ctx.config.scheduler is not None:
            if ctx.scheduler_builder is None:
                raise ValueError("scheduler is set but no scheduler builder was given")
            extra_config["scheduler"] = ctx.scheduler_builder(optimizer)
            extra_config["scheduler_interval"] = ctx.config.scheduler.interval

        # Saved even after a crash: each deployed node's last weights, and with them
        # the training state (last.pt) to resume from
        nodes = ctx.config.deployed_nodes
        checkpoints = [
            ModelCheckpoint(ctx.output_dir, node, subdir=f"{self._dir}/{node}")
            for node in nodes
        ]
        resume_from = None
        if ctx.resumed_from is not None:
            last = ctx.resumed_from / self._last(nodes[0])
            resume_from = last if last.exists() else None  # None: killed before it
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
        artefacts = {"state": str(self._last(nodes[0]))} | {
            node: f"{self._dir}/{node}/last_weights.pt" for node in nodes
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
        shutil.copytree(ctx.resumed_from / self._dir, ctx.output_dir / self._dir)
        last = torch.load(
            ctx.output_dir / self._last(ctx.config.deployed_nodes[0]),
            map_location="cpu",
            weights_only=True,
        )
        ctx.execution_graph.load_state_dict(last["graph"])
        ctx.execution_graph.to(ctx.trainer.device)

    @property
    def _dir(self) -> str:
        # One folder per fit (stage names are unique), so a later fit keeps an
        # earlier one's checkpoints
        return f"checkpoints/{self.name}"

    def _last(self, node: str) -> Path:
        # Every node's last.pt holds the same training state: the first is read
        return Path(self._dir, node, "last.pt")


class EvaluateStage(Stage):
    def __init__(self, name: str, split: str) -> None:
        super().__init__(name)
        self.split = split

    def execute(self, ctx: RunContext) -> StageResult:
        ctx.data_module.setup("test" if self.split == "test" else "val")
        result = ctx.evaluator.evaluate(
            ctx.execution_graph,
            split_loader(ctx.data_module, self.split),
            ctx.metric_bindings,
            device=ctx.trainer.device,  # one device per trial: the trainer's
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
        *,
        batch_sizes: Sequence[int] | None = None,  # None: inference_cost's default
        weight_bits: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(name)
        self.node = node
        self.measure = partial(inference_cost, weight_bits=weight_bits)
        if batch_sizes is not None:
            self.measure = partial(self.measure, batch_sizes=batch_sizes)

    def execute(self, ctx: RunContext) -> StageResult:
        node = cast(ModelNode, ctx.execution_graph.nodes[self.node])
        ctx.data_module.setup("val")
        batch = next(iter(split_loader(ctx.data_module, "val")))
        [inputs] = resolve_all(node.inputs, batch, {})
        image = inputs[:1].to(ctx.trainer.device)
        measured_on = f"{image.device}, {', '.join(weight_dtypes(node.module))}"
        ctx.output_router.write(
            RunEvent("message", "benchmark/measured_on", measured_on)
        )
        cost = self.measure(node.module, image)
        measurements = {f"benchmark/{metric}": value for metric, value in cost.items()}
        for name, value in measurements.items():
            ctx.output_router.write(RunEvent("scalar", name, value))

        return StageResult({}, measurements, "completed")
