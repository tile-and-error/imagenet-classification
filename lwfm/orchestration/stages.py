import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lwfm.core.graph import ExecutionGraph
from lwfm.data.modules import DataModule
from lwfm.orchestration.runcontext import RunContext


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

        result = ctx.trainer.fit(
            graph,
            train_loader,
            ctx.loss_composer,
            optimizer,
            val_loader=val_loader,
            metrics=ctx.metric_bindings if val_loader is not None else (),
            output_sink=ctx.output_router,
            **extra_config,
        )
        artefacts = save_checkpoint(
            ctx.output_dir,
            graph,
            optimizer,
            result.epochs_completed,
            result.global_step,
            ctx.config.deployed_nodes,
        )

        return StageResult(
            artefacts,
            {
                "global_step": result.global_step,
                "epochs_completed": result.epochs_completed,
                "stop_reason": result.stop_reason,
            },
            "completed",
        )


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
    def execute(self, ctx: RunContext) -> StageResult:
        return StageResult({}, {}, "completed")


def save_checkpoint(
    path: Path,
    graph: ExecutionGraph,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    deployed_nodes: Sequence[str],
) -> dict[str, str]:
    checkpoint = {
        "model_state_dict": graph.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }
    paths = {"state": path / "artifacts/fit_last.pt"}
    paths.update({node: path / f"artifacts/{node}_last.pt" for node in deployed_nodes})
    states = {
        node: graph.deployable_model(node).state_dict() for node in deployed_nodes
    }

    paths["state"].parent.mkdir(parents=True, exist_ok=True)
    for key, state in {"state": checkpoint, **states}.items():
        temp_path = paths[key].with_suffix(".tmp")
        torch.save(state, temp_path)
        os.replace(temp_path, paths[key])

    return {key: str(file_path) for key, file_path in paths.items()}
