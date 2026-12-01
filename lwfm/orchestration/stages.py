import shutil
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from lwfm.orchestration.runcontext import RunContext
from lwfm.training.callbacks import ModelCheckpoint

LAST_CHECKPOINT = "checkpoints/last.pt"  # written by ModelCheckpoint


@dataclass
class StageResult:
    artifacts: dict[str, str]  # name -> path inside the run directory
    measurements: Mapping[str, float | int | str]
    status: str = "completed"


class Stage(ABC):
    name: str  # set by each subclass, e.g. FitStage

    @abstractmethod
    def execute(self, ctx: RunContext) -> StageResult: ...

    def restore(self, ctx: RunContext) -> None:
        """Instead of `execute`, when resuming a run that completed this stage:
        leaves `ctx` as `execute` would have. Most stages change nothing later
        stages use, so there is nothing to restore."""
        return None


class FitStage(Stage):
    name = "fit"

    def execute(self, ctx: RunContext) -> StageResult:
        # Load the execution Graph
        graph = ctx.execution_graph
        # Call Trainer
        ctx.data_module.setup("fit")
        train_loader = ctx.data_module.train_dataloader()
        loss = ctx.loss_composer

        optimizer = ctx.optimizer_builder(
            p for p in graph.parameters() if p.requires_grad
        )

        extra_config = {}

        scheduler_config = ctx.config.training.scheduler
        if scheduler_config is not None:
            if ctx.scheduler_builder is None:
                raise ValueError(
                    "training.scheduler is set but no scheduler builder was given"
                )
            scheduler = ctx.scheduler_builder(
                optimizer,
                ctx.trainer.scheduler_steps(
                    len(train_loader), scheduler_config.interval
                ),
            )

            extra_config["scheduler"] = scheduler
            extra_config["scheduler_interval"] = scheduler_config.interval

        # last.pt (and last_weights.pt) are saved even after a crash, for resuming
        checkpoint = ModelCheckpoint(ctx.output_dir, node=ctx.config.deployment.node)
        result = ctx.trainer.fit(
            graph,
            train_loader,
            loss,
            optimizer,
            val_loader=ctx.data_module.val_dataloader(),
            metrics=ctx.metric_bindings,
            output_sink=ctx.output_router,
            callbacks=[checkpoint],
            resume_from=(
                None if ctx.resumed_from is None else ctx.resumed_from / LAST_CHECKPOINT
            ),
            **extra_config,
        )
        artefacts = {
            "last": LAST_CHECKPOINT,
            "model": "checkpoints/last_weights.pt",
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
        shutil.copytree(
            ctx.resumed_from / "checkpoints", ctx.output_dir / "checkpoints"
        )
        last = torch.load(
            ctx.output_dir / LAST_CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )
        ctx.execution_graph.load_state_dict(last["graph"])


class EvaluateStage(Stage):
    name = "evaluate"
    split: str = "val"

    def execute(self, ctx: RunContext) -> StageResult:
        graph = ctx.execution_graph

        if self.split == "val":
            ctx.data_module.setup("val")
            loader = ctx.data_module.val_dataloader()
        elif self.split == "test":
            ctx.data_module.setup("test")
            loader = ctx.data_module.test_dataloader()
        else:
            raise ValueError(f"Incorrect split {self.split}")

        result = ctx.evaluator.evaluate(
            graph,
            loader,
            ctx.metric_bindings,
            device=torch.device(ctx.config.device),
            output_sink=ctx.output_router,
            split_name=self.split,
        )

        measurements = {
            f"{self.split}/{name}": value
            for name, value in result.metric_values.items()
        }

        return StageResult({}, measurements, "completed")


class BenchmarkStage(Stage):
    name = "benchmark"

    def execute(self, ctx: RunContext) -> StageResult:
        return StageResult({}, {}, "completed")
