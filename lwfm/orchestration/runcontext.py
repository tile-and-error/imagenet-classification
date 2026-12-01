from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Self

from pydantic import BaseModel
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lwfm.core.config import ExperimentConfig
from lwfm.core.graph import ExecutionGraph
from lwfm.data.modules import DataModule
from lwfm.evaluation.evaluator import Evaluator
from lwfm.evaluation.metrics import MetricBinding
from lwfm.loss.losses import LossComposer
from lwfm.results.router import OutputRouter
from lwfm.results.sinks import write_text_atomic
from lwfm.training.trainer import Trainer

RUN_RECORD_FILE = "experiment.json"

# Built by each fit stage, as only then are its inputs known: a fresh optimizer over
# the parameters it trains, and a scheduler over that optimizer, given how many
# times the fit will step it (Trainer.scheduler_steps)
type OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]
type SchedulerFactory = Callable[[Optimizer, int], LRScheduler]


class RunRecord(BaseModel):
    """`experiment.json` in a run's output folder: what resuming needs beyond
    `checkpoints/last.pt`. Rewritten after every stage, so it survives a crash."""

    run_id: int
    config: ExperimentConfig
    completed_stages: list[str]
    resumed_from: Path | None

    @classmethod
    def load(cls, output_dir: Path) -> Self:
        return cls.model_validate_json((output_dir / RUN_RECORD_FILE).read_text())


@dataclass(kw_only=True)
class RunContext:
    experiment_name: str
    config: ExperimentConfig
    run_id: int
    run_dir: Path
    output_dir: Path
    execution_graph: ExecutionGraph
    trainer: Trainer
    evaluator: Evaluator

    output_router: OutputRouter
    data_module: DataModule
    loss_composer: LossComposer
    metric_bindings: list[MetricBinding]

    optimizer_builder: OptimizerFactory
    scheduler_builder: SchedulerFactory | None

    started_at: datetime

    # When resuming: the folder of the run being carried on. Either way: every
    # stage completed so far, by that run or this one
    resumed_from: Path | None = None
    completed_stages: list[str] = field(default_factory=list)

    def save_record(self) -> None:
        record = RunRecord(
            run_id=self.run_id,
            config=self.config,
            completed_stages=self.completed_stages,
            resumed_from=self.resumed_from,
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write_text_atomic(
            self.output_dir / RUN_RECORD_FILE, record.model_dump_json(indent=2)
        )
