from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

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
from lwfm.training.trainer import Trainer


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

    # Builders, not instances: each fit stage gets fresh optimizer state
    optimizer_builder: Callable[[Iterable[nn.Parameter]], Optimizer]
    scheduler_builder: Callable[[Optimizer], LRScheduler] | None

    started_at: datetime
