"""Shared test helpers.

pytest finds the fixtures here by itself. Import the rest by name, as in `from conftest
import CE_READS, ListSink, setup`."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import torch
from torch import nn
from torchmetrics import MeanMetric, Metric
from torchmetrics.classification import MulticlassAccuracy

from experiments.datamodule.fakeclassification import (
    FakeClassificationDataModule,
    FakeClassificationDataset,
)
from lwfm.core.config import ExperimentConfig
from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.core.types import Batch
from lwfm.evaluation.metrics import CurveBinding, MetricBinding
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Trial
from lwfm.orchestration.hyperparameters import HyperParameters
from lwfm.orchestration.stages import StageResult
from lwfm.results.curves import ConfusionMatrix
from lwfm.results.events import RunEvent
from lwfm.results.sinks import OutputSink
from lwfm.training import Callback, Trainer, TrainingResult, TrainingState
from lwfm.training.trainer import JsonValue

K = 3  # classes in the training tests
CE_READS = ["student.logits", "targets.class"]
SAMPLES, BATCH_SIZE, IMAGE_SIZE = 16, 4, (2, 2)  # of TinyData, with 4 batches per epoch
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

type YamlValue = (
    bool | int | float | str | None | list[YamlValue] | dict[str, YamlValue]
)

type Crash = Literal["fit", "evaluate"] | None

# A minimal experiment in the spec.md format, parsed by each test that needs it
EXPERIMENT_YAML = """
schema_version: 1
name: tiny
seeds: [0]
models:
  student:
    inputs: [inputs.image]
    outputs: [logits]
    deploy: true
    params: {hidden: 4}
losses:
  ce:
    inputs: [student.logits, targets.class]
    params: {weight: 1.0}
metrics:
  top1:
    inputs: [student.logits, targets.class]
optimizer:
  params: {lr: 0.1}
objective:
  metric: val/top1
  goal: max
training:
  max_steps: 1
"""


class KilledAfter(FakeClassificationDataset):
    """The training samples, but raises once `reads` were read, like a killed job."""

    def __init__(self, reads: int):
        super().__init__(0, SAMPLES, K, IMAGE_SIZE)
        self.reads_left = reads

    def __getitem__(self, index: int) -> Batch:
        if self.reads_left == 0:
            raise RuntimeError("job killed")
        self.reads_left -= 1
        return super().__getitem__(index)


class TinyData(FakeClassificationDataModule):
    """16 random 2x2 images per split, in batches of 4. With `crash`, fails like a
    killed job, for "fit" after 6 training batches (mid epoch 2) and for "evaluate" as
    soon as that stage starts."""

    def __init__(self, crash: Crash):
        super().__init__(0, K, SAMPLES, SAMPLES, IMAGE_SIZE, BATCH_SIZE)
        self.crash = crash

    def setup(self, stage: str) -> None:
        if self.crash == "evaluate" and stage == "val":  # only evaluate sets up "val"
            raise RuntimeError("job killed")
        super().setup(stage)
        if self.crash == "fit" and stage == "fit":
            self.train_dataset = KilledAfter(reads=6 * BATCH_SIZE)


@dataclass(frozen=True)
class TinyTrials:
    """Starts and resumes trials on `TinyData`. `models` gives the model factories for
    an init seed. A resumed trial gets another seed than a new one, so only what the
    first trial's folder holds can make the two end the same."""

    models: Callable[[int], Mapping[str, Callable[..., nn.Module]]]
    losses: Mapping[str, Callable[..., nn.Module]]
    metrics: Mapping[str, Callable[..., Metric]]
    optimizer: Callable[..., torch.optim.Optimizer] = torch.optim.SGD

    def start(
        self,
        root: Path,
        experiment: ExperimentConfig,
        rows: HyperParameters | None = None,
        *,
        crash: Crash = None,
        device: str = "cpu",
    ) -> Trial:
        """The first trial of `experiment`, not yet run."""
        return next(
            ExperimentBuilder.build(
                experiment,
                rows,
                data_module=TinyData(crash),
                model_factories=self.models(0),
                loss_factories=self.losses,
                metric_factories=self.metrics,
                optimizer_factory=self.optimizer,
                device=device,
                sinks=["local"],
                output_root=root,
            )
        )

    def resume(
        self,
        trial_dir: Path,
        root: Path,
        *,
        crash: Crash = None,
        device: str = "cpu",
        manifest: Mapping[str, JsonValue] | None = None,
    ) -> Trial:
        return ExperimentBuilder.resume(
            trial_dir,
            data_module=TinyData(crash),
            model_factories=self.models(1),
            loss_factories=self.losses,
            metric_factories=self.metrics,
            optimizer_factory=self.optimizer,
            device=device,
            sinks=["local"],
            output_root=root,
            manifest=manifest,
        )


def run_trial(trial: Trial, crash: Crash = None) -> list[StageResult]:
    """The results of the stages it ran, or none if `crash` killed it."""
    with trial:
        if crash is None:
            return trial.run()
        with pytest.raises(RuntimeError, match="job killed"):
            trial.run()
    return []


class ListSink(OutputSink):
    """Keeps every event in memory. With `log`, also appends `(sink, name)` to it, to
    check the order events reach several sinks in."""

    def __init__(self, log: list[tuple["ListSink", str]] | None = None):
        self.events: list[RunEvent] = []
        self.closed = False
        self.log = log

    def write(self, event: RunEvent) -> None:
        self.events.append(event)
        if self.log is not None:
            self.log.append((self, event.name))

    def close(self) -> None:
        self.closed = True

    def steps_of(self, name: str) -> list[int | None]:
        return [event.step for event in self.events if event.name == name]


@pytest.fixture
def sink() -> ListSink:
    return ListSink()


def batches(count: int, batch_size: int = 4, seed: int = 0) -> list[Batch]:
    """`count` seeded batches of random 3x2x2 images with labels in [0, K), plus a
    constant `targets.one` for a metric that never changes."""
    generator = torch.Generator().manual_seed(seed)
    return [
        {
            "inputs": {"image": torch.rand(batch_size, 3, 2, 2, generator=generator)},
            "targets": {
                "class": torch.randint(0, K, (batch_size,), generator=generator),
                "one": torch.ones(batch_size),
            },
        }
        for _ in range(count)
    ]


def classifier() -> nn.Sequential:
    """The student's architecture, a linear classifier on flattened 3x2x2 images."""
    return nn.Sequential(nn.Flatten(), nn.Linear(12, K))


def student(module: nn.Module | None = None) -> ModelNode:
    """A student node (`classifier()` unless `module` is given) that reads
    `inputs.image` and writes `student.logits`."""
    return ModelNode(
        "student", module or classifier(), inputs="inputs.image", outputs="logits"
    )


def setup(
    lr: float = 0.1,
    weight: float = 1.0,
    seed: int = 0,
    module: nn.Module | None = None,
) -> tuple[ModelNode, ExecutionGraph, LossComposer, torch.optim.SGD]:
    """A seeded student, its one-node graph, a CE loss with `weight`, and SGD over
    the student."""
    torch.manual_seed(seed)
    node = student(module)
    loss = LossComposer(
        [LossBinding("ce", nn.CrossEntropyLoss(), CE_READS, weight=weight)]
    )
    return node, ExecutionGraph([node]), loss, torch.optim.SGD(node.parameters(), lr=lr)


def fit(
    trainer: Trainer,
    batch_count: int,
    *,
    metrics: Sequence[MetricBinding] = (),
    curves: Sequence[CurveBinding] = (),
    callbacks: Sequence[Callback] = (),
    sink: OutputSink | None = None,
    resume_from: Path | None = None,
) -> TrainingResult:
    """Fits a new `setup()` on `batch_count` batches. With `metrics`, validates on one.
    A test that needs the graph, loss or optimizer calls `setup` itself."""
    _, graph, loss, optimizer = setup()
    return trainer.fit(
        graph,
        batches(batch_count),
        loss,
        optimizer,
        val_loader=batches(1) if len(metrics) > 0 else None,
        metrics=metrics,
        curves=curves,
        callbacks=callbacks,
        output_sink=sink,
        resume_from=resume_from,
    )


def bare_state(
    graph: ExecutionGraph,
    loss: LossComposer,
    optimizer: torch.optim.Optimizer,
    sink: OutputSink | None = None,
    metric_names: tuple[str, ...] = ("top1",),
) -> TrainingState:
    """A TrainingState for calling a callback's hooks directly, without a training
    loop."""
    return TrainingState(
        graph=graph,
        loss=loss,
        optimizer=optimizer,
        device=torch.device("cpu"),
        output_sink=sink,
        metric_names=metric_names,
    )


def accuracy() -> list[MetricBinding]:
    """Micro top-1 accuracy on the student's logits, as a one-metric list."""
    return [MetricBinding("top1", MulticlassAccuracy(K, average="micro"), CE_READS)]


def constant_metric() -> list[MetricBinding]:
    """A validation metric that is always 1.0, so it never improves after the first."""
    return [MetricBinding("const", MeanMetric(), ["targets.one"])]


def confusion() -> CurveBinding:
    return CurveBinding("confusion", ConfusionMatrix.from_scores, CE_READS)


def is_png(path: Path) -> bool:
    return path.read_bytes().startswith(PNG_SIGNATURE)


def assert_same_weights(got: ExecutionGraph, want: ExecutionGraph) -> None:
    got_weights, want_weights = got.state_dict(), want.state_dict()
    assert got_weights.keys() == want_weights.keys()
    for name, value in want_weights.items():
        assert torch.equal(got_weights[name], value), name
