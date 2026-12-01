"""`Experiment.resume(output_dir)`: a run that stopped part-way, carried on in a new
folder, must end as if it had never stopped. Each run here is a whole tiny
experiment (fit, then evaluate) writing its folder in tmp_path. A killed job is
simulated by data that fails part-way."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import pytest
import torch
from torch import nn

from experiments.datamodule.fakeclassification import (
    FakeClassificationDataModule,
    FakeClassificationDataset,
)
from lwfm.core.config import ExperimentConfig
from lwfm.core.types import Batch
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.orchestration.experiment import Experiment
from lwfm.orchestration.runcontext import RunRecord
from lwfm.orchestration.stages import StageResult

from conftest import CE_READS, K, accuracy, assert_same_weights, student

EPOCHS, SAMPLES, BATCH_SIZE, IMAGE_SIZE = 3, 16, 4, (2, 2)  # 4 batches per epoch

type Crash = Literal["fit", "evaluate"] | None


# --- a tiny experiment ----------------------------------------------------------


class KilledAfter(FakeClassificationDataset):
    """The training samples, but raises once `reads` were read: a killed job."""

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
    killed job: "fit" after 6 training batches (mid epoch 2), "evaluate" as soon as
    that stage starts."""

    def __init__(self, crash: Crash):
        super().__init__(0, K, SAMPLES, SAMPLES, IMAGE_SIZE, BATCH_SIZE)
        self.crash = crash

    def setup(self, stage: str) -> None:
        if self.crash == "evaluate" and stage == "val":  # only evaluate sets up "val"
            raise RuntimeError("job killed")
        super().setup(stage)
        if self.crash == "fit" and stage == "fit":
            self.train_dataset = KilledAfter(reads=6 * BATCH_SIZE)


def config(root: Path, lr: float) -> ExperimentConfig:
    # Experiment is given built objects, so the names only need to validate
    return ExperimentConfig.model_validate(
        {
            "name": "tiny",
            "seed": 0,
            "device": "cpu",
            "model": {
                "node": "student",
                "inputs": "inputs.image",
                "outputs": "logits",
                "type": "test",
                "name": "pooled_linear",
                "num_classes": K,
                "pretrained": False,
            },
            "data": {
                "type": "tiny",
                "num_classes": K,
                "num_train": SAMPLES,
                "num_val": SAMPLES,
                "image_size": list(IMAGE_SIZE),
                "batch_size": BATCH_SIZE,
                "num_workers": 0,
            },
            "losses": [{"name": "ce", "type": "ce", "inputs": CE_READS, "weight": 1.0}],
            "metrics": [
                {"name": "top1", "type": "accuracy", "inputs": CE_READS, "kwargs": {}}
            ],
            "training": {
                "optimizer": {"name": "sgd", "lr": lr},
                "max_epochs": EPOCHS,
                "max_steps": 1000,
            },
            "recipe": {
                "stages": [
                    {"name": "fit", "type": "fit"},
                    {"name": "eval", "type": "evaluate", "split": "val"},
                ]
            },
            "outputs": {"root": str(root), "sinks": ["local"]},
            "deployment": {"node": "student"},
        }
    )


def experiment(
    root: Path, crash: Crash = None, lr: float = 0.1, seed: int = 0
) -> Experiment:
    """A tiny experiment writing its runs in `root`. `seed` sets the initial weights
    and the random numbers training draws (shuffling and dropout)."""
    torch.manual_seed(seed)
    # Pooled first, as Experiment checks the graph on 96x96 images
    module = nn.Sequential(
        nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.5), nn.Linear(12, K)
    )
    return Experiment(
        config(root, lr),
        models=[student(module)],
        data_module=TinyData(crash),
        loss_composer=LossComposer(
            [LossBinding("ce", nn.CrossEntropyLoss(), CE_READS, 1.0)]
        ),
        metric_bindings=accuracy(),
        optimizer=partial(torch.optim.SGD, lr=lr, momentum=0.9),
    )


@dataclass
class Run:
    experiment: Experiment
    results: list[StageResult]  # of the stages it ran; none if it was killed

    @property
    def output_dir(self) -> Path:
        assert self.experiment.context is not None
        return self.experiment.context.output_dir

    @property
    def record(self) -> RunRecord:
        return RunRecord.load(self.output_dir)

    @property
    def measurements(self) -> list[Mapping[str, float | int | str]]:
        return [result.measurements for result in self.results]


def results_or_killed(
    call: Callable[[], list[StageResult]], crash: Crash
) -> list[StageResult]:
    if crash is None:
        return call()
    with pytest.raises(RuntimeError, match="job killed"):
        call()
    return []


def start(root: Path, crash: Crash = None) -> Run:
    new = experiment(root, crash)
    return Run(new, results_or_killed(new.run, crash))


def resume(run: Run, crash: Crash = None) -> Run:
    # Another seed, so only what the run's folder holds can make it end the same
    resumed = experiment(run.output_dir.parent, crash, seed=1)
    return Run(
        resumed, results_or_killed(lambda: resumed.resume(run.output_dir), crash)
    )


@pytest.fixture
def unbroken(tmp_path: Path) -> Run:
    return start(tmp_path)


@pytest.fixture
def killed_in_fit(tmp_path: Path) -> Run:
    return start(tmp_path, crash="fit")


@pytest.fixture
def killed_in_evaluate(tmp_path: Path) -> Run:
    return start(tmp_path, crash="evaluate")


# --- what a run leaves behind ---------------------------------------------------


def test_a_run_leaves_a_folder_it_can_be_resumed_from(unbroken: Run) -> None:
    files = [p.relative_to(unbroken.output_dir) for p in unbroken.output_dir.rglob("*")]
    assert sorted(str(path) for path in files) == [
        "checkpoints",
        "checkpoints/last.pt",  # for an unfinished fit
        "checkpoints/last_weights.pt",
        "events.jsonl",
        "experiment.json",  # the config, and the stages completed
        "manifest.json",
        "status.json",
        "summary.json",
    ]
    assert unbroken.record.config == unbroken.experiment.config
    assert unbroken.record.completed_stages == ["fit", "evaluate"]
    assert unbroken.record.resumed_from is None


def test_a_killed_run_records_the_stages_it_completed(
    killed_in_fit: Run, killed_in_evaluate: Run
) -> None:
    assert killed_in_fit.record.completed_stages == []
    assert killed_in_evaluate.record.completed_stages == ["fit"]
    assert '"failed"' in (killed_in_fit.output_dir / "status.json").read_text()


# --- resuming ends as if the run never stopped ----------------------------------


def test_a_killed_fit_carries_on_where_it_stopped(
    unbroken: Run, killed_in_fit: Run
) -> None:
    resumed = resume(killed_in_fit)

    assert_same_weights(resumed.experiment.pipeline, unbroken.experiment.pipeline)
    # Fit's totals (steps, epochs) and evaluate's metrics, as if never killed
    assert resumed.measurements == unbroken.measurements
    assert resumed.record.completed_stages == ["fit", "evaluate"]
    assert resumed.record.resumed_from == killed_in_fit.output_dir


def test_a_completed_fit_is_not_run_again(
    unbroken: Run, killed_in_evaluate: Run
) -> None:
    resumed = resume(killed_in_evaluate)

    # Only evaluate ran, on the weights fit ended with
    assert resumed.measurements == unbroken.measurements[1:]
    assert_same_weights(resumed.experiment.pipeline, unbroken.experiment.pipeline)
    # Its folder holds the checkpoints too, so it can be resumed in turn
    assert (resumed.output_dir / "checkpoints/last.pt").exists()


def test_a_resumed_run_can_itself_be_resumed(unbroken: Run, killed_in_fit: Run) -> None:
    killed_again = resume(killed_in_fit, crash="evaluate")
    resumed = resume(killed_again)

    assert resumed.measurements == unbroken.measurements[1:]
    assert_same_weights(resumed.experiment.pipeline, unbroken.experiment.pipeline)


# --- refused --------------------------------------------------------------------


def test_resuming_with_an_edited_config_is_refused(killed_in_fit: Run) -> None:
    edited = experiment(killed_in_fit.output_dir.parent, lr=0.05)
    with pytest.raises(ValueError, match="training.optimizer.lr: 0.1 -> 0.05"):
        edited.resume(killed_in_fit.output_dir)


def test_resuming_a_finished_run_is_refused(unbroken: Run) -> None:
    with pytest.raises(ValueError, match="nothing to resume"):
        experiment(unbroken.output_dir.parent).resume(unbroken.output_dir)


def test_an_experiment_runs_once(unbroken: Run) -> None:
    with pytest.raises(RuntimeError, match="runs once"):
        unbroken.experiment.run()
