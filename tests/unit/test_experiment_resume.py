"""`ExperimentBuilder.resume(trial_dir)`: a trial that stopped part-way, carried on in
a new folder, must end as if it had never stopped. Each trial here is a whole tiny
experiment (fit, then evaluate) writing its folder under tmp_path. A killed job is
simulated by data that fails part-way."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import pytest
import torch
import yaml
from torch import nn
from torchmetrics.classification import MulticlassAccuracy

from experiments.datamodule.fakeclassification import (
    FakeClassificationDataModule,
    FakeClassificationDataset,
)
from lwfm.core.config import ExperimentConfig
from lwfm.core.types import Batch
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Trial
from lwfm.orchestration.hyperparameters import HyperParameters
from lwfm.orchestration.runcontext import RunRecord
from lwfm.orchestration.stages import StageResult

from conftest import EXPERIMENT_YAML, K, assert_same_weights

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


def config() -> ExperimentConfig:
    raw = yaml.safe_load(EXPERIMENT_YAML) | {
        "training": {"max_epochs": EPOCHS, "max_steps": 1000},
        "recipe": [
            {"fit": {}},
            {"evaluate": {"weights": "fit.last", "split": "val"}},
        ],
    }
    return ExperimentConfig.model_validate(raw)


def student(init_seed: int, *, hidden: int) -> nn.Module:
    # Reseeded here, so a resumed trial starts from other weights and random
    # numbers: only what the trial's folder holds can make it end the same
    torch.manual_seed(init_seed)
    return nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(12, hidden),
        nn.ReLU(),
        nn.Linear(hidden, K),
    )


LOSSES = {"ce": nn.CrossEntropyLoss}
METRICS = {"top1": partial(MulticlassAccuracy, K, average="micro")}
SGD = partial(torch.optim.SGD, momentum=0.9)


@dataclass
class Run:
    trial: Trial
    results: list[StageResult]  # of the stages it ran; none if it was killed

    @property
    def output_dir(self) -> Path:
        return self.trial.context.output_dir

    @property
    def record(self) -> RunRecord:
        return RunRecord.load(self.output_dir)

    @property
    def measurements(self) -> list[Mapping[str, float | int | str]]:
        return [result.measurements for result in self.results]


def run(trial: Trial, crash: Crash) -> Run:
    with trial:
        if crash is None:
            return Run(trial, trial.run())
        with pytest.raises(RuntimeError, match="job killed"):
            trial.run()
    return Run(trial, [])


def start(
    root: Path,
    crash: Crash = None,
    rows: HyperParameters | None = None,
    device: str = "cpu",
) -> Run:
    experiment = ExperimentBuilder.build(
        config(),
        rows,
        data_module=TinyData(crash),
        model_factories={"student": partial(student, 0)},
        loss_factories=LOSSES,
        metric_factories=METRICS,
        optimizer_factory=SGD,
        device=device,
        sinks=["local"],
        output_root=root,
    )
    return run(next(experiment), crash)


def resumed(
    trial_dir: Path, root: Path, crash: Crash = None, device: str = "cpu"
) -> Trial:
    return ExperimentBuilder.resume(
        trial_dir,
        data_module=TinyData(crash),
        model_factories={"student": partial(student, 1)},
        loss_factories=LOSSES,
        metric_factories=METRICS,
        optimizer_factory=SGD,
        device=device,
        sinks=["local"],
        output_root=root,
    )


def resume(run_: Run, root: Path, crash: Crash = None) -> Run:
    return run(resumed(run_.output_dir, root, crash), crash)


@pytest.fixture
def unbroken(tmp_path: Path) -> Run:
    return start(tmp_path / "unbroken")


@pytest.fixture
def killed_in_fit(tmp_path: Path) -> Run:
    return start(tmp_path / "killed_in_fit", crash="fit")


@pytest.fixture
def killed_in_evaluate(tmp_path: Path) -> Run:
    return start(tmp_path / "killed_in_evaluate", crash="evaluate")


# --- what a trial leaves behind -------------------------------------------------


def test_a_trial_leaves_a_folder_it_can_be_resumed_from(unbroken: Run) -> None:
    files = [p.relative_to(unbroken.output_dir) for p in unbroken.output_dir.rglob("*")]
    assert sorted(str(path) for path in files) == [
        "checkpoints",
        "checkpoints/fit",
        "checkpoints/fit/student",
        "checkpoints/fit/student/last.pt",  # for an unfinished fit
        "checkpoints/fit/student/last_weights.pt",
        "events.jsonl",
        "experiment.json",  # the config, seed and stages completed
        "manifest.json",
        "status.json",
        "summary.json",
    ]
    assert unbroken.record.config == config()
    assert unbroken.record.seed == 0
    assert unbroken.record.completed_stages == ["fit", "evaluate"]
    assert unbroken.record.resumed_from is None


def test_a_killed_trial_records_the_stages_it_completed(
    killed_in_fit: Run, killed_in_evaluate: Run
) -> None:
    assert killed_in_fit.record.completed_stages == []
    assert killed_in_evaluate.record.completed_stages == ["fit"]
    assert '"failed"' in (killed_in_fit.output_dir / "status.json").read_text()


# --- resuming ends as if the trial never stopped --------------------------------


def test_a_killed_fit_carries_on_where_it_stopped(
    unbroken: Run, killed_in_fit: Run, tmp_path: Path
) -> None:
    carried_on = resume(killed_in_fit, tmp_path / "resumed")

    assert_same_weights(
        carried_on.trial.context.execution_graph, unbroken.trial.context.execution_graph
    )
    # Fit's totals (steps, epochs) and evaluate's metrics, as if never killed
    assert carried_on.measurements == unbroken.measurements
    assert carried_on.record.completed_stages == ["fit", "evaluate"]
    assert carried_on.record.resumed_from == killed_in_fit.output_dir


def test_a_completed_fit_is_not_run_again(
    unbroken: Run, killed_in_evaluate: Run, tmp_path: Path
) -> None:
    carried_on = resume(killed_in_evaluate, tmp_path / "resumed")

    # Only evaluate ran, on the weights fit ended with
    assert carried_on.measurements == unbroken.measurements[1:]
    assert_same_weights(
        carried_on.trial.context.execution_graph, unbroken.trial.context.execution_graph
    )
    # Its folder holds the checkpoints too, so it can be resumed in turn
    assert (carried_on.output_dir / "checkpoints/fit/student/last.pt").exists()


def test_a_trial_resumes_after_its_fit_on_an_accelerator(tmp_path: Path) -> None:
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None:
        pytest.skip("needs an accelerator")
    device = accelerator.type
    killed = start(tmp_path / "killed", crash="evaluate", device=device)

    trial = resumed(killed.output_dir, tmp_path / "resumed", device=device)
    [evaluated] = run(trial, None).results  # used to fail, with weights on the CPU
    assert evaluated.measurements.keys() == {"val/top1"}
    parameters = trial.context.execution_graph.parameters()
    assert {parameter.device.type for parameter in parameters} == {device}


def test_a_resumed_trial_can_itself_be_resumed(
    unbroken: Run, killed_in_fit: Run, tmp_path: Path
) -> None:
    killed_again = resume(killed_in_fit, tmp_path / "first", crash="evaluate")
    carried_on = resume(killed_again, tmp_path / "second")

    assert carried_on.measurements == unbroken.measurements[1:]
    assert_same_weights(
        carried_on.trial.context.execution_graph, unbroken.trial.context.execution_graph
    )


def test_a_trial_resumes_with_the_row_it_ran(tmp_path: Path) -> None:
    killed = start(
        tmp_path / "sweep", crash="fit", rows=HyperParameters({"optimizer.lr": [0.05]})
    )

    with resumed(killed.output_dir, tmp_path / "resumed") as trial:
        assert trial.context.config.optimizer.params["lr"] == 0.05
        assert trial.context.seed == 0


# --- refused --------------------------------------------------------------------


def test_resuming_a_finished_trial_is_refused(unbroken: Run, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nothing to resume"):
        resumed(unbroken.output_dir, tmp_path / "resumed")
