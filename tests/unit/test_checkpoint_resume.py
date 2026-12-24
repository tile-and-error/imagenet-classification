"""`Trainer.fit(resume_from=last.pt)`. A run saved part-way and resumed must end exactly
as if it had never stopped. The runs here draw on every source of randomness a real one
does (a shuffled loader, dropout, a shuffled val loader), and use momentum and a
per-step scheduler, so a resume that drops any of them shows."""

import multiprocessing
import os
import signal
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset

from lwfm.core.graph import ExecutionGraph
from lwfm.core.types import Batch
from lwfm.training import Callback, Trainer, TrainingResult, TrainingState
from lwfm.training.callbacks import EarlyStopping, ModelCheckpoint
from lwfm.training.state import StepOutput

from conftest import (
    K,
    ListSink,
    accuracy,
    assert_same_weights,
    batches,
    constant_metric,
    setup,
)

BATCH_SIZE, BATCHES_PER_EPOCH, EPOCHS = 4, 4, 3


def to_batch(samples: list[tuple[Tensor, Tensor]]) -> Batch:
    images, labels = zip(*samples, strict=True)
    return {
        "inputs": {"image": torch.stack(images)},
        "targets": {"class": torch.stack(labels)},
    }


def shuffled_loader(
    batch_count: int = BATCHES_PER_EPOCH,
) -> DataLoader[tuple[Tensor, ...]]:
    # No generator of its own, so it shuffles from torch's, as most real loaders do
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(batch_count * BATCH_SIZE, 3, 2, 2, generator=generator)
    labels = torch.randint(0, K, (len(images),), generator=generator)
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=to_batch,
    )


def dropout_classifier(seed: int) -> nn.Sequential:
    """`classifier()` with dropout, so training draws random numbers every step."""
    torch.manual_seed(seed)  # setup() seeds only after its module is built
    return nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(12, K))


class CrashAt(Callback):
    """Raises right after optimizer step `step` (never, if None). With `kill`, sends
    the process SIGKILL instead, so nothing gets to clean up."""

    def __init__(self, step: int | None, kill: bool = False):
        self.step, self.kill = step, kill

    def on_step_end(self, state: TrainingState, output: StepOutput) -> None:
        if state.global_step == self.step:
            if self.kill:
                os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError("simulated crash")


def fit(
    run_dir: Path,
    max_steps: int,
    seed: int = 0,
    accumulate: int = 1,
    crash_at: int | None = None,
    resume: bool = False,
    limit: int | None = None,
    kill: bool = False,
    validate: bool = True,
) -> tuple[ExecutionGraph, TrainingResult]:
    """One run, saving last.pt in `run_dir`. With `resume`, carries on from it."""
    _, graph, loss, _ = setup(seed=seed, module=dropout_classifier(seed))
    optimizer = torch.optim.SGD(graph.parameters(), lr=0.1, momentum=0.9)
    result = Trainer(
        device="cpu",
        max_steps=max_steps,
        accumulate_grad_batches=accumulate,
        val_every_n_steps=2,
        limit_train_batches=limit,
    ).fit(
        graph,
        shuffled_loader(),
        loss,
        optimizer,
        val_loader=shuffled_loader() if validate else None,
        metrics=accuracy() if validate else (),
        scheduler=StepLR(optimizer, step_size=1, gamma=0.9),
        scheduler_interval="step",
        callbacks=[
            CrashAt(crash_at, kill),
            ModelCheckpoint(
                run_dir,
                node="student",
                monitored_metric="top1" if validate else None,
            ),
        ],
        resume_from=run_dir / "checkpoints/last.pt" if resume else None,
    )
    return graph, result


# --- exact resume ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("accumulate", "stop_at"),
    [(1, 6), (1, 4), (2, 3)],
    ids=["mid_epoch", "epoch_boundary", "mid_epoch_accumulating"],
)
def test_a_resumed_run_ends_as_if_it_never_stopped(
    tmp_path: Path, accumulate: int, stop_at: int
) -> None:
    total_steps = EPOCHS * BATCHES_PER_EPOCH // accumulate
    whole, whole_result = fit(tmp_path / "whole", total_steps, accumulate=accumulate)
    fit(tmp_path / "split", stop_at, accumulate=accumulate)
    # A different seed, so only what last.pt restores can make the runs agree
    resumed, resumed_result = fit(
        tmp_path / "split", total_steps, seed=1, accumulate=accumulate, resume=True
    )

    assert_same_weights(resumed, whole)
    assert resumed_result.global_step == whole_result.global_step == total_steps
    assert resumed_result.epochs_completed == whole_result.epochs_completed == EPOCHS
    # The same validations as the whole run had after the stop
    later = [entry for entry in whole_result.history if entry[0] > stop_at]
    assert resumed_result.history == later


def test_a_run_resumed_after_a_crash_ends_as_if_it_never_crashed(
    tmp_path: Path,
) -> None:
    total_steps = EPOCHS * BATCHES_PER_EPOCH
    whole, _ = fit(tmp_path / "whole", total_steps)
    with pytest.raises(RuntimeError, match="simulated crash"):
        fit(tmp_path / "split", total_steps, crash_at=5)  # step 5 is mid epoch 2
    resumed, _ = fit(tmp_path / "split", total_steps, seed=1, crash_at=5, resume=True)
    assert_same_weights(resumed, whole)


@pytest.mark.parametrize(
    ("validate", "kill_at", "saved_at"),
    [(True, 5, 4), (True, 7, 6), (False, 5, 4)],
    ids=["validated_at_epoch_end", "validated_mid_epoch", "no_validation"],
)
def test_a_run_resumed_after_sigkill_ends_as_if_it_was_never_killed(
    tmp_path: Path, validate: bool, kill_at: int, saved_at: int
) -> None:
    total_steps = EPOCHS * BATCHES_PER_EPOCH
    whole, whole_result = fit(tmp_path / "whole", total_steps, validate=validate)
    job = multiprocessing.get_context("spawn").Process(
        target=fit,
        args=(tmp_path / "split", total_steps),
        kwargs={"crash_at": kill_at, "kill": True, "validate": validate},
    )
    job.start()
    job.join()
    assert job.exitcode == -signal.SIGKILL
    last = torch.load(tmp_path / "split/checkpoints/last.pt", weights_only=True)
    assert last["global_step"] == saved_at

    resumed, result = fit(
        tmp_path / "split", total_steps, seed=1, resume=True, validate=validate
    )
    assert_same_weights(resumed, whole)
    assert result.epochs_completed == whole_result.epochs_completed == EPOCHS


def test_a_run_with_limited_epochs_resumes_exactly(tmp_path: Path) -> None:
    whole, whole_result = fit(tmp_path / "whole", 9, limit=3)
    fit(tmp_path / "split", 5, limit=3)  # step 5 is mid epoch 2
    resumed, result = fit(tmp_path / "split", 9, seed=1, resume=True, limit=3)
    assert_same_weights(resumed, whole)
    assert result.epochs_completed == whole_result.epochs_completed == 3


def test_validating_does_not_change_the_training() -> None:
    # What resuming relies on. A resumed run skips the validation it was saved after, so
    # validation must leave the random generators as it found them
    def train(val_loader: DataLoader[tuple[Tensor, ...]] | None) -> ExecutionGraph:
        _, graph, loss, optimizer = setup(module=dropout_classifier(0))
        Trainer(device="cpu", max_epochs=2, val_every_n_steps=1).fit(
            graph,
            shuffled_loader(),
            loss,
            optimizer,
            val_loader=val_loader,
            metrics=accuracy() if val_loader is not None else (),
        )
        return graph

    assert_same_weights(train(shuffled_loader()), train(None))


# --- callbacks carry on ---------------------------------------------------------


def test_callbacks_carry_on_from_their_saved_state(tmp_path: Path) -> None:
    def fit_until(max_steps: int, sink: ListSink, resume: bool) -> TrainingResult:
        _, graph, loss, optimizer = setup()
        return Trainer(device="cpu", max_steps=max_steps, val_every_n_steps=1).fit(
            graph,
            batches(2),
            loss,
            optimizer,
            val_loader=batches(1),
            metrics=constant_metric(),  # 1.0 at every validation
            callbacks=[
                ModelCheckpoint(tmp_path, node="student", monitored_metric="const"),
                EarlyStopping("const", max_validations_without_improvement=3),
            ],
            output_sink=sink,
            resume_from=tmp_path / "checkpoints/last.pt" if resume else None,
        )

    # Without resuming, 2 steps and 2 validations. The first sets the best (and saves
    # best.pt). The second doesn't improve, the first of EarlyStopping's 3
    first_sink = ListSink()
    first = fit_until(2, first_sink, resume=False)
    assert (first.stop_reason, first.global_step) == ("max_steps", 2)
    assert first_sink.steps_of("checkpoint/best") == [1]

    # Resumed, the best value is still known, so best.pt is not overwritten, and
    # EarlyStopping stops at its third validation without improvement, not its fifth
    resumed_sink = ListSink()
    resumed = fit_until(10, resumed_sink, resume=True)
    assert resumed_sink.steps_of("checkpoint/best") == []
    assert (resumed.stop_reason, resumed.global_step) == ("stopped", 4)
    # The run's record says where it resumed from, at the step it resumed at
    settings = resumed_sink.events[0]
    assert (settings.name, settings.step) == ("trainer/settings", 2)
    assert isinstance(settings.value, dict)
    assert settings.value["resumed_from"] == str(tmp_path / "checkpoints/last.pt")


def test_last_holds_the_updated_state_of_callbacks_listed_after_it(
    tmp_path: Path,
) -> None:
    saved = {}

    class ReadLast(Callback):
        def on_epoch_start(self, state: TrainingState) -> None:
            if state.epoch == 1:
                path = tmp_path / "checkpoints/last.pt"
                saved.update(torch.load(path, weights_only=True)["callbacks"])

    _, graph, loss, optimizer = setup()
    Trainer(device="cpu", max_epochs=2).fit(
        graph,
        batches(2),
        loss,
        optimizer,
        val_loader=batches(1),
        metrics=constant_metric(),
        callbacks=[
            ModelCheckpoint(tmp_path, node="student"),
            EarlyStopping("const"),
            ReadLast(),
        ],
    )
    # As updated by the first validation, not as it was before it
    assert saved["EarlyStopping"] == {"best": 1.0, "validations_without_improvement": 0}


# --- mismatches fail before training --------------------------------------------


def save_last(run_dir: Path) -> None:
    """A last.pt after 2 of 4 batches, part-way through the first epoch."""
    _, graph, loss, optimizer = setup()
    Trainer(device="cpu", max_steps=2).fit(
        graph,
        batches(4),
        loss,
        optimizer,
        callbacks=[ModelCheckpoint(run_dir, node="student")],
    )


def test_resuming_with_other_callbacks_is_refused(tmp_path: Path) -> None:
    save_last(tmp_path)
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match="same callbacks"):
        Trainer(device="cpu", max_steps=4).fit(
            graph,
            batches(4),
            loss,
            optimizer,
            callbacks=[ModelCheckpoint(tmp_path, node="student"), CrashAt(None)],
            resume_from=tmp_path / "checkpoints/last.pt",
        )


def test_resuming_with_a_scheduler_it_was_saved_without_is_refused(
    tmp_path: Path,
) -> None:
    save_last(tmp_path)
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match="no scheduler"):
        Trainer(device="cpu", max_steps=4).fit(
            graph,
            batches(4),
            loss,
            optimizer,
            scheduler=StepLR(optimizer, step_size=1),
            scheduler_interval="step",
            callbacks=[ModelCheckpoint(tmp_path, node="student")],
            resume_from=tmp_path / "checkpoints/last.pt",
        )


def test_resuming_with_a_shorter_loader_is_refused(tmp_path: Path) -> None:
    save_last(tmp_path)  # after batch 2 of the epoch
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match="fewer batches"):
        Trainer(device="cpu", max_steps=4).fit(
            graph,
            batches(1),
            loss,
            optimizer,
            callbacks=[ModelCheckpoint(tmp_path, node="student")],
            resume_from=tmp_path / "checkpoints/last.pt",
        )
