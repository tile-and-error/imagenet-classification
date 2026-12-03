"""What the checkpoint files hold. Which files are written, and when, is tested in
test_training_callbacks.py; here: last.pt is enough to resume, a crash saves the
weights it crashed with, best.pt keeps the best weights rather than the latest,
and the fit stage's save_checkpoint writes files that load back."""

from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.optim.lr_scheduler import StepLR

from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.orchestration.stages import save_checkpoint
from lwfm.training import Callback, Trainer, TrainingState
from lwfm.training.callbacks import ModelCheckpoint
from lwfm.training.state import StepOutput

from conftest import bare_state, batches, classifier, setup

STEPS = 4  # optimizer steps in a whole run, one batch each


def assert_same_weights(got: Mapping[str, Tensor], want: Mapping[str, Tensor]) -> None:
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert torch.equal(got[name], value), name


def train(
    seed: int,
    data: slice,
    run_dir: Path,
    resume_from: Path | None = None,
    restore_optimizer: bool = True,
) -> ExecutionGraph:
    """Trains a seeded student on `batches(STEPS)[data]`, one optimizer step per
    batch, and saves last.pt in `run_dir`. Momentum and a per-step StepLR make the
    optimizer and scheduler state matter. With `resume_from`, first restores the
    graph and loss from that last.pt, and the optimizer and scheduler too unless
    `restore_optimizer` is False."""
    _, graph, loss, _ = setup(seed=seed)
    optimizer = torch.optim.SGD(graph.parameters(), lr=0.1, momentum=0.9)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    if resume_from is not None:
        last = torch.load(resume_from, weights_only=True)
        graph.load_state_dict(last["graph"])
        loss.load_state_dict(last["loss"])
        if restore_optimizer:
            optimizer.load_state_dict(last["optimizer"])
            scheduler.load_state_dict(last["scheduler"])
    train_batches = batches(STEPS)[data]
    Trainer(device="cpu", max_steps=len(train_batches)).fit(
        graph,
        train_batches,
        loss,
        optimizer,
        scheduler=scheduler,
        scheduler_interval="step",
        callbacks=[ModelCheckpoint(run_dir, node="student")],
    )
    return graph


# --- last.pt --------------------------------------------------------------------


def test_resuming_from_last_reproduces_an_uninterrupted_run(tmp_path: Path) -> None:
    whole = train(seed=0, data=slice(0, STEPS), run_dir=tmp_path / "whole")
    train(seed=0, data=slice(0, 2), run_dir=tmp_path / "first_half")
    # A different seed, so only what last.pt restores can make the runs agree
    resumed = train(
        seed=1,
        data=slice(2, STEPS),
        run_dir=tmp_path / "second_half",
        resume_from=tmp_path / "first_half/checkpoints/last.pt",
    )
    assert_same_weights(resumed.state_dict(), whole.state_dict())


def test_resuming_the_weights_alone_does_not_reproduce_the_run(
    tmp_path: Path,
) -> None:
    # The control for the test above: without the momentum buffers and the decayed
    # learning rate the runs differ, so it is last.pt's optimizer and scheduler
    # state, not chance, that makes them agree there
    whole = train(seed=0, data=slice(0, STEPS), run_dir=tmp_path / "whole")
    train(seed=0, data=slice(0, 2), run_dir=tmp_path / "first_half")
    resumed = train(
        seed=1,
        data=slice(2, STEPS),
        run_dir=tmp_path / "second_half",
        resume_from=tmp_path / "first_half/checkpoints/last.pt",
        restore_optimizer=False,
    )
    weights, want = resumed.state_dict(), whole.state_dict()
    assert not all(torch.equal(weights[name], want[name]) for name in want)


@pytest.mark.parametrize(
    "error", [KeyboardInterrupt, RuntimeError], ids=["ctrl_c", "crash"]
)
def test_an_early_exit_saves_the_state_it_exited_with(
    tmp_path: Path, error: type[BaseException]
) -> None:
    class ExitAfterStep2(Callback):
        def on_step_end(self, state: TrainingState, output: StepOutput) -> None:
            if state.global_step == 2:
                raise error

    _, graph, loss, optimizer = setup()
    with pytest.raises(error):
        Trainer(device="cpu", max_epochs=1).fit(
            graph,
            batches(STEPS),
            loss,
            optimizer,
            callbacks=[ExitAfterStep2(), ModelCheckpoint(tmp_path, node="student")],
        )
    _, reference, loss, optimizer = setup()
    Trainer(device="cpu", max_steps=2).fit(reference, batches(STEPS), loss, optimizer)

    last = torch.load(tmp_path / "checkpoints/last.pt", weights_only=True)
    assert last["global_step"] == 2
    assert_same_weights(last["graph"], reference.state_dict())
    assert_same_weights(
        torch.load(tmp_path / "checkpoints/last_weights.pt", weights_only=True),
        reference.deployable_model("student").state_dict(),
    )


# --- best.pt --------------------------------------------------------------------


def test_best_keeps_the_weights_of_the_best_validation(tmp_path: Path) -> None:
    _, graph, loss, optimizer = setup()
    checkpoint = ModelCheckpoint(tmp_path, node="student", monitored_metric="top1")
    state = bare_state(graph, loss, optimizer)
    checkpoint.on_fit_start(state)
    best = {
        name: value.clone()
        for name, value in graph.deployable_model("student").state_dict().items()
    }
    checkpoint.on_validation_end(state, {"top1": 0.9})
    with torch.no_grad():
        for parameter in graph.parameters():
            parameter.zero_()
    checkpoint.on_validation_end(state, {"top1": 0.5})  # worse: best.pt stays

    assert_same_weights(
        torch.load(tmp_path / "checkpoints/best.pt", weights_only=True), best
    )


# --- save_checkpoint (the fit stage) --------------------------------------------


def test_save_checkpoint_writes_the_fit_state_and_the_deployable_weights(
    tmp_path: Path,
) -> None:
    student, _, _, optimizer = setup()
    teacher = ModelNode(
        "teacher", classifier(), inputs="inputs.image", outputs="z", frozen=True
    )
    graph = ExecutionGraph([student, teacher])
    save_checkpoint(
        tmp_path, graph, optimizer, epoch=3, global_step=12, deployed_nodes=["student"]
    )

    fit = torch.load(tmp_path / "artifacts/fit_last.pt", weights_only=True)
    assert (fit["epoch"], fit["global_step"]) == (3, 12)
    assert_same_weights(fit["model_state_dict"], graph.state_dict())  # teacher too
    assert fit["optimizer_state_dict"] == optimizer.state_dict()
    # The student alone, loading strictly into a fresh module
    fresh = classifier()
    fresh.load_state_dict(
        torch.load(tmp_path / "artifacts/model_weights.pt", weights_only=True)
    )
    assert_same_weights(fresh.state_dict(), student.module.state_dict())
    # No temporary files left behind
    assert sorted(path.name for path in (tmp_path / "artifacts").iterdir()) == [
        "fit_last.pt",
        "model_weights.pt",
    ]
