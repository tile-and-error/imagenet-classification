import copy
import json
from pathlib import Path
from typing import Literal

import pytest
import torch
from torch import nn

from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.core.types import Batch
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.results.router import OutputRouter
from lwfm.results.sinks import LocalFileSink
from lwfm.training import Callback, Trainer, TrainingResult, TrainingState
from lwfm.training.callbacks import (
    EarlyStopping,
    EMAUpdate,
    LossWeightSchedule,
    ModelCheckpoint,
    RestoreBestWeights,
    improved,
)

from conftest import (
    CE_READS,
    K,
    ListSink,
    bare_state,
    batches,
    classifier,
    constant_metric,
    setup,
)

# --- LossWeightSchedule ---------------------------------------------------------


def test_loss_weight_schedule_sets_the_weight_every_step() -> None:
    node, graph, loss, optimizer = setup(weight=0.0)
    seen = []

    class Watch(Callback):  # runs after the schedule, so it sees the new weight
        def on_step_start(self, state: TrainingState, batch: Batch) -> None:
            seen.append(state.loss.loss_bindings[0].weight)

    ramp = LossWeightSchedule("ce", lambda step: min(1.0, step / 4))
    Trainer(device="cpu", max_epochs=1).fit(
        graph, batches(5), loss, optimizer, callbacks=[ramp, Watch()]
    )
    assert seen == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_loss_weight_schedule_rejects_an_unknown_binding() -> None:
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match="no loss binding named 'kd'"):
        Trainer(device="cpu", max_steps=1).fit(
            graph,
            batches(1),
            loss,
            optimizer,
            callbacks=[LossWeightSchedule("kd", lambda step: 1.0)],
        )


# --- EarlyStopping --------------------------------------------------------------


def test_early_stopping_after_max_validations_without_improvement() -> None:
    # The metric never changes, so validation 1 sets the best, and 2 and 3 don't improve
    _, graph, loss, optimizer = setup()
    result = Trainer(device="cpu", max_epochs=10).fit(
        graph,
        batches(2),
        loss,
        optimizer,
        val_loader=batches(1),
        metrics=constant_metric(),
        callbacks=[EarlyStopping("const", max_validations_without_improvement=2)],
    )
    assert (result.stop_reason, result.epochs_completed) == ("stopped", 3)


def test_early_stopping_counts_from_the_last_improvement() -> None:
    _, graph, loss, optimizer = setup()
    stopper = EarlyStopping(
        "top1", max_validations_without_improvement=2, min_delta=0.05
    )
    state = bare_state(graph, loss, optimizer)
    stopper.on_fit_start(state)
    for value in (0.5, 0.52, 0.6, 0.61):  # 0.52 and 0.61 are within min_delta
        stopper.on_validation_end(state, {"top1": value})
    assert not state.should_stop
    stopper.on_validation_end(state, {"top1": 0.6})
    assert state.should_stop


@pytest.mark.parametrize("with_validation", [True, False])
def test_monitored_metric_must_be_a_validation_metric(with_validation: bool) -> None:
    _, graph, loss, optimizer = setup()
    val_loader, metrics = (
        (batches(1), constant_metric()) if with_validation else (None, [])
    )
    with pytest.raises(ValueError, match="monitors 'top1'"):
        Trainer(device="cpu", max_steps=1).fit(
            graph,
            batches(1),
            loss,
            optimizer,
            callbacks=[EarlyStopping("top1")],
            val_loader=val_loader,
            metrics=metrics,
        )


@pytest.mark.parametrize(
    ("value", "best", "goal", "min_delta", "expected"),
    [
        (0.5, None, "max", 0.0, True),  # the first value always counts as better
        (0.6, 0.5, "max", 0.0, True),
        (0.5, 0.5, "max", 0.0, False),  # equal is not better
        (0.54, 0.5, "max", 0.05, False),  # better, but by less than min_delta
        (0.4, 0.5, "min", 0.0, True),
        (0.6, 0.5, "min", 0.0, False),
        (0.47, 0.5, "min", 0.05, False),
    ],
)
def test_improved(
    value: float,
    best: float,
    goal: Literal["max", "min"],
    min_delta: float,
    expected: bool,
) -> None:
    assert improved(value, best, goal, min_delta) is expected


def test_goal_must_be_max_or_min(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'max' or 'min'"):
        EarlyStopping("top1", goal="maximum")  # type: ignore[arg-type]  # deliberate
    with pytest.raises(ValueError, match="'max' or 'min'"):
        ModelCheckpoint(
            tmp_path,
            node="student",
            monitored_metric="top1",
            goal="maximum",  # type: ignore[arg-type]
        )


def test_callbacks_start_afresh_in_every_fit(tmp_path: Path) -> None:
    # The same callback instances in two fits. Each fit must reset them. Otherwise the
    # second fit inherits the first's best value, stops one validation early and never
    # saves best.pt.
    stopper = EarlyStopping("const", max_validations_without_improvement=1)
    checkpoint = ModelCheckpoint(
        tmp_path, node="student", monitored_metric="const", save_last=False
    )
    for _ in range(2):
        _, graph, loss, optimizer = setup()
        sink = ListSink()
        result = Trainer(device="cpu", max_epochs=10).fit(
            graph,
            batches(2),
            loss,
            optimizer,
            val_loader=batches(1),
            metrics=constant_metric(),
            callbacks=[stopper, checkpoint],
            output_sink=sink,
        )
        # Validation 1 sets the best (and saves it); validation 2 doesn't improve
        assert (result.stop_reason, result.epochs_completed) == ("stopped", 2)
        assert [e.name for e in sink.events if e.kind == "artifact"] == [
            "checkpoint/best"
        ]


# --- ModelCheckpoint ------------------------------------------------------------


def test_checkpoint_saves_best_only_on_improvement(
    tmp_path: Path, sink: ListSink
) -> None:
    node, graph, loss, optimizer = setup()
    checkpoint = ModelCheckpoint(tmp_path, node="student", monitored_metric="top1")
    state = bare_state(graph, loss, optimizer, sink)
    checkpoint.on_fit_start(state)
    for step, value in [(1, 0.5), (2, 0.4), (3, 0.6)]:
        state.global_step = step
        checkpoint.on_validation_end(state, {"top1": value})

    saves = [(e.name, str(e.value), e.step) for e in sink.events]
    assert saves == [
        ("checkpoint/best", "checkpoints/best.pt", 1),  # relative to the run dir
        ("checkpoint/best", "checkpoints/best.pt", 3),
    ]
    # best.pt is the deployable module alone, and loads strictly into a fresh one
    weights = torch.load(tmp_path / "checkpoints/best.pt", weights_only=True)
    classifier().load_state_dict(weights)


def test_checkpoint_last_holds_the_full_training_state(tmp_path: Path) -> None:
    _, graph, loss, optimizer = setup()
    checkpoint = ModelCheckpoint(tmp_path, node="student")  # no monitored metric
    state = bare_state(graph, loss, optimizer)
    state.global_step, state.epoch = 7, 2
    checkpoint.on_fit_start(state)
    checkpoint.on_validation_end(state, {"top1": 1.0})
    checkpoint.on_fit_end(state, TrainingResult(7, 2, "max_epochs", []))

    assert not (tmp_path / "checkpoints/best.pt").exists()
    last = torch.load(tmp_path / "checkpoints/last.pt", weights_only=True)
    assert set(last) == {
        "graph",
        "loss",
        "optimizer",
        "scheduler",
        "scaler",
        "global_step",
        "epoch",
        "batches_in_epoch",
        "rng",
        "rng_at_epoch_start",
        "callbacks",
    }
    assert (last["global_step"], last["epoch"]) == (7, 2)


def test_checkpoint_last_weights_hold_only_the_node(
    tmp_path: Path, sink: ListSink
) -> None:
    student, graph, loss, optimizer = setup()
    teacher = ModelNode(
        "teacher", classifier(), inputs="inputs.image", outputs="z", frozen=True
    )
    graph = ExecutionGraph([student, teacher])
    checkpoint = ModelCheckpoint(tmp_path, node="student")
    state = bare_state(graph, loss, optimizer, sink)
    checkpoint.on_fit_start(state)
    checkpoint.on_fit_end(state, TrainingResult(0, 0, "max_steps", []))

    assert [(e.name, str(e.value)) for e in sink.events] == [
        ("checkpoint/last", "checkpoints/last.pt"),
        ("checkpoint/last_weights", "checkpoints/last_weights.pt"),
    ]
    weights = torch.load(tmp_path / "checkpoints/last_weights.pt", weights_only=True)
    fresh = classifier()
    fresh.load_state_dict(weights)  # strict, so the student's keys and nothing else
    for got, want in zip(fresh.parameters(), student.parameters(), strict=True):
        assert torch.equal(got, want)


def test_checkpoint_without_save_last_writes_no_last(tmp_path: Path) -> None:
    _, graph, loss, optimizer = setup()
    checkpoint = ModelCheckpoint(tmp_path, node="student", save_last=False)
    state = bare_state(graph, loss, optimizer)
    checkpoint.on_fit_start(state)
    checkpoint.on_fit_end(state, TrainingResult(0, 0, "max_steps", []))
    assert not (tmp_path / "checkpoints/last.pt").exists()
    assert not (tmp_path / "checkpoints/last_weights.pt").exists()


def test_checkpoint_goal_min_saves_when_the_metric_falls(
    tmp_path: Path, sink: ListSink
) -> None:
    _, graph, loss, optimizer = setup()
    checkpoint = ModelCheckpoint(
        tmp_path, node="student", monitored_metric="loss", goal="min"
    )
    state = bare_state(graph, loss, optimizer, sink, metric_names=("loss",))
    checkpoint.on_fit_start(state)
    for step, value in enumerate([1.0, 0.5, 0.7, 0.4], start=1):
        state.global_step = step
        checkpoint.on_validation_end(state, {"loss": value})
    assert [e.step for e in sink.events if e.name == "checkpoint/best"] == [1, 2, 4]


def test_checkpoint_in_a_real_run_records_artifacts(tmp_path: Path) -> None:
    _, graph, loss, optimizer = setup()
    with OutputRouter(LocalFileSink(tmp_path)) as sink:
        Trainer(device="cpu", max_epochs=2).fit(
            graph,
            batches(2),
            loss,
            optimizer,
            val_loader=batches(1),
            metrics=constant_metric(),
            callbacks=[
                ModelCheckpoint(tmp_path, node="student", monitored_metric="const")
            ],
            output_sink=sink,
        )
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").open()]
    artifacts = [(e["name"], e["value"]) for e in events if e["kind"] == "artifact"]
    # The constant metric improves once (the first validation), then never again.
    # last.pt is saved after the first epoch and when fit ends, not twice at the end
    assert artifacts == [
        ("checkpoint/best", "checkpoints/best.pt"),
        ("checkpoint/last", "checkpoints/last.pt"),
        ("checkpoint/last", "checkpoints/last.pt"),
        ("checkpoint/last_weights", "checkpoints/last_weights.pt"),
    ]


def test_checkpoint_rejects_an_unknown_node(tmp_path: Path) -> None:
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match="'teacher'"):
        ModelCheckpoint(tmp_path, node="teacher").on_fit_start(
            bare_state(graph, loss, optimizer)
        )


# --- RestoreBestWeights ----------------------------------------------------------


def test_restore_best_weights_ends_with_the_best_validations_weights() -> None:
    node, graph, loss, optimizer = setup()
    seen = {}

    class Record(Callback):  # registered first, to see the weights before a restore
        def on_validation_end(
            self, state: TrainingState, metrics: dict[str, float]
        ) -> None:
            seen.setdefault("best", copy.deepcopy(node.module.state_dict()))

        def on_fit_end(self, state: TrainingState, result: TrainingResult) -> None:
            seen["final"] = copy.deepcopy(node.module.state_dict())

    # The constant metric only "improves" at the first validation, so that one is best
    Trainer(device="cpu", max_epochs=3).fit(
        graph,
        batches(2),
        loss,
        optimizer,
        val_loader=batches(1),
        metrics=constant_metric(),
        callbacks=[Record(), RestoreBestWeights("student", "const")],
    )
    for name, value in node.module.state_dict().items():
        torch.testing.assert_close(value, seen["best"][name])
        assert not torch.equal(value, seen["final"][name])  # training moved on


@pytest.mark.parametrize(
    ("callback", "match"),
    [
        (RestoreBestWeights("studnet", "top1"), "graph has"),
        (RestoreBestWeights("student", "top5"), "monitors 'top5'"),
    ],
    ids=["unknown_node", "unknown_metric"],
)
def test_restore_best_weights_checks_its_node_and_metric(
    callback: RestoreBestWeights, match: str
) -> None:
    _, graph, loss, optimizer = setup()
    with pytest.raises(ValueError, match=match):
        callback.on_fit_start(bare_state(graph, loss, optimizer))


# --- EMAUpdate ------------------------------------------------------------------


def ema_graph() -> tuple[ModelNode, ModelNode, ExecutionGraph]:
    """A student and a frozen copy of it as teacher, with the teacher's weights set
    to 1 so an EMA update visibly moves them."""
    torch.manual_seed(0)
    module = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(12), nn.Linear(12, K))
    student = ModelNode("student", module, inputs="inputs.image", outputs="logits")
    teacher = ModelNode(
        "teacher",
        copy.deepcopy(module),
        inputs="inputs.image",
        outputs="logits",
        frozen=True,
    )
    with torch.no_grad():  # start the teacher somewhere else, to see it move
        for p in teacher.parameters():
            p.fill_(1.0)
    return student, teacher, ExecutionGraph([student, teacher])


def test_ema_moves_the_target_towards_the_source() -> None:
    student, teacher, graph = ema_graph()
    loss = LossComposer([LossBinding("ce", nn.CrossEntropyLoss(), CE_READS)])
    expected = []

    class Expect(Callback):  # registered first, so it sees the weights before EMA
        def on_after_optimizer_step(self, state: TrainingState) -> None:
            expected.append(
                [
                    0.9 * t + 0.1 * s
                    for t, s in zip(
                        teacher.parameters(), student.parameters(), strict=True
                    )
                ]
            )

    Trainer(device="cpu", max_steps=1).fit(
        graph,
        batches(1),
        loss,
        torch.optim.SGD(student.parameters(), lr=0.1),
        callbacks=[Expect(), EMAUpdate("student", "teacher", momentum=0.9)],
    )
    for want, got in zip(expected[0], teacher.parameters(), strict=True):
        torch.testing.assert_close(got, want)
    for b_teacher, b_student in zip(teacher.buffers(), student.buffers(), strict=True):
        assert torch.equal(b_teacher, b_student)  # BatchNorm statistics copied


def test_ema_rejects_different_architectures() -> None:
    student = ModelNode("student", classifier(), inputs="inputs.image", outputs="z")
    other = ModelNode(
        "teacher",
        nn.Sequential(nn.Flatten(), nn.Linear(12, 5)),
        inputs="inputs.image",
        outputs="z",
        frozen=True,
    )
    graph = ExecutionGraph([student, other])
    state = bare_state(graph, None, None)  # type: ignore[arg-type]  # unused by EMA
    with pytest.raises(ValueError, match="same architecture"):
        EMAUpdate("student", "teacher").on_fit_start(state)


def test_ema_rejects_an_unknown_node() -> None:
    _, _, graph = ema_graph()
    state = bare_state(graph, None, None)  # type: ignore[arg-type]  # unused by EMA
    with pytest.raises(ValueError, match="no node 'techer'"):
        EMAUpdate("student", "techer").on_fit_start(state)


def test_ema_rejects_a_bad_momentum() -> None:
    with pytest.raises(ValueError, match="momentum"):
        EMAUpdate("student", "teacher", momentum=1.5)
