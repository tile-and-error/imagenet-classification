import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict

import numpy as np  # a torchvision dependency, so always installed
import torch
from torch import Tensor
from torch.amp.grad_scaler import GradScaler
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import StateDict

from lwfm.core.graph import ExecutionGraph
from lwfm.core.types import Batch
from lwfm.loss.losses import LossComposer
from lwfm.results.sinks import OutputSink

if TYPE_CHECKING:
    from lwfm.training.callbacks import Callback

type Precision = Literal["fp32", "bf16", "fp16"]
# When the trainer calls scheduler.step(): after each optimizer step, or after each
# full epoch
type SchedulerInterval = Literal["step", "epoch"]
type StopReason = Literal["max_epochs", "max_steps", "stopped", "interrupted", "failed"]
# (global_step, validation metrics) for every validation, in order
type History = list[tuple[int, dict[str, float]]]
# What a hook receives after the state: the batch (on_step_start), the step output
# (on_step_end), the validation metrics (on_validation_end) or the result (on_fit_end)
type HookArg = Batch | StepOutput | dict[str, float] | TrainingResult
# What a callback saves in last.pt to carry on after a resume, e.g. its best value
type CallbackState = dict[str, float | int | None]


class RngState(TypedDict):
    """Every random generator a run draws from, as tensors and plain values so
    `torch.load(..., weights_only=True)` reads it back."""

    torch: Tensor
    cuda: Tensor | None  # the training device's, on a GPU
    python: tuple[int, tuple[int, ...], float | None]
    numpy: tuple[str, Tensor, int, int, float]


class Checkpoint(TypedDict):
    """`TrainingState.state_dict()`: everything needed to resume a fit exactly."""

    graph: dict[str, Tensor]  # the whole graph, teachers included
    loss: dict[str, Tensor]
    optimizer: StateDict
    scheduler: StateDict | None
    scaler: StateDict | None
    global_step: int
    epoch: int
    # The point to resume from: batches of the unfinished epoch already trained on,
    # and the generators then and when the epoch's loader was created
    batches_in_epoch: int
    rng: RngState | None
    rng_at_epoch_start: RngState | None
    callbacks: list[tuple[str, CallbackState]]  # (class name, state), in order


def get_rng_state(device: torch.device) -> RngState:
    numpy_state = np.random.get_state()
    assert isinstance(numpy_state, tuple)  # not the dict that legacy=False gives
    name, key, position, has_gauss, cached_gaussian = numpy_state
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": (
            name,
            torch.from_numpy(key.astype(np.int64)),
            position,
            has_gauss,
            cached_gaussian,
        ),
    }


def set_rng_state(rng: RngState, device: torch.device) -> None:
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    random.setstate(rng["python"])
    name, key, position, has_gauss, cached_gaussian = rng["numpy"]
    key_array = key.numpy().astype(np.uint32)
    np.random.set_state((name, key_array, position, has_gauss, cached_gaussian))


class StepOutput(NamedTuple):
    total_loss: Tensor  # detached
    loss_terms: dict[str, Tensor]  # detached, by LossBinding name


@dataclass
class TrainingState:
    """Everything about one `fit` call that a step or a callback may need.

    `Trainer.fit` creates one per call and passes it to `step_fn` and to every
    callback hook. Counters: `global_step` counts optimizer steps; `epoch` counts
    complete passes over the train loader; `accumulated` counts the batches whose
    gradients are waiting for the next optimizer step.
    """

    graph: ExecutionGraph
    loss: LossComposer
    optimizer: torch.optim.Optimizer
    device: torch.device
    precision: Precision = "fp32"
    scaler: GradScaler | None = None  # fp16 only
    accumulate_grad_batches: int = 1
    gradient_clip_norm: float | None = None
    scheduler: LRScheduler | None = None
    scheduler_interval: SchedulerInterval | None = None
    output_sink: OutputSink | None = None
    callbacks: Sequence["Callback"] = ()
    # Names of the validation metrics, so callbacks can check theirs before training
    metric_names: tuple[str, ...] = ()
    global_step: int = 0
    epoch: int = 0
    accumulated: int = 0
    is_last_batch: bool = False
    last_val_metrics: dict[str, float] = field(default_factory=dict)
    # Set by a callback to stop training at the next optimizer step
    should_stop: bool = False
    # Set by steps.backward, so the trainer can tell whether a custom step used it
    used_backward_helper: bool = False
    # Where to resume from (see Checkpoint), updated at every optimizer step
    batches_in_epoch: int = 0
    rng: RngState | None = None
    rng_at_epoch_start: RngState | None = None

    @property
    def is_accumulation_boundary(self) -> bool:
        # An optimizer step is due after k batches, and at the end of every epoch so
        # gradients never carry over into the next one
        return self.accumulated >= self.accumulate_grad_batches or self.is_last_batch

    def emit(self, hook: str, *args: HookArg) -> None:
        for callback in self.callbacks:
            getattr(callback, hook)(self, *args)

    def state_dict(self) -> Checkpoint:
        """Tensors and plain values only, so `torch.load(..., weights_only=True)` can
        read it back. The whole graph is saved, teachers included: an EMA teacher
        changes during training."""
        return {
            "graph": self.graph.state_dict(),
            "loss": self.loss.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": None
            if self.scheduler is None
            else self.scheduler.state_dict(),
            "scaler": None if self.scaler is None else self.scaler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "batches_in_epoch": self.batches_in_epoch,
            "rng": self.rng,
            "rng_at_epoch_start": self.rng_at_epoch_start,
            "callbacks": [
                (type(callback).__name__, callback.state_dict())
                for callback in self.callbacks
            ],
        }

    def load_state_dict(self, checkpoint: Checkpoint) -> None:
        """Restores everything but the callbacks, whose `on_fit_start` would reset
        them: `load_callback_states` restores those once it has run."""
        for name, part in (("scheduler", self.scheduler), ("scaler", self.scaler)):
            if (part is None) != (checkpoint[name] is None):
                saved = "no" if checkpoint[name] is None else "a"
                given = "no" if part is None else "a"
                raise ValueError(
                    f"the checkpoint has {saved} {name}, but this fit has {given} "
                    f"{name}: resume with the settings it was saved with"
                )
        self.graph.load_state_dict(checkpoint["graph"])
        self.loss.load_state_dict(checkpoint["loss"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None and checkpoint["scheduler"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.scaler is not None and checkpoint["scaler"] is not None:
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.global_step, self.epoch = checkpoint["global_step"], checkpoint["epoch"]
        self.batches_in_epoch = checkpoint["batches_in_epoch"]
        self.rng = checkpoint["rng"]
        self.rng_at_epoch_start = checkpoint["rng_at_epoch_start"]

    def load_callback_states(self, saved: list[tuple[str, CallbackState]]) -> None:
        saved_names = [name for name, _ in saved]
        names = [type(callback).__name__ for callback in self.callbacks]
        if saved_names != names:
            raise ValueError(
                f"the checkpoint was saved with callbacks {saved_names}, but this fit "
                f"has {names}: resume with the same callbacks, in the same order"
            )
        for callback, (_, callback_state) in zip(self.callbacks, saved, strict=True):
            callback.load_state_dict(callback_state)


@dataclass(frozen=True)
class TrainingResult:
    global_step: int
    epochs_completed: int
    stop_reason: StopReason
    history: History

    def best(
        self, metric: str, goal: Literal["max", "min"] = "max"
    ) -> dict[str, float]:
        """The validation with the best `metric`, plus the step it ran at."""
        if not self.history:
            raise ValueError("no validation ran, so there is no best result")
        pick = max if goal == "max" else min
        step, values = pick(self.history, key=lambda entry: entry[1][metric])
        return values | {"step": step}
