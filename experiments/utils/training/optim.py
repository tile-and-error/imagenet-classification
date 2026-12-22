"""Optimizers and learning-rate schedules."""

from collections.abc import Iterable

from torch import nn
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    OneCycleLR,
    SequentialLR,
)


def make_optimizer(
    parameters: Iterable[nn.Parameter], *, name: str, lr: float, weight_decay: float
) -> Optimizer:
    if name == "adamw":
        return AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return SGD(
            parameters, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay
        )
    raise ValueError(f"unknown optimizer {name!r}")


def make_scheduler(
    optimizer: Optimizer, *, schedule: str, total_steps: int, warmup_steps: int
) -> LRScheduler:
    if schedule == "one_cycle":  # has its own warmup
        return OneCycleLR(optimizer, 2 * optimizer.param_groups[0]["lr"], total_steps)
    if schedule == "cosine":
        warmup = LinearLR(optimizer, 0.01, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(optimizer, total_steps - warmup_steps)
        return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
    raise ValueError(f"unknown schedule {schedule!r}")
