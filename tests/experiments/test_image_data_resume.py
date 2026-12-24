"""`ImageData` under `Trainer.fit(resume_from=last.pt)`. A resumed run must train on the
batches an uninterrupted one would have, in order and in augmentation."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torchmetrics.classification import MulticlassAccuracy
from torchvision.io import write_png

from experiments.utils.data import splits
from experiments.utils.data.datasets import DATASETS
from experiments.utils.data.images import ImageData
from lwfm.core.graph import ExecutionGraph, ModelNode
from lwfm.core.types import Batch
from lwfm.evaluation.metrics import MetricBinding
from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.training import Callback, Trainer, TrainingState
from lwfm.training.callbacks import ModelCheckpoint
from lwfm.training.trainer import seed_everything

CLASSES, IMAGES_PER_CLASS, BATCH_SIZE, EPOCHS = 2, 6, 4, 2
BATCHES_PER_EPOCH = CLASSES * IMAGES_PER_CLASS // BATCH_SIZE

type Seen = list[tuple[list[str], Tensor]]  # each batch's sample ids and images


class Recorder(Callback):
    def __init__(self) -> None:
        self.seen: Seen = []

    def on_step_start(self, state: TrainingState, batch: Batch) -> None:
        self.seen.append((batch["meta"]["sample_id"], batch["inputs"]["image"].clone()))


@pytest.fixture
def split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "images"
    generator = torch.Generator().manual_seed(0)
    for part in ("train", "test"):
        for label in range(CLASSES):
            folder = root / part / f"{label:03d}"
            folder.mkdir(parents=True)
            for i in range(IMAGES_PER_CLASS):
                pixels = torch.randint(0, 256, (3, 64, 64), generator=generator)
                write_png(pixels.to(torch.uint8), str(folder / f"{part}_{i}.png"))
    spec = replace(DATASETS["tiny-imagenet"], root=root)
    monkeypatch.setitem(DATASETS, "tiny-imagenet", spec)
    monkeypatch.setattr(splits, "REPO", tmp_path)  # where the manifests go
    return splits.make_split("tiny-imagenet", train_fraction=1.0)


def train(
    split: str,
    run_dir: Path,
    max_steps: int = EPOCHS * BATCHES_PER_EPOCH,
    *,
    seed: int = 0,
    workers: int = 0,
    dropout: float = 0.0,
    hidden: int = 2,
    resume: bool = False,
) -> Seen:
    """One run from a fresh start, as a new process would make it."""
    seed_everything(seed)
    model = nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(3, hidden),
        nn.Linear(hidden, CLASSES),
    )
    graph = ExecutionGraph(
        [ModelNode("student", model, inputs=["inputs.image"], outputs=["logits"])]
    )
    ce = LossBinding("ce", nn.CrossEntropyLoss(), ["student.logits", "targets.class"])
    data = ImageData("tiny-imagenet", split, batch_size=BATCH_SIZE, workers=workers)
    val_data = ImageData("tiny-imagenet", split, workers=0)
    recorder, top1 = Recorder(), MulticlassAccuracy(CLASSES, average="micro")
    Trainer(device="cpu", max_steps=max_steps).fit(
        graph,
        data.train_dataloader(),
        LossComposer([ce]),
        torch.optim.SGD(graph.parameters(), lr=0.1),
        val_loader=val_data.test_dataloader(),
        metrics=[MetricBinding("top1", top1, ["student.logits", "targets.class"])],
        callbacks=[recorder, ModelCheckpoint(run_dir, node="student")],
        resume_from=run_dir / "checkpoints/last.pt" if resume else None,
    )
    return recorder.seen


def assert_same_batches(actual: Seen, expected: Seen) -> None:
    assert [ids for ids, _ in actual] == [ids for ids, _ in expected]
    for (_, images), (_, expected_images) in zip(actual, expected, strict=True):
        assert torch.equal(images, expected_images)


@pytest.mark.parametrize(
    ("workers", "dropout", "stop_at"),
    [
        (0, 0.0, BATCHES_PER_EPOCH),
        (0, 0.0, BATCHES_PER_EPOCH + 1),
        (1, 0.5, BATCHES_PER_EPOCH + 2),  # one worker process, as each is slow to start
    ],
    ids=["epoch_boundary", "mid_epoch", "mid_epoch_in_a_worker"],
)
def test_a_resumed_run_sees_the_batches_of_an_uninterrupted_one(
    split: str, tmp_path: Path, workers: int, dropout: float, stop_at: int
) -> None:
    whole = train(split, tmp_path / "whole", workers=workers, dropout=dropout)
    before = train(split, tmp_path / "cut", stop_at, workers=workers, dropout=dropout)
    after = train(
        split, tmp_path / "cut", workers=workers, dropout=dropout, resume=True
    )
    assert_same_batches(before + after, whole)


def test_each_epoch_and_seed_has_its_own_order(split: str, tmp_path: Path) -> None:
    def epochs(seed: int) -> list[list[str]]:
        ids = [i for batch, _ in train(split, tmp_path, seed=seed) for i in batch]
        size = CLASSES * IMAGES_PER_CLASS
        return [ids[start : start + size] for start in range(0, len(ids), size)]

    orders = epochs(seed=0) + epochs(seed=1)
    assert len({tuple(order) for order in orders}) == 2 * EPOCHS
    assert len({tuple(sorted(order)) for order in orders}) == 1  # all images, once


def test_models_trained_with_one_seed_share_their_batches(
    split: str, tmp_path: Path
) -> None:
    small = train(split, tmp_path / "small", BATCHES_PER_EPOCH, workers=1)
    # Its initial weights and dropout draw more random numbers
    large = train(
        split, tmp_path / "large", BATCHES_PER_EPOCH, workers=1, hidden=64, dropout=0.5
    )
    assert_same_batches(large, small)
