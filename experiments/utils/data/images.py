"""A split as an lwfm DataModule."""

import random
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import _BaseDataLoaderIter
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from experiments.utils.data.datasets import DATASETS
from experiments.utils.data.splits import read_csv, split_folder
from lwfm.core.types import Batch
from lwfm.data.modules import DataModule


class ManifestDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]], transform: v2.Transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Batch:
        row = self.rows[i]
        image = decode_image(str(self.root / row["path"]), mode=ImageReadMode.RGB)
        return {
            "inputs": {"image": self.transform(image)},
            "targets": {"class": int(row["label"])},
            "meta": {"sample_id": row["sample_id"]},
        }


class TrainLoader(DataLoader):
    """Reseeds its generator from Python's `random` as each epoch starts. The trial
    seeds that stream and last.pt restores it, so a resumed run sees the same batches.
    Models draw from torch's stream instead, so trials with one seed share an order
    whatever they train. The generator also seeds the workers, and so the augmentation.

    With workers=0, augmentation shares torch's global stream with the model. Another
    model then gets other crops and, if it has dropout, so may a mid-epoch resume."""

    generator: torch.Generator

    def __iter__(self) -> _BaseDataLoaderIter:
        self.generator.manual_seed(random.getrandbits(63))
        return super().__iter__()


class ImageData(DataModule):
    """One split of one dataset, and what the models and losses need to know of it."""

    def __init__(
        self,
        dataset: str,
        split: str,
        *,
        batch_size: int = 256,
        eval_batch_size: int = 512,
        workers: int = 5,
    ):
        self.spec, self.name = DATASETS[dataset], f"{dataset}_{split}"
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size
        self.workers = workers
        folder = split_folder(dataset, split)
        self.rows = {s: read_csv(folder / f"{s}.csv") for s in ("train", "val", "test")}
        classes = read_csv(folder / "class_to_idx.csv")
        self.classes = [row["class"] for row in classes]  # in label order
        self.num_classes = len(self.classes)
        self.has_other = self.classes[-1] == "other"

    def class_weights(self) -> Tensor:
        """w_c = N / (C * n_c), which gives every class an equal share of the loss."""
        labels = torch.tensor([int(row["label"]) for row in self.rows["train"]])
        counts = torch.bincount(labels, minlength=self.num_classes)
        return counts.sum() / (self.num_classes * counts.float())

    def teacher_classes(self) -> tuple[list[int], list[int]]:
        """ImageNet-1k indices of the named classes, and of those behind "other"."""
        named = [self.spec.imagenet_index(c) for c in self.classes if c != "other"]
        if None in named:
            raise ValueError("a named class has no ImageNet-1k equivalent")
        label = str(self.num_classes - 1)
        folders = {  # paths are train/<folder>/<file>
            row["path"].split("/")[1]
            for row in self.rows["train"]
            if self.has_other and row["label"] == label
        }
        other = [self.spec.imagenet_index(folder) for folder in sorted(folders)]
        return [i for i in named if i is not None], [i for i in other if i is not None]

    def loader(self, split: str, *, train: bool = False) -> DataLoader:
        spec = self.spec
        # Only training may draw from `random`, as a resumed run skips past validations
        return (TrainLoader if train else DataLoader)(
            ManifestDataset(
                spec.root,
                self.rows[split],
                spec.train_transform if train else spec.eval_transform,
            ),
            batch_size=self.batch_size if train else self.eval_batch_size,
            shuffle=train,
            drop_last=train,
            generator=torch.Generator(),  # private, to leave the global stream alone
            num_workers=self.workers,
            pin_memory=torch.cuda.is_available(),
        )

    def prepare_data(self) -> None: ...

    def setup(self, stage: str) -> None: ...

    def train_dataloader(self) -> DataLoader:
        return self.loader("train", train=True)

    def val_dataloader(self) -> DataLoader:
        return self.loader("val")

    def test_dataloader(self) -> DataLoader:
        return self.loader("test")
