"""Train/val/test splits, written once as CSV manifests."""

import csv
import random
from collections.abc import Sequence
from pathlib import Path

from experiments.utils.data.datasets import DATASETS
from experiments.utils.paths import REPO


def split_folder(dataset: str, split: str) -> Path:
    # In the repo, not DATA, which may be shared or read-only
    return REPO / "data" / dataset / "splits" / split


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def make_split(
    dataset: str,
    *,
    keep: Sequence[str] | None = None,
    num_other: int | None = None,
    train_fraction: float = 0.9,
    seed: int = 5504132,
) -> str:
    """Writes the split's manifests unless they exist, and returns its name. `keep`
    folders get labels 0..k-1 and `num_other` more (None: all the rest) share one
    "other" label; keep=None gives every folder its own label. val is held out per
    folder from train/, and test/ is used as given."""
    spec = DATASETS[dataset]
    rng = random.Random(seed)
    folders = sorted(d.name for d in (spec.root / "train").iterdir() if d.is_dir())
    named = folders if keep is None else list(keep)
    other = [f for f in folders if f not in named]
    if num_other is not None:  # only those with a teacher logit to merge
        matched = [f for f in other if spec.imagenet_index(f) is not None]
        other = sorted(random.Random(seed).sample(matched, num_other))
    tag = "all" if len(other) == 0 else f"{len(named)}+{len(other)}other"
    percent = round(100 * train_fraction)
    name = f"{dataset}-{tag}-{percent}-{100 - percent}_{seed}"
    out = split_folder(dataset, name)
    if out.exists():  # the name fixes every setting, so it is the same split
        return name

    label = {f: i for i, f in enumerate(named)} | {f: len(named) for f in other}
    files: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    for folder in [*named, *other]:
        images = sorted((spec.root / "train" / folder).iterdir())
        rng.shuffle(images)
        cut = round(train_fraction * len(images))
        test = (spec.root / "test" / folder).iterdir()
        for split, paths in (
            ("train", images[:cut]),
            ("val", images[cut:]),
            ("test", test),
        ):
            files[split] += [(path, label[folder]) for path in sorted(paths)]

    out.mkdir(parents=True)
    for split, rows in files.items():
        with (out / f"{split}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "path", "label"])
            for path, y in rows:
                relative = path.relative_to(spec.root)
                sample_id = relative.with_suffix("").as_posix()
                writer.writerow([sample_id, relative.as_posix(), y])
    classes = [*named, "other"] if len(other) > 0 else named
    with (out / "class_to_idx.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [("class", "idx"), *((c, i) for i, c in enumerate(classes))]
        )
    return name
