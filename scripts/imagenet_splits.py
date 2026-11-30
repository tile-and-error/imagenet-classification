"""Tiny ImageNet splits: 10 classes + other.

An 11-way classification task: source classes 000-009 keep labels 0-9, and the
other 190 become label 10 ('other'). This replicates the class imbalance we
expect to see in WSIs.

- train / val: the downloaded train/ folder, split 70/30 within each source class.
- test: the downloaded test/ folder (Tiny ImageNet's official validation set),
  kept for final reporting only.

Writes {train,val,test}.csv (sample_id,path,label; paths relative to ROOT),
class_to_idx.csv and split.csv. An existing split is never overwritten,
because runs may already use it; delete the folder to regenerate.

'other' is 95% of every split. The manifests keep every image; balance is
handled downstream (WeightedRandomSampler or class weights in training,
macro-averaged metrics in evaluation).

Run from anywhere: python scripts/imagenet_splits.py
"""

from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

from lwfm.core.types import Batch

# Tiny ImageNet as downloaded: ROOT/{train,test}/<class 000-199>/<image>.JPEG
ROOT = Path(__file__).resolve().parents[1] / "data/tiny-imagenet"
# Fixed seed, so the same train/val split is drawn on every run and machine
SEED = 5504132
TRAIN_FRACTION = 0.7
# These keep their own labels 0-9; the other 190 class folders become 'other'
KEEP = ["000", "001", "002", "003", "004", "005", "006", "007", "008", "009"]
# {"000": 0, ..., "009": 9, "other": 10}
CLASS_TO_IDX = {c: i for i, c in enumerate(KEEP)} | {"other": len(KEEP)}


# Named after the train fraction and the seed, e.g. splits/tiny-70-30_5504132
def splits_dir(train_fraction: float) -> Path:
    return (
        ROOT / "splits" / f"tiny-{train_fraction * 100:.0f}-"
        f"{(1 - train_fraction) * 100:.0f}_{SEED}"
    )


# One row per image file at ROOT/<split>/<class>/<file>, sorted so the seeded
#   sample sees the same order on every platform
def files(split: str) -> pd.DataFrame:
    paths = sorted(p.relative_to(ROOT) for p in (ROOT / split).glob("*/*"))
    return pd.DataFrame(
        {
            # e.g. "train/003/train-..._12": the path without its extension
            "sample_id": [p.with_suffix("").as_posix() for p in paths],
            "path": [p.as_posix() for p in paths],
            # the class folder the image came from, e.g. "003"
            "source": [p.parent.name for p in paths],
            # 0-9 for kept classes, 10 ('other') for the rest
            "label": [CLASS_TO_IDX.get(p.parent.name, len(KEEP)) for p in paths],
        }
    )


def make_splits() -> dict[str, pd.DataFrame]:
    pool = files("train")
    # 70% of each of the 200 source classes, so 'other' is split evenly too
    sample = pool.groupby("source").sample(frac=TRAIN_FRACTION, random_state=SEED)
    # Masking keeps file order (the sample shuffles rows)
    in_train = pool.index.isin(sample.index)
    return {
        "train": pool.loc[in_train],
        "val": pool.loc[~in_train],
        "test": files("test"),
    }


def write(out_dir: Path, splits: dict[str, pd.DataFrame]) -> None:
    out_dir.mkdir(parents=True)
    for name, df in splits.items():
        df[["sample_id", "path", "label"]].to_csv(out_dir / f"{name}.csv", index=False)

    pd.Series(CLASS_TO_IDX, name="idx").rename_axis("class").to_csv(
        out_dir / "class_to_idx.csv"
    )
    # How the split was made, so every manifest traces back to its seed
    pd.Series(
        {
            "root": ROOT.name,
            "seed": SEED,
            "train_fraction": TRAIN_FRACTION,
            "holdout": "per source class, from train/",
            "test": "test/ (official Tiny ImageNet validation set)",
        }
        | {f"{name}_size": len(df) for name, df in splits.items()},
        name="value",
    ).rename_axis("key").to_csv(out_dir / "split.csv")


# Read back what was written; returns images per label in each split
def check(out_dir: Path, names: list[str]) -> pd.DataFrame:
    written = pd.concat(
        [pd.read_csv(out_dir / f"{n}.csv").assign(split=n) for n in names],
        ignore_index=True,
    )
    # dtype=str stops "000" being read as the number 0
    classes = pd.read_csv(out_dir / "class_to_idx.csv", dtype={"class": str})
    assert dict(zip(classes["class"], classes["idx"], strict=True)) == CLASS_TO_IDX

    assert written["sample_id"].is_unique, "a sample is in two splits"
    assert written["label"].between(0, len(KEEP)).all()
    assert all((ROOT / p).is_file() for p in written["path"])

    # Images per class folder in each split: train holds TRAIN_FRACTION of
    #   each class's train+val images
    n = pd.crosstab(written["path"].str.split("/").str[1], written["split"])
    assert (n["train"] == (n["train"] + n["val"]).mul(TRAIN_FRACTION).round()).all()

    return pd.crosstab(written["label"], written["split"])


# A plain torch Dataset over a manifest, yielding inputs/targets/meta batches
class ManifestDataset(Dataset):
    def __init__(self, root: Path, manifest: Path):
        self.root = root
        self.rows = pd.read_csv(manifest).to_dict("records")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Batch:
        row = self.rows[i]
        # uint8 [3, 64, 64]; RGB mode converts the few greyscale images
        image = decode_image(str(self.root / row["path"]), mode=ImageReadMode.RGB)
        return {
            # floats in [0, 1]; normalisation belongs to the model
            "inputs": {"image": image.float() / 255},
            "targets": {"class": row["label"]},
            "meta": {"sample_id": row["sample_id"]},
        }


def main() -> None:
    out_dir = splits_dir(TRAIN_FRACTION)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; delete it to regenerate")

    splits = make_splits()
    write(out_dir, splits)
    print(check(out_dir, list(splits)))

    # Smoke test: one batch of 8 through the default collate
    loader = DataLoader(ManifestDataset(ROOT, out_dir / "train.csv"), batch_size=8)
    batch = next(iter(loader))
    print(batch["inputs"]["image"].shape, batch["targets"]["class"])


if __name__ == "__main__":
    main()
