"""Shared helpers for the experiment tests. Not named conftest.py, as the unit tests
import theirs by that name."""

import json
from pathlib import Path

import torch
import yaml
from torchvision.io import write_png

from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.runcontext import RunRecord
from lwfm.results.events import RunEvent, RunStatus
from lwfm.results.sinks import LocalFileSink

EMBED = {
    "resnet18": 512,
    "vit_ti": 192,
    "resnet50": 2048,
    "resnet34": 512,
    "vit_b16": 768,
    "vit_b16_swag": 768,
    "dinov2_b14": 768,
}


def write_images(root: Path, *, classes: int, train: int, test: int) -> None:
    """Random 64x64 images in root/<split>/<class>/, `train` and `test` per class."""
    generator = torch.Generator().manual_seed(0)
    for split, count in (("train", train), ("test", test)):
        for label in range(classes):
            folder = root / split / f"{label:03d}"
            folder.mkdir(parents=True)
            for i in range(count):
                image = torch.randint(256, (3, 64, 64), generator=generator)
                write_png(image.to(torch.uint8), str(folder / f"{i}.png"))


TRIAL_CONFIG = """
schema_version: 1
name: e1
seeds: [0, 1]
models:
  student:
    inputs: [inputs.image]
    outputs: [logits]
    deploy: true
    params: {name: resnet18, widths: [8, 16]}
losses:
  kd: {inputs: [student.logits, targets.class], params: {weight: 0.5, T: 4.0}}
metrics:
  top1: {inputs: [student.logits, targets.class]}
optimizer: {params: {lr: 0.1}}
objective: {metric: val/top1, goal: max}
training: {max_epochs: 2}
recipe:
  - fit: {train_split: train, val_split: val}
"""


def write_trial(
    run_dir: Path,
    top1: list[float],
    *,
    name: str = "e1",
    seed: int = 0,
    weight: float = 0.5,
    cost: dict[str, float] | None = None,
    status: RunStatus = "completed",
    first_epoch: int = 0,
    resumed_from: Path | None = None,
    max_steps: int | None = None,
    measured_on: str | None = None,
    gpu: str | None = None,
) -> None:
    """A run folder as a real trial leaves it, with one validation per epoch. Without
    `measured_on`, its costs are of an unknown device."""
    raw = yaml.safe_load(TRIAL_CONFIG)
    raw["name"], raw["training"]["max_steps"] = name, max_steps
    raw["losses"]["kd"]["params"]["weight"] = weight
    record = RunRecord(
        run_id=1,
        config=ExperimentConfig.model_validate(raw),
        seed=seed,
        completed_stages=["fit"],
        resumed_from=resumed_from,
    )
    sink = LocalFileSink(run_dir)
    (run_dir / "experiment.json").write_text(record.model_dump_json())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["environment"] |= {"cuda_device": gpu, "platform": "Linux"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    start = 10 * first_epoch
    sink.write(RunEvent("message", "trainer/settings", {}, step=start))
    for epoch, value in enumerate(top1, first_epoch + 1):
        sink.write(RunEvent("scalar", "train/loss/total", 1 / epoch, step=10 * epoch))
        sink.write(RunEvent("scalar", "train/epoch_seconds", 1.0, step=10 * epoch))
        sink.write(RunEvent("scalar", "eval/val/top1", value, step=10 * epoch))
    if measured_on is not None:
        sink.write(RunEvent("message", "benchmark/measured_on", measured_on))
    for metric, value in (cost or {}).items():
        sink.write(RunEvent("scalar", f"benchmark/{metric}", value))
    sink.write(RunEvent("status", "experiment/status", status))
    sink.close()
