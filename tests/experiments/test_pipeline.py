"""The pipeline's sweeps, built (never trained) on a tiny fake dataset, with small
networks in place of the real ones. Nothing is downloaded."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.io import write_png

from experiments.kd import run as kd
from experiments.pipeline import run as pipeline
from experiments.pipeline.sweeps import SWEEPS, Sweep
from experiments.utils import runner
from experiments.utils.data import images, splits
from experiments.utils.data.datasets import DATASETS
from experiments.utils.models import teachers
from experiments.utils.models.students import STUDENTS
from experiments.utils.models.teachers import TEACHERS
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.experiment import Experiment, Trial

type Launch = Callable[[], None]
type Build = Callable[[Launch], Iterator[Trial]]

EMBED = {
    "resnet18": 512,
    "vit_ti": 192,
    "resnet50": 2048,
    "resnet34": 512,
    "vit_b16": 768,
    "vit_b16_swag": 768,
    "dinov2_b14": 768,
}


class TinyNet(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.embed, self.fc = nn.Linear(3, dim), nn.Linear(dim, num_classes)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        embed = self.embed(x.mean((2, 3)))
        return {"logits": self.fc(embed), "embed": embed}


def tiny_student(dim: int, num_classes: int, image_size: int) -> nn.Module:
    return TinyNet(dim, num_classes)


class SmallLoader(DataLoader):
    """Small batches, and no worker processes."""

    def __init__(
        self,
        dataset: images.ManifestDataset,
        *,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        generator: torch.Generator,
        num_workers: int,
        pin_memory: bool,
    ):
        super().__init__(
            dataset,
            batch_size=min(batch_size, 16),
            shuffle=shuffle,
            drop_last=drop_last,
            generator=generator,
        )


@pytest.fixture(scope="module")
def image_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tiny-imagenet")
    rng = torch.Generator().manual_seed(0)
    for split, count in (("train", 4), ("test", 1)):
        for label in range(70):  # 18 classes have no ImageNet-1k equivalent
            folder = root / split / f"{label:03d}"
            folder.mkdir(parents=True)
            for i in range(count):
                image = torch.randint(256, (3, 64, 64), generator=rng)
                write_png(image.to(torch.uint8), str(folder / f"{i}.png"))
    return root


@pytest.fixture
def build(image_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Build:
    """Calls a command's main(), and returns the trials it would have run."""
    spec = replace(DATASETS["tiny-imagenet"], root=image_root)
    monkeypatch.setitem(DATASETS, "tiny-imagenet", spec)
    monkeypatch.setattr(splits, "REPO", tmp_path)  # where manifests are written
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(teachers, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(images, "DataLoader", SmallLoader)
    for name in STUDENTS:
        monkeypatch.setitem(STUDENTS, name, partial(tiny_student, EMBED[name]))
    for name in TEACHERS:
        monkeypatch.setitem(TEACHERS, name, partial(TinyNet, EMBED[name], 1000))

    launched: list[Experiment] = []
    monkeypatch.setattr(
        Experiment, "run", lambda experiment: launched.append(experiment)
    )

    def trials(launch: Launch) -> Iterator[Trial]:
        launch()
        return iter(launched.pop())

    return trials


def settings(config: ExperimentConfig) -> ExperimentConfig:
    """What decides a trial's result. Left out, as the two layouts differ in them:
    the name; losses with weight 0, which are never built; and callbacks, which the
    builder ignores (kd/e2.yml lists a DKD ramp that is not applied)."""
    raw = config.model_dump(exclude={"name", "callbacks"})
    raw["losses"] = {
        n: raw["losses"][n] for n, x in config.losses.items() if x.weight > 0
    }
    return ExperimentConfig.model_validate(raw | {"name": "any"})


def first_losses(trial: Trial) -> dict[str, Tensor]:
    """Each loss term, and the total, on the trial's first training batch."""
    context = trial.context
    torch.manual_seed(context.seed)  # the same augmentation for either layout
    batch = next(iter(context.data_module.train_dataloader()))
    total, terms = context.loss_composer(batch, context.execution_graph(batch))
    return terms | {"total": total.detach()}


@pytest.mark.parametrize(
    ("old", "sweep"),
    [
        ("e1", "e1_logit_kd"),
        ("e2", "e2_logit_losses"),
        ("e3", "e3_embedding_kd"),
        ("e4", "e4_teachers"),
    ],
)
def test_sweep_builds_the_same_trials_as_kd(build: Build, old: str, sweep: str) -> None:
    before = build(lambda: kd.main(old))
    after = build(lambda: pipeline.main(["classification", "--sweep", sweep]))

    count = 0
    for a, b in zip(before, after, strict=True):
        count += 1
        x, y = a.context, b.context
        # Models, losses and weights, metrics, optimizer, schedule, budget, recipe
        assert settings(x.config) == settings(y.config)
        assert (x.seed, x.output_dir.name) == (y.seed, y.output_dir.name)
        assert isinstance(x.data_module, images.ImageData)
        assert isinstance(y.data_module, images.ImageData)
        assert vars(x.data_module) == vars(y.data_module)
        # The same nodes with the same initial weights, seeing the same first batch
        old_state = x.execution_graph.state_dict()
        new_state = y.execution_graph.state_dict()
        torch.testing.assert_close(old_state, new_state, rtol=0, atol=0)
        torch.testing.assert_close(first_losses(a), first_losses(b), rtol=0, atol=0)
    assert count == len(next(iter(SWEEPS[sweep].rows.values())))


def test_smoke_sweep_builds_and_covers_every_loss_and_student(
    build: Build,
) -> None:
    losses: set[str] = set()
    students: set[str] = set()
    declared: set[str] = set()
    for trial in build(
        lambda: pipeline.main(["smoke/classification", "--sweep", "smoke"])
    ):
        terms = first_losses(trial)
        assert all(term.isfinite() for term in terms.values())
        losses |= terms.keys() - {"total"}
        students.add(str(trial.context.config.models["student"].params["name"]))
        declared |= trial.context.config.losses.keys()
    assert losses == declared
    assert students == set(STUDENTS)


def test_as_written_is_one_trial_without_unused_models(
    build: Build,
) -> None:
    (trial,) = build(lambda: pipeline.main(["classification"]))
    assert set(trial.context.config.models) == {"student", "teacher"}
    assert set(first_losses(trial)) == {"ce", "kd", "total"}


def test_smoke_file_differs_from_the_full_one_only_in_length() -> None:
    folder = Path(pipeline.__file__).parent
    full, smoke = (
        yaml.safe_load((folder / name).read_text())
        for name in ("classification.yml", "smoke/classification.yml")
    )
    for raw in (full, smoke):
        del raw["name"], raw["training"]["max_epochs"]
        del raw["scheduler"]["params"]["total_steps"]
        del raw["scheduler"]["params"]["warmup_steps"]
    assert smoke == full


CONFIG = """
schema_version: 1
name: tiny
seeds: [0]
models:
  student: {inputs: [inputs.image], outputs: [logits, embed], deploy: true}
  teacher: {inputs: [inputs.image], outputs: [embed], frozen: true}
  projector: {inputs: [student.embed], outputs: [embed]}
losses:
  ce: {inputs: [student.logits, targets.class], params: {weight: 1.0}}
  cos: {inputs: [projector.embed, teacher.embed], params: {weight: 0.0}}
metrics:
  top1: {inputs: [student.logits, targets.class]}
  embed_cos: {inputs: [projector.embed, teacher.embed]}
optimizer: {}
objective: {metric: val/top1, goal: max}
training: {max_steps: 1}
"""


def test_drop_unused_leaves_out_models_that_no_row_needs() -> None:
    config = ExperimentConfig.model_validate(yaml.safe_load(CONFIG))
    for rows in (None, {"ce.weight": [1.0, 0.5]}):
        dropped = pipeline.drop_unused(config, rows)
        assert set(dropped.models) == {"student"}
        assert set(dropped.metrics) == {"top1"}


def test_drop_unused_keeps_everything_one_row_needs() -> None:
    config = ExperimentConfig.model_validate(yaml.safe_load(CONFIG))
    assert pipeline.drop_unused(config, {"cos.weight": [0.0, 1.0]}) == config


def test_drop_unused_keeps_what_a_needed_model_reads() -> None:
    raw = yaml.safe_load(CONFIG)
    raw["models"]["a"] = {"inputs": ["inputs.image"], "outputs": ["x"]}
    raw["models"]["b"] = {"inputs": ["a.x"], "outputs": ["y"]}
    raw["losses"]["on_b"] = {
        "inputs": ["b.y", "targets.class"],
        "params": {"weight": 1.0},
    }
    config = ExperimentConfig.model_validate(raw)
    assert set(pipeline.drop_unused(config).models) == {"student", "a", "b"}


MSE_CONFIG = """
schema_version: 1
name: tiny
seeds: [0]
models:
  student: {inputs: [inputs.image], outputs: [embed], deploy: true}
  teacher:
    {inputs: [inputs.image], outputs: [embed], frozen: true, params: {name: vit_b16}}
losses:
  mse:
    inputs: [student.embed, teacher.embed]
    params: {weight: 1.0, teacher: dinov2_b14}
metrics:
  cos: {inputs: [student.embed, teacher.embed]}
optimizer: {}
objective: {metric: val/cos, goal: max}
training: {max_steps: 1}
"""


def test_mse_must_use_the_statistics_of_its_own_teacher() -> None:
    config = ExperimentConfig.model_validate(yaml.safe_load(MSE_CONFIG))
    with pytest.raises(ValueError, match="mse.teacher is dinov2_b14"):
        pipeline.check_mse_teacher(config)
    with pytest.raises(ValueError, match="trial 1"):
        names = ["dinov2_b14", "vit_b16"]
        pipeline.check_mse_teacher(config, {"teacher.name": names})
    pipeline.check_mse_teacher(config, {"mse.weight": [0.0]})  # off
    pipeline.check_mse_teacher(config, {"mse.teacher": ["vit_b16"]})


def test_command_rejects_a_mismatched_mse_teacher(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {"mse.weight": [1.0], "mse.teacher": ["resnet34"]}
    monkeypatch.setitem(SWEEPS, "mismatch", Sweep(rows))
    with pytest.raises(ValueError, match="mse.teacher is resnet34"):
        build(lambda: pipeline.main(["classification", "--sweep", "mismatch"]))


def test_drop_unused_rejects_an_unknown_address() -> None:
    config = ExperimentConfig.model_validate(yaml.safe_load(CONFIG))
    with pytest.raises(ValueError, match=r"cos\.T"):
        pipeline.drop_unused(config, {"cos.T": [1.0]})
