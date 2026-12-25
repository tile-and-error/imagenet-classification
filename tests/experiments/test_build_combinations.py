"""The pipeline's students, teachers and losses, one loss at a time on one batch of
random images. Checks that each builds, gives a finite loss, and trains only what it
should.

Pairs differ in their output sizes, so one logit loss (kd) and one embedding loss (mse,
which also needs the teacher's statistics) run on every pair. The other losses read the
same outputs, so they run with one teacher per student (TEACHER_OF).

The networks are the real architectures with random weights, so nothing is downloaded.
DINOv2's code is on torch.hub too, so HubDinoV2 stands in for it, and its own code and
output sizes are not checked here."""

import itertools
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
import torch
from helpers import EMBED
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.models import WeightsEnum, resnet34, resnet50, vit_b_16

from experiments.pipeline import run as pipeline
from experiments.utils import runner
from experiments.utils.data.datasets import DATASETS
from experiments.utils.data.images import ImageData
from experiments.utils.models import teachers
from experiments.utils.models.students import STUDENTS
from experiments.utils.models.teachers import TEACHERS
from lwfm.core.types import Batch
from lwfm.orchestration.experiment import Experiment, Trial

type Settings = dict[str, float | int | str | bool]
type Build = Callable[[Settings], Trial]

PAIRS = [(student, teacher) for student in STUDENTS for teacher in TEACHERS]
TEACHER_OF = {"resnet18": "resnet50", "vit_ti": "vit_b16"}
LOSSES = ("ce", "kd", "dkd", "dist", "cos", "mse", "probe_ce")
IMAGE_SIZE = 32  # the students' 64 px variants, at a quarter of the cost
LABELS = [0, 1, 2, 3, 3]  # 3 is "other", made of two classes


class RandomImages(ImageData):
    """One batch of random images, the same for every split."""

    def __init__(self) -> None:
        self.spec = replace(DATASETS["tiny-imagenet"], image_size=IMAGE_SIZE)
        self.name = "random"
        self.classes = ["000", "001", "002", "other"]
        self.num_classes, self.has_other = len(self.classes), True
        self.rows = {
            "train": [
                {"path": f"train/{i:03d}/0.png", "label": str(label)}
                for i, label in enumerate(LABELS)
            ]
        }
        shape = (len(LABELS), 3, IMAGE_SIZE, IMAGE_SIZE)
        images = torch.rand(shape, generator=torch.Generator().manual_seed(0))
        self.samples: list[Batch] = [
            {"inputs": {"image": image}, "targets": {"class": label}}
            for image, label in zip(images, LABELS, strict=True)
        ]

    def loader(self, split: str, *, train: bool = False) -> DataLoader:
        return DataLoader(self.samples, batch_size=len(LABELS))  # pyright: ignore[reportArgumentType]


class DinoV2Tokens(nn.Module):
    """768-wide tokens for 14 px patches."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 768, kernel_size=14, stride=14)

    def get_intermediate_layers(
        self, x: Tensor, n: int, *, return_class_token: bool
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        assert return_class_token
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        return ((tokens, tokens.mean(1)),) * n


class HubDinoV2(nn.Module):
    """The interface of the hub's dinov2_vitb14_lc, whose head reads the last four class
    tokens and the mean patch token."""

    layers = 4

    def __init__(self) -> None:
        super().__init__()
        self.backbone = DinoV2Tokens()
        self.linear_head = nn.Linear((self.layers + 1) * 768, 1000)


class Remembered(nn.Module):
    """Runs a teacher once on the one batch there is. A call that records gradients is
    never remembered, so a teacher that is not frozen still shows."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.seen: tuple[Tensor, dict[str, Tensor]] | None = None

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        if torch.is_grad_enabled():
            return self.net(x)
        if self.seen is None or not torch.equal(self.seen[0], x):
            self.seen = x, self.net(x)
        return self.seen[1]


def random_resnet(build: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
    return lambda *, weights: build(num_classes=len(weights.meta["categories"]))


def random_vit(*, weights: WeightsEnum) -> nn.Module:
    size, _ = weights.meta["min_size"]  # the size these weights are for
    return vit_b_16(image_size=size, num_classes=len(weights.meta["categories"]))


@pytest.fixture(scope="module")
def build(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Build:
    """Builds the pipeline's own YAML with some values replaced, as run.py does."""
    patch = pytest.MonkeyPatch()  # the monkeypatch fixture is per test, not per module
    request.addfinalizer(patch.undo)
    launched: list[Experiment] = []
    folder, count = tmp_path_factory.mktemp("runs"), itertools.count()
    data = RandomImages()
    config = runner.load_config(Path(pipeline.__file__).parent / "classification.yml")

    def one_trial(values: Settings) -> Trial:
        # A folder each, as they are named by the second and some builds take less
        patch.setattr(runner, "RUNS", folder / str(next(count)))
        changed = config.with_values(values)
        pipeline.check_mse_teacher(changed)
        runner.run_config(pipeline.drop_unused(changed), data)
        (trial,) = launched.pop()
        return trial

    patch.setattr(teachers, "pick_device", lambda: torch.device("cpu"))
    patch.setattr(teachers, "resnet50", random_resnet(resnet50))
    patch.setattr(teachers, "resnet34", random_resnet(resnet34))
    patch.setattr(teachers, "vit_b_16", random_vit)
    patch.setattr(torch.hub, "load", lambda repo, model: HubDinoV2())
    for name, load in list(TEACHERS.items()):
        patch.setitem(TEACHERS, name, cache(lambda load=load: Remembered(load())))
    patch.setattr(Experiment, "run", lambda trials: launched.append(trials))
    return one_trial


def settings(student: str, teacher: str, loss: str) -> Settings:
    """`loss` alone, with the names and embed sizes that must agree set together."""
    return {f"{name}.weight": float(name == loss) for name in LOSSES} | {
        "student.name": student,
        "teacher.name": teacher,
        "mse.teacher": teacher,
        "projector.in_dim": EMBED[student],
        "projector.out_dim": EMBED[teacher],
        "probe.in_features": EMBED[student],
    }


def backward(trial: Trial) -> dict[str, Tensor]:
    """The gradients of one training step, by parameter, with none for unused ones."""
    context = trial.context
    graph = context.execution_graph.train()
    batch = next(iter(context.data_module.train_dataloader()))
    total, _ = context.loss_composer(batch, graph(batch))
    assert total.isfinite()
    total.backward()
    gradients = {n: p.grad for n, p in graph.named_parameters() if p.grad is not None}
    assert all(gradient.isfinite().all() for gradient in gradients.values())
    return gradients


def trained(trial: Trial) -> set[str]:
    """The parameters that a training step would change."""
    # torchvision starts a ViT's head at zero, which hides the rest from the first step
    for name, parameter in trial.context.execution_graph.named_parameters():
        if is_head(name) and parameter.count_nonzero() == 0:
            nn.init.normal_(parameter, std=0.02)
    return {name for name, g in backward(trial).items() if g.count_nonzero() > 0}


def parameters(trial: Trial, *nodes: str) -> set[str]:
    graph = trial.context.execution_graph
    names = {name for name, _ in graph.named_parameters()}
    return {name for name in names if name.split(".")[1] in nodes}


def is_head(name: str) -> bool:
    return name.startswith("nodes.student.") and (".fc." in name or ".heads." in name)


def check_sizes(trial: Trial, student: str, teacher: str) -> None:
    shapes = trial.context.execution_graph.preflight_output_shapes
    assert shapes is not None
    n, k = len(LABELS), 4
    assert shapes["student.logits"] == shapes["teacher.logits"] == (n, k)
    assert shapes["student.embed"] == (n, EMBED[student])
    assert shapes["teacher.embed"] == (n, EMBED[teacher])


@pytest.mark.parametrize(
    ("student", "teacher", "loss", "options"),
    [
        *[(student, teacher, "kd", {}) for student, teacher in PAIRS],
        *[
            (student, teacher, loss, options)
            for student, teacher in TEACHER_OF.items()
            for loss, options in (
                ("kd", {"kd.class_weighted": True}),
                ("dkd", {}),
                ("dkd", {"dkd.class_weighted": True}),
                ("dist", {}),
            )
        ],
    ],
)
def test_logit_losses_train_the_whole_student(
    build: Build, student: str, teacher: str, loss: str, options: Settings
) -> None:
    trial = build(settings(student, teacher, loss) | options)
    check_sizes(trial, student, teacher)
    assert trained(trial) == parameters(trial, "student")


@pytest.mark.parametrize(
    ("student", "teacher", "loss"),
    [
        *[(student, teacher, "mse") for student, teacher in PAIRS],
        *[(student, teacher, "cos") for student, teacher in TEACHER_OF.items()],
    ],
)
def test_embedding_losses_train_the_projector_and_all_but_the_students_head(
    build: Build, student: str, teacher: str, loss: str
) -> None:
    trial = build(settings(student, teacher, loss))
    check_sizes(trial, student, teacher)
    names = parameters(trial, "student", "projector")
    head = {name for name in names if is_head(name)}
    assert len(head) == 2  # weight and bias
    assert trained(trial) == names - head


@pytest.mark.parametrize("student", STUDENTS)
def test_ce_trains_the_student_without_a_teacher(build: Build, student: str) -> None:
    trial = build(settings(student, "resnet50", "ce"))
    assert set(trial.context.config.models) == {"student"}
    assert trained(trial) == parameters(trial, "student")


@pytest.mark.parametrize("student", STUDENTS)
def test_probe_loss_trains_only_the_probe(build: Build, student: str) -> None:
    trial = build(settings(student, "resnet50", "probe_ce"))
    assert trained(trial) == parameters(trial, "probe")


@pytest.mark.parametrize("student", STUDENTS)
def test_first_dist_gradient_is_not_huge(build: Build, student: str) -> None:
    # vit_ti's head starts at zero, so it predicts every class equally, and DIST divides
    # by the spread of those predictions
    gradients = backward(build(settings(student, TEACHER_OF[student], "dist")))
    assert nn.utils.get_total_norm(gradients.values()) < 1e3


def test_every_loss_and_student_is_covered() -> None:
    config = runner.load_config(Path(pipeline.__file__).parent / "classification.yml")
    assert set(config.losses) == set(LOSSES)
    assert set(TEACHER_OF) == set(STUDENTS)
