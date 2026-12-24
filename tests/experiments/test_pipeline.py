"""The pipeline's sweeps, built on a tiny fake dataset with small networks in place of
the real ones, and one trial run, interrupted and resumed. Nothing is downloaded. The
cluster scripts run with stand-ins for ssh, sbatch and the job's python."""

import json
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from copy import copy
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
from experiments.pipeline.sweeps import (
    BEST_CE,
    BEST_KD,
    BEST_T,
    BEST_WEIGHTED,
    SWEEPS,
    Sweep,
)
from experiments.utils import runner
from experiments.utils.data import images, splits
from experiments.utils.data.datasets import DATASETS
from experiments.utils.models import teachers
from experiments.utils.models.students import STUDENTS
from experiments.utils.models.teachers import TEACHERS
from lwfm.core.config import BenchmarkStep, ExperimentConfig
from lwfm.orchestration.experiment import Experiment, Trial
from lwfm.orchestration.runcontext import RunRecord
from lwfm.training.trainer import seed_everything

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


full_loader = images.ImageData.loader


def small_loader(
    data: images.ImageData, split: str, *, train: bool = False
) -> DataLoader:
    """The loader of a copy with small batches and no workers, so that `data` keeps
    the settings the command gave it."""
    small = copy(data)
    small.batch_size, small.eval_batch_size, small.workers = 16, 16, 0
    return full_loader(small, split, train=train)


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
def runs(image_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Makes the commands use the tiny dataset and networks. Returns the runs folder."""
    spec = replace(DATASETS["tiny-imagenet"], root=image_root)
    monkeypatch.setitem(DATASETS, "tiny-imagenet", spec)
    monkeypatch.setattr(splits, "REPO", tmp_path)  # where manifests are written
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    for module in (runner, teachers):
        monkeypatch.setattr(module, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(images.ImageData, "loader", small_loader)
    for name in STUDENTS:
        monkeypatch.setitem(STUDENTS, name, partial(tiny_student, EMBED[name]))
    for name in TEACHERS:
        monkeypatch.setitem(TEACHERS, name, partial(TinyNet, EMBED[name], 1000))
    return tmp_path / "runs"


@pytest.fixture
def build(runs: Path, monkeypatch: pytest.MonkeyPatch) -> Build:
    """Calls a command's main(), and returns the trials it would have run."""
    launched: list[Experiment] = []
    monkeypatch.setattr(
        Experiment, "run", lambda experiment: launched.append(experiment)
    )

    def trials(launch: Launch) -> Iterator[Trial]:
        launch()
        return iter(launched.pop())

    return trials


def settings(config: ExperimentConfig) -> ExperimentConfig:
    """What decides a trial's result. Leaves out what differs between the two layouts,
    namely the name, losses with weight 0 (never built), callbacks (ignored by the
    builder) and the recipe (which the test compares itself)."""
    raw = config.model_dump(exclude={"name", "callbacks", "recipe"})
    raw["losses"] = {
        n: raw["losses"][n] for n, x in config.losses.items() if x.weight > 0
    }
    return ExperimentConfig.model_validate(raw | {"name": "any"})


def first_losses(trial: Trial) -> dict[str, Tensor]:
    """Each loss term, and the total, on the trial's first training batch."""
    context = trial.context
    seed_everything(context.seed)  # the same order and augmentation for either layout
    batch = next(iter(context.data_module.train_dataloader()))
    total, terms = context.loss_composer(batch, context.execution_graph(batch))
    return terms | {"total": total.detach()}


# experiments/kd has E1's best settings written into E3 and E4. The comparison sets them
# to the pipeline's, so that it still holds once E1 has run and BEST_* change
BEST_ROWS = {
    "e1": {},
    "e3": {
        "ce.weight": [1.0, 1.0, BEST_CE, 0.0],
        "kd.weight": [0.0, 0.0, BEST_KD, 0.0],
        "kd.T": [BEST_T] * 4,
        "kd.class_weighted": [BEST_WEIGHTED] * 4,
    },
    "e4": {
        "ce.weight": [BEST_CE] * len(TEACHERS),
        "kd.weight": [BEST_KD] * len(TEACHERS),
        "kd.T": [BEST_T] * len(TEACHERS),
        "kd.class_weighted": [BEST_WEIGHTED] * len(TEACHERS),
    },
}


# Not E2, as the pipeline's follows the DKD and DIST papers and varies the teacher,
# while experiments/kd keeps its original settings. E2 has its own tests below
@pytest.mark.parametrize(
    ("old", "sweep"),
    [
        ("e1", "e1_logit_kd"),
        ("e3", "e3_embedding_kd"),
        ("e4", "e4_teachers"),
    ],
)
def test_sweep_builds_the_same_trials_as_kd(
    build: Build, monkeypatch: pytest.MonkeyPatch, old: str, sweep: str
) -> None:
    monkeypatch.setitem(kd.ROWS, old, {**kd.ROWS[old], **BEST_ROWS[old]})
    before = build(lambda: kd.main(old))
    after = build(lambda: pipeline.main(["classification", "--sweep", sweep]))

    count = 0
    for a, b in zip(before, after, strict=True):
        count += 1
        x, y = a.context, b.context
        # Models, losses and weights, metrics, optimizer, schedule, budget
        assert settings(x.config) == settings(y.config)
        # The one intended difference is that the pipeline then measures the student's
        # cost
        *recipe, benchmark = y.config.recipe
        assert recipe == x.config.recipe
        assert isinstance(benchmark, BenchmarkStep)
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


E2_LOSSES = [
    {
        "ce": {"weight": BEST_CE},
        "kd": {"weight": BEST_KD, "T": BEST_T, "class_weighted": BEST_WEIGHTED},
    },
    *[
        {
            "ce": {"weight": 1.0},
            "dkd": {
                "weight": 1.0,
                "alpha": 1.0,
                "beta": beta,
                "T": 1.0,
                "class_weighted": BEST_WEIGHTED,  # as for KD
            },
        }
        for beta in (0.5, 1.0, 2.0)
    ],
    {
        "ce": {"weight": 1.0},
        "dist": {"weight": 2.0, "beta": 1.0, "gamma": 1.0, "T": 1.0},
    },
]


def test_e2_compares_each_logit_loss_under_a_cnn_and_a_vit_teacher(
    build: Build,
) -> None:
    expected = [(t, losses) for t in ("resnet50", "vit_b16") for losses in E2_LOSSES]
    trials = build(
        lambda: pipeline.main(["classification", "--sweep", "e2_logit_losses"])
    )
    for trial, (teacher, losses) in zip(trials, expected, strict=True):
        config = trial.context.config
        assert set(config.models) == {"student", "teacher"}
        assert config.models["teacher"].params["name"] == teacher
        on = {name: x.params for name, x in config.losses.items() if x.weight > 0}
        assert on == losses
        terms = first_losses(trial)
        assert terms.keys() == losses.keys() | {"total"}
        assert all(term.isfinite() for term in terms.values())


def test_kd_e2_still_builds_with_the_shared_factories(build: Build) -> None:
    # Its YAML sets neither dkd.T nor dkd.class_weighted
    trials = [first_losses(trial).keys() for trial in build(lambda: kd.main("e2"))]
    on = [{"ce", "kd"}, {"ce", "dkd"}, {"ce", "dkd"}, {"ce", "dist"}]
    assert trials == [names | {"total"} for names in on]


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


def test_tasks_are_yml_and_yaml_files(tmp_path: Path) -> None:
    (tmp_path / "smoke").mkdir()
    for name in ("a.yml", "smoke/b.yaml", "notes.md"):
        (tmp_path / name).touch()
    # A copy of run.py lists the files beside it
    script: str = str(shutil.copy(pipeline.__file__, tmp_path))
    assert runpy.run_path(script)["TASKS"] == {
        "a": tmp_path / "a.yml",
        "smoke/b": tmp_path / "smoke/b.yaml",
    }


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


STUDENT_ROWS = {
    "student.name": list(STUDENTS),
    "projector.in_dim": [EMBED[name] for name in STUDENTS],
    "probe.in_features": [EMBED[name] for name in STUDENTS],
}


def test_kd_only_sweep_over_students_may_set_unused_models(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SWEEPS, "students", Sweep(STUDENT_ROWS))
    seen: list[str] = []
    for trial in build(
        lambda: pipeline.main(["classification", "--sweep", "students"])
    ):
        config = trial.context.config
        assert set(config.models) == {"student", "teacher"}
        name = str(config.models["student"].params["name"])
        shapes = trial.context.execution_graph.preflight_output_shapes
        assert shapes is not None
        assert shapes["student.embed"][-1] == EMBED[name]
        terms = first_losses(trial)
        assert set(terms) == {"ce", "kd", "total"}
        assert all(term.isfinite() for term in terms.values())
        seen.append(name)
    assert seen == list(STUDENTS)


@pytest.mark.parametrize("address", ["projector.in_dims", "projecter.in_dim"])
def test_command_rejects_a_mistyped_address_of_an_unused_model(
    build: Build, monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    monkeypatch.setitem(SWEEPS, "typo", Sweep(STUDENT_ROWS | {address: [512, 192]}))
    with pytest.raises(ValueError, match=f"no hyperparameter at address {address}"):
        build(lambda: pipeline.main(["classification", "--sweep", "typo"]))


@pytest.mark.parametrize(
    ("rows", "address"),
    [
        ({"kd.T": [4.0, 4.0], "projector.out_dim": [2048, 768]}, "projector.out_dim"),
        (
            {
                "ce.weight": [1.0] * 2,
                "kd.weight": [0.0] * 2,
                "teacher.name": ["resnet50", "resnet34"],
            },
            "teacher.name",
        ),
        ({"projector.out_dim": [2048, 768]}, "projector.out_dim"),  # nothing left
    ],
)
def test_command_rejects_rows_that_differ_only_in_unused_models(
    build: Build,
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, list[float | str]],
    address: str,
) -> None:
    monkeypatch.setitem(SWEEPS, "copies", Sweep(rows))
    with pytest.raises(ValueError, match=rf"rows 0 and 1 differ only in \['{address}"):
        build(lambda: pipeline.main(["classification", "--sweep", "copies"]))


# --- running and resuming a trial -----------------------------------------------


ROW = {"ce.weight": [0.7], "kd.weight": [0.3], "kd.T": [2.0]}  # none as in the YAML
ONE_ROW = ["smoke/classification", "--sweep", "one"]
COSTS = {"benchmark/params_m", "benchmark/size_mb", "benchmark/gflops"}  # not timings


def only_trial(runs: Path) -> Path:
    (trial_dir,) = (runs / "smoke_classification_one").glob("*/t000_s0")
    return trial_dir


def summary(trial_dir: Path) -> dict[str, float]:
    return json.loads((trial_dir / "summary.json").read_text())


def test_an_interrupted_trial_resumes_as_if_it_never_stopped(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SWEEPS, "one", Sweep(ROW))
    pipeline.main(ONE_ROW)
    unbroken = only_trial(runs)
    assert summary(unbroken).keys() >= {*COSTS, "benchmark/latency_ms_median"}

    # Ctrl-C part-way through the only epoch, of nine batches
    train_step = TinyNet.forward
    seen = 0

    def interrupted_step(net: TinyNet, x: Tensor) -> dict[str, Tensor]:
        nonlocal seen
        seen += net.training and torch.is_grad_enabled()
        if seen == 4:
            raise KeyboardInterrupt
        return train_step(net, x)

    monkeypatch.setattr(runner, "RUNS", tmp_path / "interrupted")
    with monkeypatch.context() as patch:
        patch.setattr(TinyNet, "forward", interrupted_step)
        with pytest.raises(KeyboardInterrupt):
            pipeline.main(ONE_ROW)
    stopped = only_trial(tmp_path / "interrupted")
    assert RunRecord.load(stopped).completed_stages == []
    last = torch.load(stopped / "checkpoints/fit/student/last.pt")
    assert 0 < last["global_step"] < 9
    # An earlier start time, as the resumed trial may begin within the same second
    earlier = stopped.parent.rename(stopped.parents[1] / "2000-01-01_00-00-00")
    pipeline.main(["--resume", f"{earlier.parent.name}/{earlier.name}/t000_s0"])

    shutil.move(earlier, tmp_path / "moved")
    resumed = only_trial(tmp_path / "interrupted")
    before, after = RunRecord.load(unbroken), RunRecord.load(resumed)
    assert after.resumed_from == earlier / "t000_s0"
    assert after.completed_stages == ["fit", "evaluate", "benchmark"]
    assert (after.config, after.seed) == (before.config, before.seed)
    # The same split and batches, so the same weights and scores
    weights = "checkpoints/fit/student/last_weights.pt"
    torch.testing.assert_close(
        torch.load(resumed / weights), torch.load(unbroken / weights), rtol=0, atol=0
    )
    scores = {name for name in summary(unbroken) if name.startswith("eval/")}
    assert len(scores) > 0
    for name in scores | COSTS:
        assert summary(resumed)[name] == summary(unbroken)[name]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "give a task"),
        (["clasification", "--sweep", "smoke"], "invalid choice: 'clasification'"),
        (["smoke/classification.yml"], "invalid choice"),
        (["classification", "--sweep", "e1"], "invalid choice: 'e1'"),
        (["classification", "--sweep"], "expected one argument"),
        (["classification", "e2", "--sweep", "smoke"], "unrecognized arguments: e2"),
        (["classification", "--resume", "a/b/t000_s0"], "takes no task or sweep"),
        (["--sweep", "smoke", "--resume", "a/b/t000_s0"], "takes no task or sweep"),
    ],
)
def test_parse_args_rejects_bad_arguments(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as stopped:
        pipeline.parse_args(argv)
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


# --- cluster scripts ------------------------------------------------------------


SCRIPTS = Path(pipeline.__file__).parent


def submit(home: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    """Runs submit.sh with a "cluster" under `home`. ssh, sbatch and the job's python
    write what they were given to host, options and command there.

    Each call takes seconds, as the script's argument check imports torch, so test the
    arguments themselves on parse_args."""
    repo, fakes = home / "imagenet-classification", home / "bin"
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/activate").touch()
    (repo / "experiments").symlink_to(SCRIPTS.parent)
    fakes.mkdir()
    for name, body in {
        "uv": f'shift 2; exec "{sys.executable}" "$@"',  # uv run python ...
        "ssh": 'echo "$@" > ~/host; exec bash -s',  # the "remote" shell, here
        # Options go to a file; the script is run with its arguments, as a job would
        "sbatch": """while [[ $1 == --* ]]; do echo "$1" >> ~/options; shift; done
            exec bash "$@" 2> /dev/null""",
        "python": "[[ $1 == -c ]] || printf '%s\\n' \"$@\" > ~/command",
    }.items():
        (fakes / name).write_text(f"#!/bin/bash\n{body}\n")
        (fakes / name).chmod(0o755)
    return subprocess.run(
        ["bash", SCRIPTS / "submit.sh", *args],
        env={"HOME": str(home), "PATH": f"{fakes}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("args", "job"),
    [
        (
            ["smoke/classification", "--sweep", "smoke"],
            "pipeline-smoke-classification-sweep-smoke",
        ),
        (
            ["--resume", "it's; $(a) b/2026-01-01_00-00-00/t000_s0"],
            "pipeline-resume-it-s-a-b-2026-01-01_00-00-00-t000_s0",
        ),
    ],
)
def test_submit_queues_run_py_with_its_arguments(
    tmp_path: Path, args: list[str], job: str
) -> None:
    runs = tmp_path / "imagenet-classification-runs"
    if args[0] == "--resume":
        (runs / args[1]).mkdir(parents=True)
        (runs / args[1] / "experiment.json").touch()

    result = submit(tmp_path, args)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "host").read_text() == "kudu bash -ls\n"
    assert (runs / "logs").is_dir()
    assert (tmp_path / "options").read_text().splitlines() == [
        f"--job-name={job}",
        f"--output={runs}/logs/%x_%j.out",
        f"--error={runs}/logs/%x_%j.err",
    ]
    command = ["-u", "-m", "experiments.pipeline.run", *args]
    assert (tmp_path / "command").read_text().splitlines() == command


def test_submit_stops_at_bad_arguments(tmp_path: Path) -> None:
    result = submit(tmp_path, ["classification", "--sweep", "e1"])
    assert result.returncode != 0
    assert "invalid choice: 'e1'" in result.stderr
    assert not (tmp_path / "host").exists()  # never reached the cluster


def test_submit_help_queues_nothing(tmp_path: Path) -> None:
    result = submit(tmp_path, ["-h"])
    assert result.returncode == 0
    assert "--resume" in result.stdout
    assert not (tmp_path / "host").exists()


def test_submit_does_not_queue_a_missing_trial(tmp_path: Path) -> None:
    result = submit(tmp_path, ["--resume", "a/b/t000_s0"])
    assert result.returncode != 0
    assert "no trial to resume" in result.stderr
    assert not (tmp_path / "options").exists()
