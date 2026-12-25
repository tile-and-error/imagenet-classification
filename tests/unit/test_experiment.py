import json
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError
from torch import nn
from torchmetrics.classification import MulticlassAccuracy

from experiments.datamodule.fakeclassification import FakeClassificationDataModule
from lwfm.core.config import ExperimentConfig, default_recipe
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Experiment
from lwfm.orchestration.hyperparameters import HyperParameters
from lwfm.training.trainer import JsonValue
from lwfm.util.hyperparameters import grid

from conftest import EXPERIMENT_YAML, K, YamlValue

# The default recipe, without its slow search for the best batch size
*_BEFORE_BENCHMARK, _BENCHMARK = [step.model_dump() for step in default_recipe()]
QUICK_RECIPE: YamlValue = [
    *_BEFORE_BENCHMARK,
    {"benchmark": _BENCHMARK["benchmark"] | {"batch_sizes": []}},
]


def config(**sections: YamlValue) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(EXPERIMENT_YAML) | sections)


class FailingLoss(nn.Module):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raise self.error


class Factories:
    """The tiny experiment's factories; `calls` records each call's params."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.error: BaseException | None = None  # raised by the losses, if set
        self.calls: list[tuple[str, dict[str, float]]] = []

    def student(self, *, hidden: int) -> nn.Module:
        self.calls.append(("student", {"hidden": hidden}))
        return nn.Sequential(
            nn.Flatten(), nn.Linear(12, hidden), nn.ReLU(), nn.Linear(hidden, K)
        )

    def loss(self, name: str) -> nn.Module:
        self.calls.append((name, {}))
        return FailingLoss(self.error) if self.error else nn.CrossEntropyLoss()

    def sgd(self, parameters: Iterable[nn.Parameter], *, lr: float) -> torch.optim.SGD:
        self.calls.append(("optimizer", {"lr": lr}))
        return torch.optim.SGD(parameters, lr=lr)

    def build(
        self,
        experiment: ExperimentConfig,
        rows: HyperParameters | None = None,
        manifest: Mapping[str, JsonValue] | None = None,
    ) -> Experiment:
        return ExperimentBuilder.build(
            experiment,
            rows,
            data_module=FakeClassificationDataModule(
                seed=0,
                num_classes=K,
                num_train=8,
                num_val=4,
                image_size=(2, 2),
                batch_size=4,
            ),
            model_factories={"student": self.student},
            loss_factories={
                name: partial(self.loss, name) for name in experiment.losses
            },
            metric_factories={"top1": lambda: MulticlassAccuracy(K, average="micro")},
            optimizer_factory=self.sgd,
            scheduler_factory=torch.optim.lr_scheduler.CosineAnnealingLR,
            sinks=["local"],
            output_root=self.output_root,
            manifest=manifest,
        )

    def made(self, name: str) -> list[dict[str, float]]:
        return [params for factory, params in self.calls if factory == name]


@pytest.fixture
def factories(tmp_path: Path) -> Factories:
    return Factories(tmp_path)


def status(output_dir: Path) -> str:
    return json.loads((output_dir / "status.json").read_text())["status"]


def test_each_trial_runs_with_its_own_row(factories: Factories) -> None:
    rows = HyperParameters(
        grid({"optimizer.lr": [0.1, 0.01], "student.hidden": [2, 8]})
    )

    factories.build(config(recipe=QUICK_RECIPE), rows).run()

    assert factories.made("student") == [{"hidden": r["student.hidden"]} for r in rows]
    assert factories.made("optimizer") == [{"lr": r["optimizer.lr"]} for r in rows]


def test_every_seed_runs_every_row(factories: Factories) -> None:
    experiment = factories.build(
        config(seeds=[1, 2]), HyperParameters({"student.hidden": [2, 8]})
    )

    output_dirs = []
    for trial in experiment:
        with trial:
            output_dirs.append(trial.context.output_dir.name)

    assert output_dirs == ["t000_s1", "t000_s2", "t001_s1", "t001_s2"]


def test_without_rows_the_config_runs_as_written(factories: Factories) -> None:
    experiment = factories.build(config())

    with next(experiment) as trial:
        assert trial.context.config == config()
    assert next(experiment, None) is None


def test_manifest_fields_are_recorded_for_every_trial(factories: Factories) -> None:
    fields: dict[str, JsonValue] = {"git_commit": None, "data": {"batch_size": 4}}
    rows = HyperParameters({"student.hidden": [2, 8]})

    for trial in factories.build(config(), rows, fields):
        with trial:
            path = trial.context.output_dir / "manifest.json"
            manifest = json.loads(path.read_text())
        assert manifest.pop("environment").keys() >= {"torch", "cuda_device"}
        assert manifest == fields


def test_trials_are_built_lazily(factories: Factories) -> None:
    experiment = factories.build(config(), HyperParameters({"student.hidden": [2, 8]}))
    assert factories.made("student") == []

    with next(experiment):
        assert factories.made("student") == [{"hidden": 2}]


def test_combinations_may_not_use_test(factories: Factories) -> None:
    recipe: YamlValue = [
        {"fit": {}},
        {"evaluate": {"weights": "fit.last", "split": "test"}},
    ]
    rows = HyperParameters({"optimizer.lr": [0.1]})

    with pytest.raises(ValueError, match="test"):
        factories.build(config(recipe=recipe), rows)


def test_an_empty_table_raises(factories: Factories) -> None:
    with pytest.raises(ValueError, match="no rows"):
        factories.build(config(), HyperParameters({}))


def test_run_completes_and_closes_every_trial(factories: Factories) -> None:
    scheduler: YamlValue = {"interval": "step", "params": {"T_max": 1}}
    rows = HyperParameters({"optimizer.lr": [0.1, 0.01]})
    experiment = factories.build(config(scheduler=scheduler, recipe=QUICK_RECIPE), rows)

    experiment.run()

    runs = sorted(path for path in factories.output_root.glob("tiny/*/*"))
    assert [path.name for path in runs] == ["t000_s0", "t001_s0"]
    for run in runs:
        assert status(run) == "completed"
        assert (run / "summary.json").exists()  # written when the trial closes
        assert (run / "checkpoints/fit/student/last_weights.pt").exists()


def test_a_failed_trial_records_its_traceback(factories: Factories) -> None:
    factories.error = RuntimeError("loss is nan")

    with pytest.raises(RuntimeError, match="loss is nan"):
        factories.build(config()).run()

    [run] = factories.output_root.glob("tiny/*/*")
    record = json.loads((run / "status.json").read_text())
    assert record["status"] == "failed"
    assert "in forward" in record["traceback"]  # where it was raised, not only what
    assert "RuntimeError: loss is nan" in record["traceback"]
    assert (run / "summary.json").exists()


ZERO_WEIGHT: YamlValue = {
    "ce": {"inputs": ["student.logits", "targets.class"], "params": {"weight": 0.0}}
}
SAME_NAME: YamlValue = [{"fit": {}}, {"fit": {}}]


@pytest.mark.parametrize(
    ("section", "value", "error"),
    [
        ("losses", ZERO_WEIGHT, "at least one LossBinding"),
        ("recipe", SAME_NAME, "Stage names must be unique"),
    ],
)
def test_a_trial_that_cannot_be_built_leaves_no_folder(
    factories: Factories, section: str, value: YamlValue, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        factories.build(config(**{section: value})).run()

    assert list(factories.output_root.iterdir()) == []


def test_ctrl_c_is_recorded_as_interrupted_and_stops_the_sweep(
    factories: Factories,
) -> None:
    factories.error = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        factories.build(config(), HyperParameters({"student.hidden": [2, 8]})).run()

    [run] = factories.output_root.glob("tiny/*/*")  # the second trial never started
    record = json.loads((run / "status.json").read_text())
    assert record["status"] == "interrupted"
    assert "traceback" not in record
    assert (run / "checkpoints/fit/student/last.pt").exists()


def test_each_fit_stage_gets_a_fresh_optimizer(factories: Factories) -> None:
    recipe: YamlValue = [{"fit": {"name": "train"}}, {"fit": {"name": "finetune"}}]

    factories.build(config(recipe=recipe)).run()

    assert factories.made("optimizer") == [{"lr": 0.1}, {"lr": 0.1}]


def test_a_zero_weight_loss_is_not_built(factories: Factories) -> None:
    losses = yaml.safe_load(EXPERIMENT_YAML)["losses"]
    losses["aux"] = losses["ce"] | {"params": {"weight": 0.0}}

    with next(factories.build(config(losses=losses))):
        assert [name for name, _ in factories.calls if name in losses] == ["ce"]


@pytest.mark.parametrize(
    "address", ["optimizer.momentum", "student.inputs", "teacher.dropout", "lr"]
)
def test_unknown_address_raises_before_building(
    factories: Factories, address: str
) -> None:
    with pytest.raises(ValueError, match=address):
        factories.build(
            config(), HyperParameters({"student.hidden": [2], address: [1]})
        )
    assert factories.made("student") == []


def test_metric_params_cannot_be_set(factories: Factories) -> None:
    metrics: YamlValue = {
        "top1": {"inputs": ["student.logits", "targets.class"], "params": {"k": 1}}
    }
    with pytest.raises(ValueError, match="metric"):
        factories.build(config(metrics=metrics), HyperParameters({"top1.k": [5]}))


def test_values_are_validated(factories: Factories) -> None:
    with pytest.raises(ValidationError, match="weight"):
        factories.build(config(), HyperParameters({"ce.weight": [-1.0]}))


def test_every_entry_needs_a_factory(factories: Factories) -> None:
    models = yaml.safe_load(EXPERIMENT_YAML)["models"]
    models["teacher"] = {"inputs": ["inputs.image"], "outputs": ["logits"]}

    with pytest.raises(ValueError, match="teacher"):
        factories.build(config(models=models))
