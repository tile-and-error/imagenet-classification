"""Which weights a stage scores. They must be those its `weights` names, `<fit>.best` or
`<fit>.last`, however training ended up and whether or not the trial was resumed.

The metrics are the mean logits of the student and of a training-only probe on it. They
change at every step, so equal scores mean equal weights."""

import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torchmetrics import MeanMetric, Metric

from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Trial
from lwfm.orchestration.stages import loaded_weights

from conftest import (
    CE_READS,
    EXPERIMENT_YAML,
    Crash,
    K,
    TinyData,
    YamlValue,
    assert_same_weights,
)

type Scores = Mapping[str, float]

FIT: YamlValue = {"fit": {"val_split": "val"}}
FINETUNE: YamlValue = {"fit": {"name": "finetune", "val_split": "val"}}
BENCHMARK: YamlValue = {"benchmark": {"weights": "fit.best", "batch_sizes": []}}


def evaluate(weights: str, **options: YamlValue) -> YamlValue:
    return {"evaluate": {"weights": weights, "split": "val", **options}}


def config(
    *recipe: YamlValue, metric: str = "student_mean", goal: str = "max"
) -> ExperimentConfig:
    raw = yaml.safe_load(EXPERIMENT_YAML)
    raw["models"]["probe"] = {"inputs": ["student.logits"], "outputs": ["logits"]}
    raw["losses"]["probe_ce"] = {
        "inputs": ["probe.logits", "targets.class"],
        "params": {"weight": 1.0},
    }
    raw["metrics"] = {
        "student_mean": {"inputs": CE_READS[:1]},
        "probe_mean": {"inputs": ["probe.logits"]},
    }
    raw["objective"] = {"metric": f"val/{metric}", "goal": goal}
    raw["training"] = {"max_epochs": 4}
    return ExperimentConfig.model_validate(raw | {"recipe": list(recipe)})


def student(init_seed: int, *, hidden: int) -> nn.Module:
    torch.manual_seed(init_seed)  # so a resumed trial starts from other weights
    return nn.Sequential(nn.Flatten(), nn.Linear(12, hidden), nn.Linear(hidden, K))


LOSSES: dict[str, Callable[..., nn.Module]] = {
    "ce": nn.CrossEntropyLoss,
    "probe_ce": nn.CrossEntropyLoss,
}
METRICS: dict[str, Callable[..., Metric]] = {
    "student_mean": MeanMetric,
    "probe_mean": MeanMetric,
}


def models(init_seed: int) -> dict[str, Callable[..., nn.Module]]:
    return {
        "student": partial(student, init_seed),
        "probe": partial(nn.Linear, K, K),
    }


def start(
    root: Path, experiment: ExperimentConfig, crash: Crash = None, device: str = "cpu"
) -> Trial:
    return next(
        ExperimentBuilder.build(
            experiment,
            data_module=TinyData(crash),
            model_factories=models(init_seed=0),
            loss_factories=LOSSES,
            metric_factories=METRICS,
            optimizer_factory=torch.optim.SGD,
            device=device,
            sinks=["local"],
            output_root=root,
        )
    )


def killed(root: Path, experiment: ExperimentConfig, crash: Crash) -> Path:
    """The folder of a trial killed in its first fit or as it starts to evaluate."""
    trial = start(root, experiment, crash)
    with trial, pytest.raises(RuntimeError, match="job killed"):
        trial.run()
    return trial.context.output_dir


def resume(trial_dir: Path, root: Path, crash: Crash = None) -> Trial:
    return ExperimentBuilder.resume(
        trial_dir,
        data_module=TinyData(crash),
        model_factories=models(init_seed=1),
        loss_factories=LOSSES,
        metric_factories=METRICS,
        optimizer_factory=torch.optim.SGD,
        sinks=["local"],
        output_root=root,
    )


def final_scores(trial: Trial) -> Scores:
    """Of the recipe's last stage."""
    with trial:
        measurements = trial.run()[-1].measurements
    return {name: float(value) for name, value in measurements.items()}


def validations(trial: Trial) -> list[Scores]:
    """The scores at each validation during a fit, in order."""
    lines = (trial.context.output_dir / "events.jsonl").read_text().splitlines()
    by_step: dict[int, dict[str, float]] = {}
    for event in map(json.loads, lines):
        if event["name"].startswith("eval/val/") and event["step"] is not None:
            name = event["name"].removeprefix("eval/")
            by_step.setdefault(event["step"], {})[name] = event["value"]
    return [by_step[step] for step in sorted(by_step)]


@pytest.fixture
def best_scores(tmp_path: Path) -> Scores:
    """Those a trial that was never killed gets from fit.best."""
    return final_scores(start(tmp_path / "unbroken", config(FIT, evaluate("fit.best"))))


def test_each_name_scores_its_own_weights(tmp_path: Path) -> None:
    trial = start(tmp_path / "best", config(FIT, evaluate("fit.best")))
    best_scores = final_scores(trial)
    last_scores = final_scores(
        start(tmp_path / "last", config(FIT, evaluate("fit.last")))
    )

    history = validations(trial)
    # Both metrics, so the probe is scored at the step of the student's best score,
    # although its own score is better at the end
    assert best_scores == max(history, key=lambda scores: scores["val/student_mean"])
    assert last_scores == history[-1]
    assert best_scores["val/student_mean"] > last_scores["val/student_mean"]
    assert best_scores["val/probe_mean"] < last_scores["val/probe_mean"]


def test_best_is_the_lowest_score_when_the_goal_is_min(tmp_path: Path) -> None:
    experiment = config(FIT, evaluate("fit.best"), metric="probe_mean", goal="min")
    trial = start(tmp_path, experiment)
    best_scores = final_scores(trial)

    history = validations(trial)
    assert best_scores == min(history, key=lambda scores: scores["val/probe_mean"])
    assert best_scores["val/probe_mean"] < history[-1]["val/probe_mean"]


def test_best_from_before_a_mid_fit_kill_is_still_scored(
    tmp_path: Path, best_scores: Scores
) -> None:
    experiment = config(FIT, evaluate("fit.best"))
    trial_dir = killed(tmp_path / "killed", experiment, crash="fit")
    trial = resume(trial_dir, tmp_path / "resumed")

    assert final_scores(trial) == best_scores
    assert best_scores not in validations(trial)  # the resumed part never matched it


def messages(trial: Trial) -> list[str]:
    """About a resumed fit that has no earlier best weights."""
    lines = (trial.context.output_dir / "events.jsonl").read_text().splitlines()
    events = map(json.loads, lines)
    return [event["value"] for event in events if event["name"] == "resume/no_best"]


def test_a_resume_without_the_earlier_best_weights_says_so(tmp_path: Path) -> None:
    experiment = config(FIT, evaluate("fit.best"))
    trial_dir = killed(tmp_path / "killed", experiment, crash="fit")
    fit_dir = trial_dir / "checkpoints/fit"
    # As before lwfm saved best.pt, with no weights, and no best value in last.pt
    for best in fit_dir.glob("*/best.pt"):
        best.unlink()
    last = torch.load(fit_dir / "student/last.pt", weights_only=True)
    last["callbacks"] = [(name, {"best_value": None}) for name, _ in last["callbacks"]]
    torch.save(last, fit_dir / "student/last.pt")

    trial = resume(trial_dir, tmp_path / "resumed")
    best_scores = final_scores(trial)

    [message] = messages(trial)
    assert "fit.best is the best validation after this resume" in message
    after_resume = validations(trial)
    assert best_scores == max(after_resume, key=lambda s: s["val/student_mean"])


@pytest.mark.parametrize("weights", ["fit.best", "fit.last"])
def test_a_resume_that_loses_nothing_says_nothing(tmp_path: Path, weights: str) -> None:
    trial_dir = killed(tmp_path / "killed", config(FIT, evaluate(weights)), crash="fit")
    if weights == "fit.last":  # best.pt is missing, but no stage names it
        (trial_dir / "checkpoints/fit/student/best.pt").unlink()
    trial = resume(trial_dir, tmp_path / "resumed")
    final_scores(trial)

    assert messages(trial) == []


def test_best_is_scored_after_resuming_in_evaluate(
    tmp_path: Path, best_scores: Scores
) -> None:
    experiment = config(FIT, evaluate("fit.best"))
    trial_dir = killed(tmp_path / "killed", experiment, crash="evaluate")

    assert final_scores(resume(trial_dir, tmp_path / "resumed")) == best_scores


def test_best_is_scored_after_resuming_twice(
    tmp_path: Path, best_scores: Scores
) -> None:
    experiment = config(FIT, evaluate("fit.best"))
    trial_dir = killed(tmp_path / "killed", experiment, crash="fit")
    trial = resume(trial_dir, tmp_path / "first", crash="evaluate")
    with trial, pytest.raises(RuntimeError, match="job killed"):
        trial.run()

    again = resume(trial.context.output_dir, tmp_path / "second")
    assert final_scores(again) == best_scores


@pytest.mark.parametrize("weights", ["fit.best", "fit.last"])
def test_a_later_fit_does_not_change_an_earlier_ones_weights(
    tmp_path: Path, weights: str
) -> None:
    alone = config(FIT, evaluate(weights))
    followed = config(FIT, FINETUNE, evaluate(weights))

    scores = final_scores(start(tmp_path / "alone", alone))
    assert final_scores(start(tmp_path / "followed", followed)) == scores


def test_a_later_fit_starts_from_the_last_weights_whatever_was_scored(
    tmp_path: Path,
) -> None:
    graphs = []
    for weights in ("fit.best", "fit.last"):
        trial = start(tmp_path / weights, config(FIT, evaluate(weights), FINETUNE))
        with trial:
            trial.run()
        graphs.append(trial.context.execution_graph)

    assert_same_weights(*graphs)


@pytest.mark.parametrize("stage", [evaluate("fit.best"), BENCHMARK])
def test_a_later_fit_is_the_same_without_the_stage_before_it(
    tmp_path: Path, stage: YamlValue
) -> None:
    graphs = []
    for name, recipe in {
        "with": (FIT, stage, FINETUNE),
        "without": (FIT, FINETUNE),
    }.items():
        trial = start(tmp_path / name, config(*recipe))
        with trial:
            trial.run()
        graphs.append(trial.context.execution_graph)

    assert_same_weights(*graphs)


def test_the_named_weights_are_benchmarked(tmp_path: Path) -> None:
    trial = start(tmp_path, config(FIT, BENCHMARK))
    model = trial.context.execution_graph.deployable_model("student")
    benchmarked: list[torch.Tensor] = []

    def record(
        module: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        if len(output) == 1:  # only the benchmark uses a batch of one
            benchmarked.append(module.get_parameter("1.weight").detach().clone())

    model.register_forward_hook(record)
    final_scores(trial)

    folder = trial.context.output_dir / "checkpoints/fit/student"
    best = torch.load(folder / "best.pt", weights_only=True)["1.weight"]
    last = torch.load(folder / "last_weights.pt", weights_only=True)["1.weight"]
    assert not torch.equal(best, last)
    assert len(benchmarked) > 0
    assert all(torch.equal(weight, best) for weight in benchmarked)


def test_the_graph_gets_its_weights_back_when_a_stage_fails(tmp_path: Path) -> None:
    trial = start(tmp_path, config(FIT, BENCHMARK))
    model = trial.context.execution_graph.deployable_model("student")

    def fail(module: nn.Module, inputs: tuple[torch.Tensor]) -> None:
        if len(inputs[0]) == 1:  # only the benchmark uses a batch of one
            raise RuntimeError("out of memory")

    model.register_forward_pre_hook(fail)
    with trial, pytest.raises(RuntimeError, match="out of memory"):
        trial.run()

    folder = trial.context.output_dir / "checkpoints/fit/student"
    best = torch.load(folder / "best.pt", weights_only=True)["1.weight"]
    last = torch.load(folder / "last_weights.pt", weights_only=True)["1.weight"]
    assert not torch.equal(best, last)
    assert torch.equal(model.get_parameter("1.weight"), last)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_loading_weights_takes_no_gpu_memory(tmp_path: Path) -> None:
    trial = start(tmp_path, config(FIT, evaluate("fit.best")), device="cuda")
    with trial:
        trial.run()

    before = torch.cuda.memory_allocated()
    with loaded_weights(trial.context, "fit.best"):
        assert torch.cuda.memory_allocated() == before


def test_only_the_listed_metrics_are_computed(tmp_path: Path) -> None:
    step = evaluate("fit.last", metrics=["probe_mean"])
    assert final_scores(start(tmp_path, config(FIT, step))).keys() == {"val/probe_mean"}


def test_a_folder_without_the_best_weights_is_refused(tmp_path: Path) -> None:
    experiment = config(FIT, evaluate("fit.best"))
    trial_dir = killed(tmp_path / "killed", experiment, crash="evaluate")
    (trial_dir / "checkpoints/fit/probe/best.pt").unlink()

    with pytest.raises(FileNotFoundError, match=r"fit\.best needs .*probe/best\.pt"):
        resume(trial_dir, tmp_path / "resumed")
    assert not (tmp_path / "resumed").exists()
