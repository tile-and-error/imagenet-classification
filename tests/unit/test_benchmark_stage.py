import json
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.nn.utils import prune
from torchmetrics.classification import MulticlassAccuracy

from experiments.datamodule.fakeclassification import FakeClassificationDataModule
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Trial
from lwfm.orchestration.stages import BenchmarkStage, FitStage
from lwfm.results.events import RunEvent

from conftest import EXPERIMENT_YAML, K, YamlValue

COSTS = {"params_m", "size_mb", "gflops", "latency_ms_median", "latency_ms_p95"}
THROUGHPUT = {"throughput_img_s", "throughput_batch", "throughput_spread"}
QUICK: dict[str, YamlValue] = {"batch_sizes": []}  # no search for the best batch size
PARAMS = {"student": 12 * 4 + 4 + 4 * K + K, "small": 12 * K + K}


def student(*, hidden: int) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Linear(12, hidden), nn.Dropout(0.5), nn.Linear(hidden, K)
    )


def small() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(12, K))


def pruned() -> nn.Module:
    model = small()
    prune.l1_unstructured(model.get_submodule("1"), "weight", amount=0.5)
    return model


def head() -> nn.Module:
    return nn.Linear(K, K)


MODELS = {"student": student, "small": small, "pruned": pruned, "head": head}


def build(
    root: Path,
    options: dict[str, YamlValue],
    **models: dict[str, YamlValue],
) -> Trial:
    """A trial of fit then a benchmark with `options`, with `models` beside the
    deployed student."""
    raw = yaml.safe_load(EXPERIMENT_YAML)
    raw["models"] |= models
    raw["recipe"] = [{"fit": {}}, {"benchmark": {"weights": "fit.last"} | options}]
    return next(
        ExperimentBuilder.build(
            ExperimentConfig.model_validate(raw),
            data_module=FakeClassificationDataModule(0, K, 8, 4, (2, 2), 4),
            model_factories={name: MODELS[name] for name in raw["models"]},
            loss_factories={"ce": nn.CrossEntropyLoss},
            metric_factories={"top1": partial(MulticlassAccuracy, K)},
            optimizer_factory=torch.optim.SGD,
            sinks=["local"],
            output_root=root,
        )
    )


def events_of(trial: Trial) -> list[RunEvent]:
    lines = (trial.context.output_dir / "events.jsonl").read_text().splitlines()
    return [RunEvent(**json.loads(line)) for line in lines]


def node(reads: str = "inputs.image", *, deploy: bool = True) -> dict[str, YamlValue]:
    # Frozen, as no loss trains it
    return {"inputs": [reads], "outputs": ["out"], "deploy": deploy, "frozen": True}


@pytest.mark.parametrize("name", ["student", "small"])
def test_the_named_node_is_measured(tmp_path: Path, name: str) -> None:
    with build(tmp_path, QUICK | {"node": name}, small=node()) as trial:
        measured = trial.run()[-1].measurements

    summary = json.loads((trial.context.output_dir / "summary.json").read_text())
    events = {event.name: event.value for event in events_of(trial)}
    assert measured.keys() == {f"benchmark/{cost}" for cost in COSTS}
    assert measured.items() <= summary.items()
    assert measured.items() <= events.items()
    assert summary["benchmark/params_m"] == pytest.approx(PARAMS[name] / 1e6)


def test_without_options_the_only_deployed_node_is_measured_in_full(
    tmp_path: Path,
) -> None:
    with build(tmp_path, {}, small=node(deploy=False)) as trial:
        measured = trial.run()[-1].measurements

    assert measured.keys() == {f"benchmark/{cost}" for cost in COSTS | THROUGHPUT}
    assert measured["benchmark/params_m"] == pytest.approx(PARAMS["student"] / 1e6)
    assert measured["benchmark/size_mb"] == pytest.approx(4 * PARAMS["student"] / 1e6)


def test_batch_sizes_and_weight_bits_reach_the_measurement(tmp_path: Path) -> None:
    options: dict[str, YamlValue] = {"batch_sizes": [3], "weight_bits": {"1.weight": 4}}
    with build(tmp_path, options) as trial:
        measured = trial.run()[-1].measurements

    assert measured["benchmark/throughput_batch"] == 3
    # 12 * 4 weights at 4 bits instead of 32
    size_mb = (4 * PARAMS["student"] - 12 * 4 * 3.5) / 1e6
    assert measured["benchmark/size_mb"] == pytest.approx(size_mb)


def test_the_run_records_what_it_was_measured_on(tmp_path: Path) -> None:
    with build(tmp_path, QUICK) as trial:
        trial.run()

    [event] = [e for e in events_of(trial) if e.name == "benchmark/measured_on"]
    assert (event.kind, event.value) == ("message", "cpu, float32")
    summary = json.loads((trial.context.output_dir / "summary.json").read_text())
    assert event.name not in summary  # which holds numbers only


def test_a_pruned_model_is_measured(tmp_path: Path) -> None:
    # Not frozen, so a training forward leaves a weight that deepcopy alone refuses
    trainable = node() | {"frozen": False}
    with build(tmp_path, QUICK | {"node": "pruned"}, pruned=trainable) as trial:
        measured = trial.run()[-1].measurements
        layer = trial.context.execution_graph.deployable_model("pruned").get_submodule(
            "1"
        )

    assert measured["benchmark/params_m"] == pytest.approx(PARAMS["small"] / 1e6)
    assert not layer.weight.is_leaf
    assert prune.is_pruned(layer)


@pytest.mark.parametrize(
    ("name", "models", "message"),
    [
        (None, {"small": node()}, "set node to one of"),
        ("small", {"small": node(deploy=False)}, "not a deployed node"),
        ("typo", {}, "not a deployed node"),
        ("head", {"head": node("student.logits")}, "one batch input"),
    ],
)
def test_an_unsuitable_node_is_refused_before_training(
    tmp_path: Path,
    name: str | None,
    models: dict[str, dict[str, YamlValue]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build(tmp_path, {} if name is None else {"node": name}, **models)
    assert list(tmp_path.iterdir()) == []


def test_a_trial_stopped_by_a_wrong_name_resumes_once_it_is_corrected(
    tmp_path: Path,
) -> None:
    options: dict[str, YamlValue] = {"weight_bits": {"wrong.weight": 4}}
    trial = build(tmp_path / "stopped", QUICK | options)
    with trial, pytest.raises(ValueError, match="wrong.weight"):
        trial.run()
    record = trial.context.output_dir / "experiment.json"
    record.write_text(record.read_text().replace("wrong.weight", "1.weight"))

    with ExperimentBuilder.resume(
        trial.context.output_dir,
        data_module=FakeClassificationDataModule(0, K, 8, 4, (2, 2), 4),
        model_factories={"student": student},
        loss_factories={"ce": nn.CrossEntropyLoss},
        metric_factories={"top1": partial(MulticlassAccuracy, K)},
        optimizer_factory=torch.optim.SGD,
        sinks=["local"],
        output_root=tmp_path / "resumed",
    ) as resumed:
        [result] = resumed.run()  # the benchmark alone

    size_mb = (4 * PARAMS["student"] - 12 * 4 * 3.5) / 1e6
    assert result.measurements["benchmark/size_mb"] == pytest.approx(size_mb)
    assert resumed.context.completed_stages == ["fit", "benchmark"]


def test_the_model_is_left_as_it_was(tmp_path: Path) -> None:
    with build(tmp_path, QUICK) as trial:
        FitStage("fit").execute(trial.context)
        model = trial.context.execution_graph.deployable_model("student")
        model.train()
        model.get_submodule("2").eval()  # e.g. a layer fine-tuned in eval mode
        modes = [module.training for module in model.modules()]
        weights = {name: value.clone() for name, value in model.state_dict().items()}

        BenchmarkStage("again", "student", "fit.last", batch_sizes=[]).execute(
            trial.context
        )

    assert [module.training for module in model.modules()] == modes
    for name, value in model.state_dict().items():
        assert torch.equal(value, weights[name])
    assert all(p.requires_grad and not p.is_inference() for p in model.parameters())
