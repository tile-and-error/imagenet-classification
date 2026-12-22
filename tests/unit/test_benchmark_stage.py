import json
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torchmetrics.classification import MulticlassAccuracy

from experiments.datamodule.fakeclassification import FakeClassificationDataModule
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.builder import ExperimentBuilder
from lwfm.orchestration.experiment import Trial
from lwfm.orchestration.stages import BenchmarkStage

from conftest import EXPERIMENT_YAML, K, YamlValue

COSTS = {
    *("params_m", "size_mb", "gflops", "latency_ms_median", "latency_ms_p95"),
    *("throughput_img_s", "throughput_batch", "throughput_spread"),
}
PARAMS = {"student": 12 * 4 + 4 + 4 * K + K, "small": 12 * K + K}


def student(*, hidden: int) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Linear(12, hidden), nn.Dropout(0.5), nn.Linear(hidden, K)
    )


def small() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(12, K))


def head() -> nn.Module:
    return nn.Linear(K, K)


MODELS = {"student": student, "small": small, "head": head}


def build(root: Path, node: str | None = None, **models: dict[str, YamlValue]) -> Trial:
    """A trial of fit then benchmark, with `models` beside the deployed student."""
    raw = yaml.safe_load(EXPERIMENT_YAML)
    raw["models"] |= models
    benchmark = {"weights": "fit.last"} | ({} if node is None else {"node": node})
    raw["recipe"] = [{"fit": {}}, {"benchmark": benchmark}]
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


def node(reads: str = "inputs.image", *, deploy: bool = True) -> dict[str, YamlValue]:
    # Frozen: no loss trains it
    return {"inputs": [reads], "outputs": ["out"], "deploy": deploy, "frozen": True}


@pytest.mark.parametrize("name", ["student", "small"])
def test_the_named_node_is_measured(tmp_path: Path, name: str) -> None:
    with build(tmp_path, name, small=node()) as trial:
        measured = trial.run()[-1].measurements

    output_dir = trial.context.output_dir
    summary = json.loads((output_dir / "summary.json").read_text())
    lines = (output_dir / "events.jsonl").read_text().splitlines()
    events = {event["name"]: event["value"] for event in map(json.loads, lines)}
    assert measured.keys() == {f"benchmark/{cost}" for cost in COSTS}
    assert measured.items() <= summary.items()
    assert measured.items() <= events.items()
    assert summary["benchmark/params_m"] == pytest.approx(PARAMS[name] / 1e6)


def test_the_only_deployed_node_is_the_default(tmp_path: Path) -> None:
    with build(tmp_path, small=node(deploy=False)) as trial:
        measured = trial.run()[-1].measurements

    assert measured["benchmark/params_m"] == pytest.approx(PARAMS["student"] / 1e6)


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
        build(tmp_path, name, **models)
    assert list(tmp_path.iterdir()) == []


def test_the_model_is_left_as_it_was(tmp_path: Path) -> None:
    with build(tmp_path) as trial:
        model = trial.context.execution_graph.deployable_model("student")
        model.train()
        model.get_submodule("2").eval()  # e.g. a layer fine-tuned in eval mode
        modes = [module.training for module in model.modules()]
        weights = {name: value.clone() for name, value in model.state_dict().items()}

        BenchmarkStage("again", "student").execute(trial.context)

    assert [module.training for module in model.modules()] == modes
    for name, value in model.state_dict().items():
        assert torch.equal(value, weights[name])
    assert all(p.requires_grad and not p.is_inference() for p in model.parameters())
