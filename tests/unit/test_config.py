import pytest
import yaml
from pydantic import ValidationError

from lwfm.core.config import ExperimentConfig, FitStep

from conftest import EXPERIMENT_YAML, YamlValue

READS = ["student.logits", "targets.class"]


def validate(**sections: YamlValue) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(EXPERIMENT_YAML) | sections)


def benchmark(**options: YamlValue) -> dict[str, YamlValue]:
    return {"recipe": [{"fit": {}}, {"benchmark": {"weights": "fit.last"} | options}]}


def evaluate(**options: YamlValue) -> dict[str, YamlValue]:
    step: YamlValue = {"weights": "fit.last", "split": "val"} | options
    return {"recipe": [{"fit": {}}, {"evaluate": step}]}


def test_example_is_valid() -> None:
    config = validate()

    assert config.deployed_nodes == ["student"]
    assert config.losses["ce"].weight == 1.0
    assert isinstance(config.recipe[0], FitStep)  # the default recipe


@pytest.mark.parametrize(
    ("sections", "error"),
    [
        ({"surprise": 1}, "Extra inputs"),
        (
            {
                "models": {
                    "student": {"inputs": ["inputs.image"], "outputs": ["logits"]}
                }
            },
            "deploy: true",
        ),
        ({"metrics": {"student": {"inputs": READS}}}, "unique"),
        (
            {"metrics": {"top1": {"inputs": READS}, "optimizer": {"inputs": READS}}},
            "reserved",
        ),
        ({"losses": {"ce": {"inputs": READS, "params": {}}}}, "weight"),
        ({"losses": {"ce": {"inputs": READS, "params": {"weight": -1}}}}, "weight"),
        ({"objective": {"metric": "val/top5", "goal": "max"}}, "unknown metric"),
        ({"objective": {"metric": "test/top1", "goal": "max"}}, "pattern"),
        (
            {"recipe": [{"evaluate": {"weights": "fit.best", "split": "val"}}]},
            "earlier fit",
        ),
        (
            {
                "recipe": [
                    {"fit": {}, "evaluate": {"weights": "fit.best", "split": "val"}}
                ]
            },
            "Extra inputs",
        ),
        (
            {"search": {"grid": {"optimizer.lr": [0.1]}}},
            "Extra inputs",
        ),  # in Python now
        (benchmark(weights="fit.best"), "fit.best needs val_split on fit"),
        (evaluate(metrics=["top1", "top5"]), "evaluate: unknown metrics .'top5'"),
        (evaluate(metrics=[]), "metrics\n.*at least 1 item"),
        (benchmark(batch_sizes=[4, 0]), "batch_sizes.1\n.*greater than 0"),
        (benchmark(batch_sizes=[8, 1]), "ascending"),
        (benchmark(batch_sizes=[8, 8]), "ascending"),
        (benchmark(batch_sizes=8), "batch_sizes\n.*valid list"),
        (benchmark(weight_bits={"fc.weight": 0}), "fc.weight`\n.*greater than 0"),
        (benchmark(weight_bits={"fc.weight": 1.5}), "fc.weight`\n.*valid integer"),
        (benchmark(weight_bits=4), "weight_bits\n.*valid dictionary"),
    ],
)
def test_spec_violations_are_rejected(
    sections: dict[str, YamlValue], error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        validate(**sections)


def test_ema_of_must_name_a_trainable_source() -> None:
    models = yaml.safe_load(EXPERIMENT_YAML)["models"]
    models["student"]["frozen"] = True
    models["ema"] = {"ema_of": "student"}

    with pytest.raises(ValidationError, match="ema_of"):
        validate(models=models)


def test_addresses_set_params() -> None:
    config = validate().with_values({"optimizer.lr": 0.5, "student.hidden": 8})

    assert config.optimizer.params == {"lr": 0.5}
    assert config.models["student"].params == {"hidden": 8}
