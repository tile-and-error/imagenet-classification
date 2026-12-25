import math
from collections.abc import Iterable, Mapping
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


StrictInt = Annotated[int, Field(strict=True)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
type EntryName = Annotated[str, Field(pattern=r"^[^.]+$")]
type ParamValue = bool | int | float | str | list[ParamValue]
type Params = dict[str, ParamValue]

RESERVED_NAMES = ("optimizer", "scheduler")
FIT_OUTPUTS = ("best", "last")  # deployable weights an evaluate/benchmark can name


class ModelConfig(StrictConfig):
    inputs: list[str] | None = None  # inherited from the source when ema_of is set
    outputs: list[str] | None = None
    frozen: bool = False
    deploy: bool = False
    ema_of: EntryName | None = None
    params: Params = {}

    @model_validator(mode="after")
    def _wiring(self) -> Self:
        given = self.inputs is not None or self.outputs is not None
        if self.ema_of is None and (self.inputs is None or self.outputs is None):
            raise ValueError("inputs and outputs are required")
        if self.ema_of is not None and given:
            raise ValueError("an ema_of node inherits inputs and outputs")
        return self


class LossConfig(StrictConfig):
    inputs: list[str]
    params: Params

    @model_validator(mode="after")
    def _weight(self) -> Self:
        weight = self.params.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, int | float):
            raise ValueError("params.weight is required and must be a number")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("params.weight must be finite and non-negative")
        return self

    @property
    def weight(self) -> float:
        return float(cast(float, self.params["weight"]))  # checked by _weight

    @property
    def factory_params(self) -> Params:
        return {name: value for name, value in self.params.items() if name != "weight"}


class MetricConfig(StrictConfig):
    inputs: list[str]
    params: Params = {}


class OptimizerConfig(StrictConfig):
    params: Params = {}


class SchedulerConfig(StrictConfig):
    interval: Literal["step", "epoch"]
    params: Params = {}


class CallbackConfig(StrictConfig):
    params: Params = {}


class ObjectiveConfig(StrictConfig):
    metric: Annotated[str, Field(pattern=r"^val/[^/]+$")]  # always prefixed with "val/"
    goal: Literal["max", "min"]


class TrainingConfig(StrictConfig):
    max_epochs: StrictInt | None = None
    max_steps: StrictInt | None = None
    val_every_n_steps: StrictInt | None = None
    accumulate_grad_batches: StrictInt = 1
    clip_grad_norm: float | None = None
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"


class FitConfig(StrictConfig):
    name: str = "fit"
    train_split: str = "train"
    val_split: str | None = None


class EvaluateConfig(StrictConfig):
    name: str = "evaluate"
    weights: str
    split: str
    metrics: Annotated[list[str], Field(min_length=1)] | None = None  # None means all


class BenchmarkConfig(StrictConfig):
    name: str = "benchmark"
    weights: str
    node: str | None = None
    # Passed to inference_cost; None leaves its defaults
    batch_sizes: list[PositiveInt] | None = None
    weight_bits: dict[str, PositiveInt] | None = None

    @model_validator(mode="after")
    def _ascending(self) -> Self:
        sizes = self.batch_sizes
        if sizes is not None and sizes != sorted(set(sizes)):
            raise ValueError(f"batch_sizes must be ascending, not {sizes}")
        return self


# A recipe stage is a single-key mapping whose key is its type, as in `- fit: {...}`
class FitStep(StrictConfig):
    fit: FitConfig


class EvaluateStep(StrictConfig):
    evaluate: EvaluateConfig


class BenchmarkStep(StrictConfig):
    benchmark: BenchmarkConfig


type RecipeStep = FitStep | EvaluateStep | BenchmarkStep


def named_weights(recipe: Iterable[RecipeStep]) -> set[str]:
    """Every `<fit>.<output>` its stages ask for."""
    weights: set[str] = set()
    for step in recipe:
        match step:
            case EvaluateStep(evaluate=stage) | BenchmarkStep(benchmark=stage):
                weights.add(stage.weights)
            case FitStep():
                pass
    return weights


def default_recipe() -> list[RecipeStep]:
    return [
        FitStep(fit=FitConfig(train_split="train", val_split="val")),
        EvaluateStep(evaluate=EvaluateConfig(weights="fit.best", split="val")),
        BenchmarkStep(benchmark=BenchmarkConfig(weights="fit.best")),
    ]


class ExperimentConfig(StrictConfig):
    schema_version: Literal[1]
    name: str
    seeds: Annotated[list[StrictInt], Field(min_length=1)]
    models: dict[EntryName, ModelConfig]
    losses: dict[EntryName, LossConfig]
    metrics: dict[EntryName, MetricConfig]
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig | None = None
    callbacks: dict[EntryName, CallbackConfig] = {}
    objective: ObjectiveConfig
    training: TrainingConfig
    recipe: list[RecipeStep] = Field(default_factory=default_recipe)

    @property
    def deployed_nodes(self) -> list[str]:
        return [name for name, model in self.models.items() if model.deploy]

    @property
    def trained_nodes(self) -> list[str]:
        """Those whose weights a fit changes, deployed or not (e.g. a probe)."""
        return [name for name, model in self.models.items() if not model.frozen]

    @model_validator(mode="after")
    def _entries(self) -> Self:
        names = [*self.models, *self.losses, *self.metrics, *self.callbacks]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if len(repeated) > 0:
            raise ValueError(f"entry names must be unique: {repeated}")
        reserved = sorted(set(names) & set(RESERVED_NAMES))
        if len(reserved) > 0:
            raise ValueError(f"entry names are reserved: {reserved}")
        if len(self.deployed_nodes) == 0:
            raise ValueError("at least one model needs deploy: true")
        for name, model in self.models.items():
            source = self.models.get(model.ema_of or "")
            if model.ema_of is not None and (
                source is None or source.frozen or source.ema_of is not None
            ):
                raise ValueError(
                    f"{name}: ema_of must name a model that is not frozen or an EMA"
                )
        metric = self.objective.metric.removeprefix("val/")
        if metric not in self.metrics:
            raise ValueError(f"objective names an unknown metric {metric}")
        for step in self.recipe:
            if isinstance(step, EvaluateStep) and step.evaluate.metrics is not None:
                unknown = sorted(set(step.evaluate.metrics) - set(self.metrics))
                if len(unknown) > 0:
                    raise ValueError(f"{step.evaluate.name}: unknown metrics {unknown}")
        return self

    @model_validator(mode="after")
    def _weights(self) -> Self:
        fits: dict[str, FitConfig] = {}
        for step in self.recipe:
            match step:
                case FitStep(fit=fit):
                    fits[fit.name] = fit
                case EvaluateStep(evaluate=stage) | BenchmarkStep(benchmark=stage):
                    stage_name, _, output = stage.weights.partition(".")
                    if stage_name not in fits or output not in FIT_OUTPUTS:
                        raise ValueError(
                            f"{stage.name}: weights must be <earlier fit>.best or "
                            f".last, not {stage.weights}"
                        )
                    if output == "best" and fits[stage_name].val_split is None:
                        raise ValueError(
                            f"{stage.name}: {stage.weights} needs val_split on "
                            f"{stage_name}, to compute {self.objective.metric}"
                        )
        return self

    def with_values(self, values: Mapping[str, ParamValue]) -> Self:
        """This config with each `<entry>.<param>` address set to its value.

        Only params already in the file can be set, and never a metric's."""
        raw = self.model_dump()
        for address, value in values.items():
            entry, _, param = address.partition(".")
            if entry in self.metrics:
                raise ValueError(f"metric params can't be set: {address}")
            if entry in RESERVED_NAMES:
                params = (raw[entry] or {}).get("params", {})
            else:
                section = next(
                    (s for s in ("models", "losses", "callbacks") if entry in raw[s]),
                    None,
                )
                params = {} if section is None else raw[section][entry]["params"]
            if param not in params or "." in param:
                raise ValueError(f"no hyperparameter at address {address}")
            params[param] = value
        return self.model_validate(raw)
