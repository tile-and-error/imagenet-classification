# Config loading
from dataclasses import dataclass
from typing import Any, Literal, Annotated, Union

from pydantic import BaseModel, ConfigDict, Field

# Building Blocks
class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

StrictInt = Annotated[int, Field(strict=True)]

# Config Settings

class NormalisationConfig(StrictConfig):
    mean: list[float]
    std: list[float]

class PreprocessingConfig(BaseModel):
    resize: list[StrictInt] | None = None
    normalization: NormalisationConfig | None = None

class ModelConfig(StrictConfig):
    node: str
    inputs: str
    outputs: str
    type: str
    name: str
    num_classes: StrictInt
    pretrained: bool
    preprocess: PreprocessingConfig | None = None

class DataConfig(StrictConfig):
    type: str
    num_classes: StrictInt
    num_train: StrictInt
    num_val: StrictInt
    image_size: list[StrictInt]
    batch_size: StrictInt
    num_workers: StrictInt

class LossConfig(StrictConfig):
    name: str
    type: str
    inputs: list[str]
    weight: float

class MetricConfig(StrictConfig):
    name: str
    type: str
    inputs: list[str]
    kwargs: dict[str, Any]

class OptimizerConfig(StrictConfig):
    name: str
    lr: float

class SchedulerConfig(StrictConfig):
    name: str
    interval: str

class TrainingConfig(StrictConfig):
    optimizer: OptimizerConfig
    max_epochs: StrictInt
    max_steps: StrictInt
    scheduler: SchedulerConfig | None = None

class FitStage(StrictConfig):
    name: str
    type: Literal["fit"]

class EvaluateStage(StrictConfig):
    name: str
    type: Literal["evaluate"]
    split: str

class BenchmarkStage(StrictConfig):
    name: str
    type: Literal["benchmark"]
    warmup: StrictInt
    repeats: StrictInt
    batch_size: StrictInt

class OutputConfig(StrictConfig):
    root: str
    sinks: list[str]

class DeploymentConfig(StrictConfig):
    node: str

Stage = Annotated[
    Union[FitStage, EvaluateStage, BenchmarkStage],
    Field(discriminator="type")
]

class RecipeConfig(StrictConfig):
    stages: list[Stage]


class ExperimentConfig(StrictConfig):
    name: str
    seed: StrictInt
    device: str
    model: ModelConfig
    data: DataConfig
    losses: list[LossConfig]
    metrics: list[MetricConfig]
    training: TrainingConfig
    recipe: RecipeConfig
    outputs: OutputConfig
    deployment: DeploymentConfig
