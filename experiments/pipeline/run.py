"""Runs the pipeline on one task, from the repository root:

    python -m experiments.pipeline.run classification --sweep e1_logit_kd
    python -m experiments.pipeline.run classification  # the YAML as written
    python -m experiments.pipeline.run smoke/classification --sweep smoke

Each trial writes to runs/<name>[_<sweep>]/<time>/t<row>_s<seed>/.
"""

from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

from experiments.pipeline.sweeps import SWEEPS, Sweep
from experiments.utils.data.images import ImageData
from experiments.utils.data.splits import make_split
from experiments.utils.runner import load_config, run_config
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.hyperparameters import HyperParameters, HyperparameterTable


def for_sweep(config: ExperimentConfig, name: str, sweep: Sweep) -> ExperimentConfig:
    raw = config.model_dump()
    raw["name"] = f"{config.name}_{name}"
    if sweep.objective is not None:
        raw["objective"]["metric"] = sweep.objective
    return ExperimentConfig.model_validate(raw)


def drop_unused(
    config: ExperimentConfig, rows: HyperparameterTable | None = None
) -> ExperimentConfig:
    """Without the models that no loss needs in any row, and the metrics on them.

    The graph runs every node it is given on every batch, so this is what lets one
    file list everything (F-03 would replace it). It is per sweep, not per row,
    because the builder takes one set of models for all rows. Losses stay: the
    builder already leaves out those with weight 0."""
    trials = (
        [config]
        if rows is None
        else [config.with_values(row) for row in HyperParameters(rows)]
    )
    reads = [
        *config.deployed_nodes,
        *(
            value
            for trial in trials
            for loss in trial.losses.values()
            if loss.weight > 0
            for value in loss.inputs
        ),
    ]
    used: set[str] = set()
    while len(reads) > 0:  # everything upstream of what the losses read
        node = reads.pop().partition(".")[0]
        if node in config.models and node not in used:
            used.add(node)
            reads += config.models[node].inputs or []
    unused = config.models.keys() - used

    raw = config.model_dump()
    raw["models"] = {
        name: raw["models"][name] for name in config.models if name in used
    }
    raw["metrics"] = {
        name: raw["metrics"][name]
        for name, metric in config.metrics.items()
        if unused.isdisjoint(value.partition(".")[0] for value in metric.inputs)
    }
    return ExperimentConfig.model_validate(raw)


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="Run the pipeline on one task.")
    parser.add_argument("task", help="a YAML file here, without .yml")
    parser.add_argument("--sweep", choices=SWEEPS, help="default: the YAML as written")
    args = parser.parse_args(argv)

    config = load_config(Path(__file__).parent / f"{args.task}.yml")
    rows = None
    if args.sweep is not None:
        sweep = SWEEPS[args.sweep]
        config, rows = for_sweep(config, args.sweep, sweep), sweep.rows
    split = make_split(  # 10 named classes, and 40 more merged into "other"
        "tiny-imagenet",
        keep=[f"{i:03d}" for i in range(10)],
        num_other=40,
        train_fraction=0.7,
    )
    data = ImageData("tiny-imagenet", split)
    run_config(drop_unused(config, rows), data, rows)


if __name__ == "__main__":
    main()
