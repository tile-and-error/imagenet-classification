"""Runs the pipeline on one task, from the repository root.

    python -m experiments.pipeline.run classification --sweep kd/e1_logit_kd
    python -m experiments.pipeline.run classification  # the YAML as written
    python -m experiments.pipeline.run smoke/classification --sweep kd/smoke
    python -m experiments.pipeline.run --resume <name>/<time>/t<row>_s<seed>

Each trial writes to runs/<name>[_<sweep>]/<time>/t<row>_s<seed>/. --resume carries on
a stopped trial in a new <time> folder, with the settings and seed it recorded. It does
not record the data, so keep `make_data` and the split's files in data/ as they were.
"""

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from importlib import import_module
from itertools import combinations
from pathlib import Path

from experiments.pipeline.sweep import Sweep
from experiments.utils.data.images import ImageData
from experiments.utils.data.splits import make_split
from experiments.utils.runner import load_config, resume_trial, run_config
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.hyperparameters import HyperParameters, HyperparameterTable

_HERE = Path(__file__).parent
TASKS = {
    # e.g., "smoke/classification" from _HERE / "smoke/classification.yml"
    path.relative_to(_HERE).with_suffix("").as_posix(): path
    for path in sorted(_HERE.rglob("*"))
    if path.suffix in {".yml", ".yaml"}
}


def find_sweeps() -> dict[str, Sweep]:
    """Each Sweep in experiments/<folder>/sweeps.py, as <folder>/<its variable name>."""
    return {
        f"{path.parent.name}/{name}": value
        for path in sorted(_HERE.parent.glob("*/sweeps.py"))
        for name, value in vars(
            import_module(f"experiments.{path.parent.name}.sweeps")
        ).items()
        if isinstance(value, Sweep)
    }


def for_sweep(config: ExperimentConfig, name: str, sweep: Sweep) -> ExperimentConfig:
    raw = config.model_dump()
    raw["name"] = f"{config.name}_{name}"
    if sweep.objective is not None:
        raw["objective"]["metric"] = sweep.objective
    return ExperimentConfig.model_validate(raw)


def expand(
    config: ExperimentConfig, rows: HyperparameterTable | None
) -> list[ExperimentConfig]:
    """The config of each trial, before seeds."""
    if rows is None:
        return [config]
    return [config.with_values(row) for row in HyperParameters(rows)]


def check_mse_teacher(
    config: ExperimentConfig, rows: HyperparameterTable | None = None
) -> None:
    """Raises if mse would standardise one teacher's embedding with another's
    statistics. Nothing else would fail, as teachers can share an embed size."""
    for index, trial in enumerate(expand(config, rows)):
        mse = trial.losses.get("mse")
        if mse is None or mse.weight == 0:
            continue
        statistics, teacher = mse.params["teacher"], trial.models["teacher"]
        if statistics != teacher.params["name"]:
            raise ValueError(
                f"trial {index}: mse.teacher is {statistics}, but teacher.name is "
                f"{teacher.params['name']}"
            )


def drop_unused(
    config: ExperimentConfig, rows: HyperparameterTable | None = None
) -> ExperimentConfig:
    """Without the models that no loss needs in any row, and the metrics on them.

    The graph runs every node on every batch, so this lets one file list everything
    (F-03 would replace it). It is per sweep because the builder takes one set of models
    for all rows. The builder itself leaves out losses with weight 0."""
    reads = [
        *config.deployed_nodes,
        *(
            value
            for trial in expand(config, rows)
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


def drop_unused_columns(
    rows: HyperparameterTable, config: ExperimentConfig, kept: ExperimentConfig
) -> HyperparameterTable:
    """Without the columns that set a model of `config` that `kept` left out, e.g.
    projector.in_dim when no loss reads the projector. Call drop_unused first, as it
    raises on mistyped addresses that this could hide. Raises if rows that differed no
    longer do, as each would train the same trial."""
    models = config.models.keys() - kept.models.keys()
    dropped = {name for name in rows if name.partition(".")[0] in models}
    trials = [
        (row, {name: value for name, value in row.items() if name not in dropped})
        for row in HyperParameters(rows)
    ]
    for (i, (row, left)), (j, (other, other_left)) in combinations(
        enumerate(trials), 2
    ):
        if left == other_left and row != other:
            differ = sorted(name for name in dropped if row[name] != other[name])
            raise ValueError(
                f"rows {i} and {j} differ only in {differ}, of models no loss uses"
            )
    return {name: column for name, column in rows.items() if name not in dropped}


def make_data() -> ImageData:
    split = make_split(  # 10 named classes, and 40 more merged into "other"
        "tiny-imagenet",
        keep=[f"{i:03d}" for i in range(10)],
        num_other=40,
        train_fraction=0.7,
    )
    return ImageData("tiny-imagenet", split)


def parse_args(argv: Sequence[str] | None = None) -> Namespace:
    """Exits on bad arguments. submit.sh also calls this before it queues a job."""
    parser = ArgumentParser(description="Run the pipeline on one task.")
    parser.add_argument("task", nargs="?", choices=TASKS, help="a YAML file here")
    parser.add_argument(
        "--sweep", choices=find_sweeps(), help="default: the YAML as written"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="TRIAL",
        help="a stopped trial's folder in runs/. Its data are not recorded, so "
        "make_data must be unchanged. On a GPU, one stopped in evaluate "
        "can't resume yet (R-05)",
    )
    args = parser.parse_args(argv)
    if args.resume is not None:
        if args.task is not None or args.sweep is not None:
            parser.error("--resume takes no task or sweep: the trial recorded them")
    elif args.task is None:
        parser.error("give a task, or a trial to --resume")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.resume is not None:
        resume_trial(args.resume, make_data())
        return

    config = load_config(TASKS[args.task])
    rows = None
    if args.sweep is not None:
        sweep = find_sweeps()[args.sweep]
        name = args.sweep.rpartition("/")[2]
        config, rows = for_sweep(config, name, sweep), sweep.rows
    check_mse_teacher(config, rows)
    kept = drop_unused(config, rows)
    if rows is not None:  # drop the sweep's settings for the models just dropped
        rows = drop_unused_columns(rows, config, kept)
    run_config(kept, make_data(), rows)


if __name__ == "__main__":
    main()
