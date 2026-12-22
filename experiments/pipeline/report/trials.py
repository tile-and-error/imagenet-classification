"""Reads run folders into one table. Its columns are

    run, path, name, seed, epochs, smoke, finished
    device, dtypes      what the costs were measured on, and the weights' dtypes. Blank
                        without costs. Older runs recorded neither: their device is that
                        of the machine, marked "(assumed)", and their dtypes are blank
    missing_parent      the run it was resumed from, if that folder is not there
    config              the settings as text: equal for trials that differ only by seed
    student             likewise, but only settings that may change the deployed model
    <entry>.<param>     settings, by the addresses sweeps use: kd.weight, optimizer.lr
    eval/<split>/<m>    final quality metrics
    benchmark/<m>       cost metrics, if the run measured any
    train/<m>           last logged training values

Settings hold a "." and metrics a "/". A value a trial lacks is NaN.
"""

import json
from pathlib import Path

import pandas as pd

from lwfm.results.runs import completed_runs, run_status
from lwfm.results.sinks import flatten

type Setting = str | int | float | bool
type Json = Setting | None | list[Json] | dict[str, Json]

# Benchmark metrics that are counted, not timed: the same on every device and repeat
EXACT_COSTS = ("params_m", "size_mb", "gflops")
MEASURED_ON = "benchmark/measured_on"  # a message, e.g. "cuda:0, float32, qint8"


def load_trials(root: Path) -> pd.DataFrame:
    """One row per completed trial anywhere under root, smoke runs included."""
    root = root.resolve()
    return pd.DataFrame([_trial(root, run["run"]) for run in completed_runs(root)])


def count_unfinished(root: Path, completed: pd.DataFrame) -> int:
    """Trials that failed, stopped or are still running, apart from those that a
    completed trial carried on."""
    resumed = {parent for path in completed["path"] for parent in _ancestors(path)}
    folders = {status.parent for status in root.resolve().rglob("status.json")}
    return sum(run_status(folder) != "completed" for folder in folders - resumed)


def latest_per_seed(trials: pd.DataFrame) -> pd.DataFrame:
    """Drops all but the newest of the trials with the same settings and seed, so a
    repeated or copied run does not count as another seed."""
    newest_last = trials.sort_values("finished", kind="stable")
    return newest_last.drop_duplicates(["config", "seed"], keep="last").sort_index()


def varying_settings(trials: pd.DataFrame) -> list[str]:
    """The settings that tell these trials apart."""
    known = trials[trials["seed"].notna()]  # older runs did not record settings
    settings = [column for column in trials if "." in column]
    return [s for s in settings if sum(~known.duplicated(s)) > 1]


def same_student(trials: pd.DataFrame) -> list[str]:
    """The columns on which trials of the same student agree."""
    # The costs catch what settings do not record, e.g. another image size
    exact = [f"benchmark/{metric}" for metric in EXACT_COSTS]
    known = [column for column in exact if column in trials]
    return ["device", "dtypes", "student", *known]


def one_value(seeds: pd.DataFrame, cost: str) -> bool:
    """Whether a cost can be summarised over these trials: not if they were measured at
    different dtypes or, for a timed cost, on different devices."""
    same = ["dtypes"] if cost in EXACT_COSTS else ["dtypes", "device"]
    return all(seeds[column].nunique() <= 1 for column in same)


def history(run_dir: Path) -> pd.DataFrame:
    """Every scalar a trial logged, in order, as columns name, step and value. The
    step is NaN for a stage after training. Includes the runs it was resumed from."""
    return _scalars(_events(run_dir))


def _scalars(events: pd.DataFrame) -> pd.DataFrame:
    scalars = events.loc[events["kind"] == "scalar", ["name", "step", "value"]]
    return scalars.astype({"value": float}).reset_index(drop=True)


def _events(run_dir: Path) -> pd.DataFrame:
    """Every event of a trial and the runs it was resumed from, in order, with the
    folder each came from as `path`."""
    lines = (run_dir / "events.jsonl").read_text().splitlines(keepends=True)
    # A killed run may end part-way through a line
    events = [json.loads(line) for line in lines if line.endswith("\n")]
    table = pd.DataFrame(
        [(e["kind"], e["name"], e["step"], e["value"], run_dir) for e in events],
        columns=["kind", "name", "step", "value", "path"],
    ).astype({"step": float, "value": object})

    parents = _ancestors(run_dir)
    if len(parents) == 0 or not _has_run(parents[0]):
        return table
    earlier = _events(parents[0])
    starts = [e["step"] for e in events if e["name"] == "trainer/settings"]
    if len(starts) > 0:  # training carried on from here: later steps were run again
        earlier = earlier.drop(earlier.index[earlier["step"] > starts[0]])
    return pd.concat([earlier, table], ignore_index=True)


def _last_benchmark(events: pd.DataFrame) -> pd.DataFrame:
    """Drops the costs from before the last benchmark, which may be of another model on
    another device."""
    starts = events.index[events["name"] == MEASURED_ON]
    if len(starts) == 0:
        return events
    is_cost = events["name"].str.startswith("benchmark/")
    return events.drop(events.index[is_cost & (events.index < starts[-1])])


def _measured_on(events: pd.DataFrame) -> dict[str, str | None]:
    """The device and dtypes of the trial's last benchmark."""
    benchmark = events[events["name"].str.startswith("benchmark/")]
    if len(benchmark) == 0:
        return {"device": None, "dtypes": None}
    first, last = benchmark.iloc[0], benchmark.iloc[-1]
    # Of the run that measured it: a resumed trial may have changed machine
    manifest = json.loads((last["path"] / "manifest.json").read_text())
    machine = manifest["environment"]
    gpu, platform = machine["cuda_device"], machine["platform"]
    if first["name"] != MEASURED_ON:
        return {"device": f"{gpu or platform} (assumed)", "dtypes": None}
    device, _, dtypes = first["value"].partition(", ")
    # The manifest names only the first GPU
    named = gpu if device == "cuda:0" else f"{device} ({platform})"
    return {"device": named, "dtypes": dtypes}


def _trial(root: Path, run: str) -> dict[str, Setting | Path | None]:
    run_dir = root / run
    events = _last_benchmark(_events(run_dir))
    scalars = _scalars(events)
    missing = [p.as_posix() for p in _ancestors(run_dir) if not _has_run(p)]
    row: dict[str, Setting | Path | None] = {
        "run": run,
        "path": run_dir,
        "name": run,
        "seed": None,
        "epochs": None,
        "missing_parent": missing[0] if len(missing) > 0 else None,
        **_measured_on(events),
        "finished": json.loads((run_dir / "status.json").read_text())["updated_utc"],
        "config": run,  # unknown for older runs, so they are never averaged
        "student": run,
    }
    record_file = run_dir / "experiment.json"
    if record_file.exists():
        record = json.loads(record_file.read_text())
        name, training = record["config"]["name"], record["config"]["training"]
        settings = _settings(record["config"])
        if training["max_steps"] is None:  # completed, so it trained for all of them
            epochs = training["max_epochs"]
        elif len(missing) > 0:
            epochs = None  # the missing run's epochs can't be counted
        else:
            epochs = int((scalars["name"] == "train/epoch_seconds").sum())
        row |= {
            "name": name,
            "seed": record["seed"],
            "epochs": epochs,
            "config": f"{name} {_key(settings)}",
            "student": _key(_settings(_student_config(record["config"]))),
            **settings,
        }
    # The root may be a <time> folder or a trial, below the folder that says smoke
    folders = "/".join(run_dir.parts[-3:])
    row["smoke"] = "smoke" in f"{folders} {run} {row['name']}"
    # In order, so the last value of each name is kept
    return row | dict(zip(scalars["name"], scalars["value"], strict=True))


def _key(settings: dict[str, Setting]) -> str:
    # YAML may hold 1 in one file and 1.0 in another
    same_type = json.loads(json.dumps(settings), parse_int=float)
    return json.dumps(same_type, sort_keys=True)


def _student_config(config: dict[str, Json]) -> dict[str, Json]:
    """The config without what is known not to change the deployed model, so that a new
    way to compress it separates trials by default."""
    models = config["models"]
    assert isinstance(models, dict)
    kept: dict[str, Json] = {}
    for name, model in models.items():
        if isinstance(model, dict) and model["deploy"]:
            kept[name] = model
            source = model.get("ema_of")  # an average has its source's architecture
            if isinstance(source, str):
                kept[source] = models[source]
    ignored = {"losses", "metrics", "optimizer", "scheduler", "objective", "training"}
    rest = {section: v for section, v in config.items() if section not in ignored}
    rest["models"] = kept
    return rest


def _settings(config: dict[str, Json]) -> dict[str, Setting]:
    """The config by address. Unset (null) options are left out, so an option added to
    the schema later does not separate old trials from new ones."""
    entries: dict[str, Json] = {}
    for section, value in config.items():
        if section == "recipe":
            entries["recipe"] = {"stages": value}
        elif isinstance(value, dict):
            named = section in ("models", "losses", "metrics", "callbacks")
            entries |= value if named else {section: value}
    addressed: dict[str, Json] = {}
    for name, entry in entries.items():
        if isinstance(entry, dict):
            params = entry.get("params")
            fields = {k: v for k, v in entry.items() if k != "params"}
            addressed[name] = fields | (params if isinstance(params, dict) else {})
    return {
        address: value if isinstance(value, str | int | float) else json.dumps(value)
        for address, value in flatten(addressed).items()
        if value is not None
    }


def _ancestors(run_dir: Path) -> list[Path]:
    """The runs a trial was resumed from, newest first. If one is missing, it is the
    last."""
    record_file = run_dir / "experiment.json"
    if not record_file.exists():
        return []
    recorded = json.loads(record_file.read_text())["resumed_from"]
    if recorded is None:
        return []
    # Both are <name>/<time>/<trial>, which still holds after copying from the cluster
    parent = run_dir.parents[1].joinpath(*Path(recorded).parts[-2:])
    return [parent, *_ancestors(parent)]


def _has_run(run_dir: Path) -> bool:
    return (run_dir / "events.jsonl").exists()
