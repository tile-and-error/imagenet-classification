"""Reads run folders into one table. Its columns are

    run, path, name, seed, epochs, smoke, device, finished
    config              the settings as text: equal for trials that differ only by seed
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


def load_trials(root: Path) -> pd.DataFrame:
    """One row per completed trial anywhere under root, smoke runs included."""
    return pd.DataFrame([_trial(root, run["run"]) for run in completed_runs(root)])


def count_unfinished(root: Path) -> int:
    """Trials that failed, stopped or are still running."""
    folders = [status.parent for status in root.rglob("status.json")]
    return sum(run_status(folder) != "completed" for folder in folders)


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


def history(run_dir: Path) -> pd.DataFrame:
    """Every scalar a trial logged, in order, as columns name, step and value. The
    step is NaN for a stage after training. Includes the runs it was resumed from."""
    lines = (run_dir / "events.jsonl").read_text().splitlines(keepends=True)
    # A killed run may end part-way through a line
    events = [json.loads(line) for line in lines if line.endswith("\n")]
    scalars = pd.DataFrame(
        [(e["name"], e["step"], e["value"]) for e in events if e["kind"] == "scalar"],
        columns=["name", "step", "value"],
    ).astype({"step": float, "value": float})

    parent = _resumed_from(run_dir)
    if parent is None:
        return scalars
    earlier = history(parent)
    starts = [e["step"] for e in events if e["name"] == "trainer/settings"]
    if len(starts) > 0:  # training carried on from here: later steps were run again
        earlier = earlier.drop(earlier.index[earlier["step"] > starts[0]])
    return pd.concat([earlier, scalars], ignore_index=True)


def _trial(root: Path, run: str) -> dict[str, Setting | Path | None]:
    run_dir = root / run
    environment = json.loads((run_dir / "manifest.json").read_text())["environment"]
    scalars = history(run_dir)
    row: dict[str, Setting | Path | None] = {
        "run": run,
        "path": run_dir,
        "name": run,
        "seed": None,
        "epochs": None,
        "device": environment["cuda_device"] or environment["platform"],
        "finished": json.loads((run_dir / "status.json").read_text())["updated_utc"],
        "config": run,  # unknown for older runs, so they are never averaged
    }
    record_file = run_dir / "experiment.json"
    if record_file.exists():
        record = json.loads(record_file.read_text())
        name, training = record["config"]["name"], record["config"]["training"]
        settings = _settings(record_file)
        row |= {
            "name": name,
            "seed": record["seed"],
            # A completed run without max_steps trained for all of its epochs
            "epochs": (
                training["max_epochs"]
                if training["max_steps"] is None
                else int((scalars["name"] == "train/epoch_seconds").sum())
            ),
            "config": f"{name} {json.dumps(settings, sort_keys=True)}",
            **settings,
        }
    row["smoke"] = "smoke" in f"{root.resolve().name}/{run} {row['name']}"
    # In order, so the last value of each name is kept
    return row | dict(zip(scalars["name"], scalars["value"], strict=True))


def _settings(record_file: Path) -> dict[str, Setting]:
    """The config by address. Unset (null) options are left out, so an option added to
    the schema later does not separate old trials from new ones."""
    entries = {}
    for section, value in json.loads(record_file.read_text())["config"].items():
        if section in ("models", "losses", "metrics", "callbacks"):
            entries |= value
        elif section == "recipe":
            entries["recipe"] = {"stages": value}
        elif isinstance(value, dict):  # optimizer, scheduler, objective, training
            entries[section] = value
    addressed = {
        name: {k: v for k, v in entry.items() if k != "params"}
        | entry.get("params", {})
        for name, entry in entries.items()
    }
    return {
        address: value if isinstance(value, str | int | float) else json.dumps(value)
        for address, value in flatten(addressed).items()
        if value is not None
    }


def _resumed_from(run_dir: Path) -> Path | None:
    record_file = run_dir / "experiment.json"
    if not record_file.exists():
        return None
    recorded = json.loads(record_file.read_text())["resumed_from"]
    if recorded is None:
        return None
    # Both are <name>/<time>/<trial>, which still holds after copying from the cluster
    parent = run_dir.parents[1].joinpath(*Path(recorded).parts[-2:])
    return parent if (parent / "events.jsonl").exists() else None
