import json
import statistics
from pathlib import Path

import pandas as pd
import pytest
import yaml

from experiments.pipeline.report.__main__ import build_report
from experiments.pipeline.report.outputs import results
from experiments.pipeline.report.trials import (
    history,
    latest_per_seed,
    load_trials,
    varying_settings,
)
from lwfm.core.config import ExperimentConfig
from lwfm.orchestration.runcontext import RunRecord
from lwfm.results.events import RunEvent, RunStatus
from lwfm.results.sinks import LocalFileSink

CONFIG = """
schema_version: 1
name: e1
seeds: [0, 1]
models:
  student:
    inputs: [inputs.image]
    outputs: [logits]
    deploy: true
    params: {name: resnet18, widths: [8, 16]}
losses:
  kd: {inputs: [student.logits, targets.class], params: {weight: 0.5, T: 4.0}}
metrics:
  top1: {inputs: [student.logits, targets.class]}
optimizer: {params: {lr: 0.1}}
objective: {metric: val/top1, goal: max}
training: {max_epochs: 2}
recipe:
  - fit: {train_split: train, val_split: val}
"""


def write_trial(
    run_dir: Path,
    top1: list[float],
    *,
    name: str = "e1",
    seed: int = 0,
    weight: float = 0.5,
    cost: dict[str, float] | None = None,
    status: RunStatus = "completed",
    first_epoch: int = 0,
    resumed_from: Path | None = None,
    max_steps: int | None = None,
    measured_on: str | None = None,
    gpu: str | None = None,
) -> None:
    """A run folder as a real trial leaves it, with one validation per epoch. Without
    `measured_on`, its costs are of an unknown device."""
    raw = yaml.safe_load(CONFIG)
    raw["name"], raw["training"]["max_steps"] = name, max_steps
    raw["losses"]["kd"]["params"]["weight"] = weight
    record = RunRecord(
        run_id=1,
        config=ExperimentConfig.model_validate(raw),
        seed=seed,
        completed_stages=["fit"],
        resumed_from=resumed_from,
    )
    sink = LocalFileSink(run_dir)
    (run_dir / "experiment.json").write_text(record.model_dump_json())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["environment"] |= {"cuda_device": gpu, "platform": "Linux"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    start = 10 * first_epoch
    sink.write(RunEvent("message", "trainer/settings", {}, step=start))
    for epoch, value in enumerate(top1, first_epoch + 1):
        sink.write(RunEvent("scalar", "train/loss/total", 1 / epoch, step=10 * epoch))
        sink.write(RunEvent("scalar", "train/epoch_seconds", 1.0, step=10 * epoch))
        sink.write(RunEvent("scalar", "eval/val/top1", value, step=10 * epoch))
    if measured_on is not None:
        sink.write(RunEvent("message", "benchmark/measured_on", measured_on))
    for metric, value in (cost or {}).items():
        sink.write(RunEvent("scalar", f"benchmark/{metric}", value))
    sink.write(RunEvent("status", "experiment/status", status))
    sink.close()


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """Two settings of e1, one with two seeds, plus a smoke run and a failed run."""
    root = tmp_path / "runs"
    write_trial(root / "e1/t0/t000_s0", [0.1, 0.5], cost={"params_m": 11.0})
    write_trial(root / "e1/t0/t000_s1", [0.2, 0.7], seed=1, cost={"params_m": 11.0})
    write_trial(root / "e1/t0/t001_s0", [0.3, 0.9], weight=0.0)
    write_trial(root / "smoke/t0/t000_s0", [0.0, 0.0], name="smoke")
    write_trial(root / "e1/t0/t001_s1", [0.4], seed=1, weight=0.0, status="failed")
    return root


def test_one_row_per_completed_trial(runs: Path) -> None:
    trials = load_trials(runs).set_index("run")
    assert list(trials.index) == [
        "e1/t0/t000_s0",
        "e1/t0/t000_s1",
        "e1/t0/t001_s0",
        "smoke/t0/t000_s0",
    ]
    assert list(trials["smoke"]) == [False, False, False, True]
    row = trials.loc["e1/t0/t000_s1"]
    assert (row["seed"], row["epochs"], row["eval/val/top1"]) == (1, 2, 0.7)
    assert (row["kd.weight"], row["student.widths"]) == (0.5, "[8, 16]")
    assert row["benchmark/params_m"] == 11.0
    assert pd.isna(trials.loc["e1/t0/t001_s0", "benchmark/params_m"])


def test_results_average_seeds_but_not_settings(runs: Path) -> None:
    trials = load_trials(runs).query("not smoke")
    assert varying_settings(trials) == ["kd.weight"]
    table = results(trials)["e1"].set_index("kd.weight")
    assert dict(table["seeds"]) == {0.5: 2, 0.0: 1}
    assert dict(table["epochs"]) == {0.5: 2, 0.0: 2}
    assert table.loc[0.5, "eval/val/top1 mean"] == pytest.approx(0.6)
    assert table.loc[0.5, "eval/val/top1 std"] == pytest.approx(
        statistics.stdev([0.5, 0.7])
    )
    assert pd.isna(table.loc[0.0, "eval/val/top1 std"])  # one seed has no spread


def test_results_count_seeds_that_lack_a_metric(tmp_path: Path) -> None:
    write_trial(tmp_path / "e1/t0/t000_s0", [0.5], cost={"params_m": 11.0})
    write_trial(tmp_path / "e1/t0/t000_s1", [0.5], seed=1)
    (row,) = results(load_trials(tmp_path))["e1"].to_dict("records")
    assert (row["seeds"], row["benchmark/params_m n"]) == (2, 1)


def test_a_repeated_seed_counts_once(tmp_path: Path) -> None:
    write_trial(tmp_path / "e1/t0/t000_s0", [0.1])
    write_trial(tmp_path / "e1/t1/t000_s0", [0.2])
    for time in ("t0", "t1"):  # t0 is newer, although t1 sorts last
        status = tmp_path / f"e1/{time}/t000_s0/status.json"
        day = {"t0": 2, "t1": 1}[time]
        status.write_text(f'{{"status": "completed", "updated_utc": "2026-01-0{day}"}}')
    assert list(latest_per_seed(load_trials(tmp_path))["run"]) == ["e1/t0/t000_s0"]


def test_a_resumed_trial_includes_the_run_it_carried_on(tmp_path: Path) -> None:
    first, second = tmp_path / "e1/t0/t000_s0", tmp_path / "e1/t1/t000_s0"
    # Killed in epoch 3, after the checkpoint of epoch 2 (step 20)
    write_trial(first, [0.1, 0.2, 0.9], status="interrupted", max_steps=40)
    with (first / "events.jsonl").open("a") as events:
        events.write('{"kind": "sca')
    elsewhere = Path("/cluster/runs/e1/t0/t000_s0")  # since copied to tmp_path
    write_trial(second, [0.3, 0.4], first_epoch=2, resumed_from=elsewhere, max_steps=40)
    top1 = history(second).query("name == 'eval/val/top1'")
    assert list(top1["step"]) == [10, 20, 30, 40]
    assert list(top1["value"]) == [0.1, 0.2, 0.3, 0.4]
    assert list(load_trials(tmp_path)["epochs"]) == [4]
    # The interrupted run is part of the completed one, not one more unfinished trial
    page = build_report(tmp_path, tmp_path / "reports/e1").read_text()
    assert "0 unfinished trials" in page and "missing" not in page


def test_a_resumed_trial_without_its_first_part_is_named(tmp_path: Path) -> None:
    gone = Path("/cluster/runs/e1/t0/t000_s0")
    trial = tmp_path / "e1/t1/t000_s0"
    write_trial(trial, [0.3, 0.4], first_epoch=2, resumed_from=gone, max_steps=40)
    page = build_report(tmp_path, tmp_path / "reports/e1").read_text()
    assert "e1/t1/t000_s0 is missing its first part" in page
    assert "Epochs: unknown" in page


@pytest.mark.parametrize("root", ["", "smoke_x", "smoke_x/t0", "smoke_x/t0/t000_s0"])
def test_smoke_is_found_from_any_folder_level(tmp_path: Path, root: str) -> None:
    write_trial(tmp_path / "smoke_x/t0/t000_s0", [0.5])  # its config is named e1
    assert list(load_trials(tmp_path / root)["smoke"]) == [True]


def test_runs_can_be_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "e1/t0/t000_s0"
    write_trial(first, [0.1], status="interrupted")
    write_trial(tmp_path / "e1/t1/t000_s0", [0.2], first_epoch=1, resumed_from=first)
    monkeypatch.chdir(tmp_path / "e1/t1")
    assert list(load_trials(Path("."))["missing_parent"]) == [None]


def test_whole_number_settings_match_as_int_or_float(tmp_path: Path) -> None:
    write_trial(tmp_path / "e1/t0/t000_s0", [0.4], weight=1)
    write_trial(tmp_path / "e1/t0/t000_s1", [0.6], seed=1, weight=1.0)
    (row,) = results(load_trials(tmp_path))["e1"].to_dict("records")
    assert (row["seeds"], row["eval/val/top1 mean"]) == (2, pytest.approx(0.5))


def test_each_experiment_has_a_table_of_its_own_settings(tmp_path: Path) -> None:
    for name in ("e1", "e2"):
        write_trial(tmp_path / f"{name}/t0/t000_s0", [0.4], name=name)
    write_trial(tmp_path / "e2/t0/t001_s0", [0.4], name="e2", weight=0.0)
    index = build_report(tmp_path, tmp_path / "reports/all")
    e1, e2 = (pd.read_csv(index.with_name(f"results_{n}.csv")) for n in ("e1", "e2"))
    assert "kd.weight" not in e1 and list(e2["kd.weight"]) == [0.5, 0.0]


def test_older_runs_without_a_config_are_never_averaged(tmp_path: Path) -> None:
    for folder in ("a", "b"):
        write_trial(tmp_path / folder, [0.5])
        (tmp_path / folder / "experiment.json").unlink()
    index = build_report(tmp_path, tmp_path / "reports/old")
    for folder in ("a", "b"):
        table = pd.read_csv(index.with_name(f"results_{folder}.csv"))
        assert list(table["seeds"]) == [1]
    assert "Epochs: unknown" in index.read_text()


def test_report_leaves_smoke_runs_out_unless_asked(runs: Path, tmp_path: Path) -> None:
    index = build_report(runs, tmp_path / "reports/e1")
    assert sorted(path.name for path in index.parent.iterdir()) == [
        "index.html",
        "quality_vs_cost_params_m.png",
        "results_e1.csv",
        "training_curves.png",
        "written_files.txt",
    ]
    page = index.read_text()
    assert "Seeds per configuration: 1 to 2. Epochs: 2." in page
    assert "1 smoke trial, 0 older repeats" in page and "1 unfinished trial." in page
    assert "WARNING" not in page
    assert list(pd.read_csv(index.with_name("results_e1.csv"))["name"]) == ["e1", "e1"]

    page = build_report(runs, tmp_path / "reports/all", smoke=True).read_text()
    assert "WARNING: includes 1 smoke trial" in page


def test_report_needs_a_trial(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no completed trials"):
        build_report(tmp_path, tmp_path / "reports/none")
    write_trial(tmp_path / "smoke/t0/t000_s0", [0.0], name="smoke")
    with pytest.raises(SystemExit, match="--smoke"):
        build_report(tmp_path, tmp_path / "reports/none")
