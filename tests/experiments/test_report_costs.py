import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from experiments.pipeline.report.__main__ import build_report
from experiments.pipeline.report.outputs import (
    COSTS,
    cost_points,
    pareto_front,
    quality_vs_cost,
    results,
)
from experiments.pipeline.report.trials import load_trials
from tests.experiments.test_report import write_trial

DENSE = {"params_m": 11.0, "size_mb": 44.0, "gflops": 4.0}


def rename_config(run_dir: Path, old: str, new: str) -> None:
    record = run_dir / "experiment.json"
    text = record.read_text()
    assert old in text
    record.write_text(text.replace(old, new))


def front_of(figure: Figure, plot: int = 0) -> list[tuple[float, float]]:
    (line,) = [
        line for line in figure.axes[plot].lines if line.get_label() == "Pareto front"
    ]
    points = np.asarray(line.get_xydata())
    return [(float(x), float(y)) for x, y in points]


def test_pareto_front_by_hand() -> None:
    # (1, .5) cheapest; (2, .7) better; (2, .6) and (3, .7) lose to it on one axis;
    # (4, .9) best; (5, .8) loses on both; the repeated (4, .9) ties
    cost = pd.Series([1, 2, 2, 3, 4, 5, 4])
    quality = pd.Series([0.5, 0.7, 0.6, 0.7, 0.9, 0.8, 0.9])
    front = [True, True, False, False, True, False, True]
    assert list(pareto_front(cost, quality)) == front


@pytest.fixture
def students(tmp_path: Path) -> Path:
    """A dense student with two losses, the first with two seeds, and a smaller one."""
    root = tmp_path / "runs"
    for run, top1, seed, weight, latency in (
        ("t000_s0", 0.5, 0, 0.5, 2.0),
        ("t000_s1", 0.7, 1, 0.5, 6.0),
        ("t001_s0", 0.8, 0, 0.0, 3.0),
    ):
        cost = DENSE | {"latency_ms_median": latency, "throughput_img_s": 1e3 / latency}
        write_trial(root / "e1/t0" / run, [top1], seed=seed, weight=weight, cost=cost)
    small = root / "e1/t0/t002_s0"
    cost = {"params_m": 5.0, "size_mb": 20.0, "gflops": 1.0}
    cost |= {"latency_ms_median": 4.0, "throughput_img_s": 900.0}
    write_trial(small, [0.4], cost=cost)
    rename_config(small, "resnet18", "vit_ti")
    return root


def test_costs_are_pooled_over_the_same_student(students: Path) -> None:
    trials = load_trials(students)
    points = cost_points(trials, "eval/val/top1", "latency_ms_median")
    assert list(points["cost"]) == [3.0, 3.0, 4.0]  # median of 2, 6 and 3
    assert list(points["mean"]) == pytest.approx([0.6, 0.8, 0.4])
    assert points["std"].iloc[0] == pytest.approx(0.02**0.5)  # of 0.5 and 0.7
    assert points["std"].isna().tolist() == [False, True, True]
    assert list(points["count"]) == [2, 1, 1]


def test_front_follows_the_direction_of_each_axis(students: Path) -> None:
    trials = load_trials(students)
    plots = quality_vs_cost(trials)
    params, latency = plots["params_m"], plots["latency_ms_median"]
    speed = plots["throughput_img_s"]
    assert isinstance(params, Figure) and isinstance(latency, Figure)
    assert isinstance(speed, Figure)
    assert front_of(params) == [(5.0, 0.4), (11.0, 0.8)]
    assert front_of(latency) == [(3.0, 0.8)]  # vit_ti is slower and worse
    assert front_of(speed) == [(pytest.approx(1e3 / 3), 0.8), (900.0, 0.4)]
    trials["objective.goal"] = "min"
    lowest = quality_vs_cost(trials)["params_m"]
    assert isinstance(lowest, Figure)
    assert front_of(lowest) == [(5.0, 0.4)]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"widths":[8,16]', '"widths":[8,16],"weight_bits":8'),  # the student's
        ('"callbacks":{}', '"callbacks":{"prune":{"params":{"sparsity":0.5}}}'),
        ('"recipe":[', '"recipe":[{"quantise":{"bits":8}},'),
    ],
)
def test_a_compressed_student_is_not_pooled(tmp_path: Path, old: str, new: str) -> None:
    # Even if its size was measured as that of the dense one
    for run, latency in (("t000_s0", 2.0), ("t001_s0", 4.0)):
        cost = DENSE | {"latency_ms_median": latency}
        write_trial(tmp_path / "e1/t0" / run, [0.5], cost=cost)
    rename_config(tmp_path / "e1/t0/t001_s0", old, new)
    points = cost_points(load_trials(tmp_path), "eval/val/top1", "latency_ms_median")
    assert list(points["cost"]) == [2.0, 4.0]


def test_a_callback_setting_named_inputs_separates_students(tmp_path: Path) -> None:
    # Losses and metrics have inputs too, but do not change the student
    for run, sparsity in (("t000_s0", 0.5), ("t001_s0", 0.9)):
        cost = DENSE | {"latency_ms_median": sparsity}
        write_trial(tmp_path / "e1/t0" / run, [0.5], cost=cost)
        prune = f'{{"params":{{"inputs":["student"],"sparsity":{sparsity}}}}}'
        path = tmp_path / "e1/t0" / run
        rename_config(path, '"callbacks":{}', f'"callbacks":{{"prune":{prune}}}')
    points = cost_points(load_trials(tmp_path), "eval/val/top1", "latency_ms_median")
    assert list(points["cost"]) == [0.5, 0.9]


def test_different_flops_are_not_pooled(tmp_path: Path) -> None:
    for run, weight, gflops in (("t000_s0", 0.5, 4.0), ("t001_s0", 0.0, 1.0)):
        cost = {"gflops": gflops, "latency_ms_median": gflops}
        write_trial(tmp_path / "e1/t0" / run, [0.5], weight=weight, cost=cost)
    points = cost_points(load_trials(tmp_path), "eval/val/top1", "latency_ms_median")
    assert list(points["cost"]) == [4.0, 1.0]


def test_devices_have_separate_plots_of_timed_costs_only(students: Path) -> None:
    trials = load_trials(students)
    trials["device"] = ["L40", "A100", "L40", "L40"]
    plots = quality_vs_cost(trials)
    params, latency = plots["params_m"], plots["latency_ms_median"]
    assert isinstance(params, Figure) and isinstance(latency, Figure)
    assert [ax.get_title() for ax in params.axes] == ["e1"]
    assert [ax.get_title() for ax in latency.axes] == ["e1 on L40", "e1 on A100"]
    assert front_of(latency) == [(2.5, 0.8)]
    assert front_of(latency, 1) == [(6.0, pytest.approx(0.6))]  # over both seeds


def test_page_shows_each_cost_and_names_the_missing_ones(
    students: Path, tmp_path: Path
) -> None:
    write_trial(students / "e1/t0/t003_s0", [0.9], weight=1.0)  # not benchmarked
    index = build_report(students, tmp_path / "reports/e1")
    page = index.read_text()
    for cost in COSTS:
        drawn = "peak_mem" not in cost
        file = f"quality_vs_cost_{cost}.png"
        assert index.with_name(file).exists() == drawn
        assert (f'<img src="{file}"' in page) == drawn
        assert (f"<h3>{cost}</h3>\n<p>Skipped: no trial" in page) != drawn
    assert "Two trials have the same student if" in page
    figure = quality_vs_cost(load_trials(students))["params_m"]
    assert isinstance(figure, Figure)
    assert (
        figure.axes[0].get_title()
        == "e1 (1 configuration without this cost or a score not drawn)"
    )


def test_an_experiment_without_a_cost_is_named_not_drawn(tmp_path: Path) -> None:
    write_trial(tmp_path / "e1/t0/t000_s0", [0.5], cost=DENSE)
    write_trial(tmp_path / "e2/t0/t000_s0", [0.5], name="e2", cost={"params_m": 1.0})
    output = quality_vs_cost(load_trials(tmp_path))
    params, size, note = (
        output[k] for k in ("params_m", "size_mb", "Experiments not drawn")
    )
    assert isinstance(params, Figure) and isinstance(size, Figure)
    assert [ax.get_title() for ax in params.axes] == ["e1", "e2"]
    assert [ax.get_title() for ax in size.axes] == ["e1"]
    assert isinstance(note, str) and "size_mb (e2); gflops (e2)." in note
    # No setting varies, so the legend names the experiment
    assert "e1 (1 seed)" in size.axes[0].get_legend_handles_labels()[1]


def test_older_runs_without_an_objective_are_skipped(tmp_path: Path) -> None:
    write_trial(tmp_path / "a", [0.5], cost=DENSE)
    (tmp_path / "a/experiment.json").unlink()
    page = build_report(tmp_path, tmp_path / "reports/old").read_text()
    assert "No trial recorded its objective." in page


def test_similar_experiment_names_keep_their_own_files(tmp_path: Path) -> None:
    names = ["a/b", "a_b", "A_b", "a#b", "a?b", "50%"]
    for i, name in enumerate(names):
        write_trial(tmp_path / f"runs/x{i}/t0/t000_s0", [0.5], name=name)
    index = build_report(tmp_path / "runs", tmp_path / "reports/all")
    links = re.findall('href="([^"]+)"', index.read_text())
    assert [pd.read_csv(index.with_name(link))["name"][0] for link in links] == names
    assert len({link.lower() for link in links}) == len(names)
    assert not any(character in link for link in links for character in "/#?%")


def test_a_new_report_deletes_only_what_the_last_one_wrote(tmp_path: Path) -> None:
    report = tmp_path / "reports/x"
    for name in ("e1", "e2"):
        write_trial(tmp_path / f"runs/{name}/t0/t000_s0", [0.5], name=name, cost=DENSE)
    build_report(tmp_path / "runs", report)
    mine = report / "results_notes.csv"  # named like an output
    mine.write_text("mine")
    write_trial(tmp_path / "other/e1/t0/t000_s0", [0.5])
    build_report(tmp_path / "other", report)
    assert sorted(path.name for path in report.iterdir()) == [
        "index.html",
        "results_e1.csv",
        "results_notes.csv",
        "training_curves.png",
        "written_files.txt",
    ]
    assert mine.read_text() == "mine"


def test_an_edited_list_deletes_nothing_else(tmp_path: Path) -> None:
    write_trial(tmp_path / "runs/e1/t0/t000_s0", [0.5])
    report = tmp_path / "reports/x"
    build_report(tmp_path / "runs", report)
    (report / "sub.csv").mkdir()
    outside = tmp_path / "outside.csv"
    kept = [outside, report / "notes.md", report / "sub.csv/a.csv"]
    for path in kept:
        path.write_text("mine")
    (report / "stale.csv").symlink_to(outside)
    (report / "results_e1.csv").unlink()
    (report / "results_e1.csv").symlink_to(outside)  # not listed, but written to
    lines = ["../../outside.csv", str(outside), "", ".", "..", "notes.md", "sub.csv"]
    lines += ["sub.csv/a.csv", "stale.csv"]
    (report / "written_files.txt").write_text("\n".join(lines))
    build_report(tmp_path / "runs", report)
    assert [path.read_text() for path in kept] == ["mine"] * 3
    assert not (report / "stale.csv").is_symlink()
    assert not (report / "results_e1.csv").is_symlink()


@pytest.mark.parametrize(
    ("measured_on", "gpu", "device", "dtypes"),
    [
        ("cuda:0, float32", "L40", "L40", "float32"),
        ("cpu, float32, qint8", "L40", "cpu (Linux)", "float32, qint8"),
        ("cuda:1, float32", "L40", "cuda:1 (Linux)", "float32"),
        (None, "L40", "L40 (assumed)", None),  # an older run
        (None, None, "Linux (assumed)", None),
    ],
)
def test_costs_name_what_they_were_measured_on(
    tmp_path: Path,
    measured_on: str | None,
    gpu: str | None,
    device: str,
    dtypes: str | None,
) -> None:
    trial = tmp_path / "e1/t0/t000_s0"
    write_trial(trial, [0.5], cost=DENSE, measured_on=measured_on, gpu=gpu)
    (row,) = load_trials(tmp_path).to_dict("records")
    assert (row["device"], row["dtypes"]) == (device, dtypes)
    (shown,) = results(load_trials(tmp_path))["e1"].to_dict("records")
    assert (shown["device"], shown["dtypes"]) == (device, dtypes or "")


def test_the_same_student_at_two_dtypes_is_not_pooled(tmp_path: Path) -> None:
    for run, weight, latency, dtype in (
        ("t000_s0", 0.5, 2.0, "float32"),
        ("t001_s0", 0.0, 4.0, "float32"),
        ("t002_s0", 1.0, 9.0, "float16"),
    ):
        cost = DENSE | {"latency_ms_median": latency}
        on = f"cuda:0, {dtype}"
        path = tmp_path / "e1/t0" / run
        write_trial(path, [0.5], weight=weight, cost=cost, measured_on=on, gpu="L40")
    trials = load_trials(tmp_path)
    points = cost_points(trials, "eval/val/top1", "latency_ms_median", "L40")
    assert list(points["cost"]) == [3.0, 3.0, 9.0]


def test_seeds_measured_differently_have_no_single_cost(tmp_path: Path) -> None:
    def table(name: str, *measured_on: tuple[str, str]) -> pd.DataFrame:
        for seed, (on, gpu) in enumerate(measured_on):
            cost = DENSE | {"latency_ms_median": 2.0}
            path = tmp_path / name / f"t0/t000_s{seed}"
            write_trial(path, [0.5], seed=seed, cost=cost, measured_on=on, gpu=gpu)
        return results(load_trials(tmp_path / name))["e1"]

    latency, params = "benchmark/latency_ms_median mean", "benchmark/params_m mean"
    mixed = table("dtypes", ("cuda:0, float32", "L40"), ("cuda:0, float16", "L40"))
    (dtypes,) = mixed.to_dict("records")
    assert dtypes["dtypes"] == "float32; float16"
    assert dtypes["eval/val/top1 mean"] == 0.5
    assert pd.isna(dtypes[latency]) and pd.isna(dtypes[params])
    mixed = table("gpus", ("cuda:0, float32", "L40"), ("cuda:0, float32", "A100"))
    (gpus,) = mixed.to_dict("records")
    assert gpus["device"] == "L40; A100"
    assert pd.isna(gpus[latency]) and gpus[params] == 11.0

    trials = load_trials(tmp_path / "dtypes")
    points = cost_points(trials, "eval/val/top1", "latency_ms_median", "L40")
    assert points["cost"].isna().tolist() == [True]


def test_old_and_new_runs_are_drawn_apart(tmp_path: Path) -> None:
    cost = DENSE | {"latency_ms_median": 2.0}
    write_trial(tmp_path / "e1/t0/t000_s0", [0.5], cost=cost, gpu="L40")
    new = tmp_path / "e1/t0/t001_s0"
    on = "cuda:0, float32"
    write_trial(new, [0.6], weight=0.0, cost=cost, measured_on=on, gpu="L40")
    write_trial(tmp_path / "e1/t0/t002_s0", [0.7], weight=1.0)  # not benchmarked
    latency = quality_vs_cost(load_trials(tmp_path))["latency_ms_median"]
    assert isinstance(latency, Figure)
    note = " (1 configuration without this cost or a score not drawn)"
    assert [ax.get_title() for ax in latency.axes] == [
        f"e1 on L40 (assumed){note}",
        f"e1 on L40{note}",
    ]


def test_only_the_last_benchmark_of_a_trial_counts(tmp_path: Path) -> None:
    first, second = tmp_path / "e1/t0/t000_s0", tmp_path / "e1/t1/t000_s0"
    on = "cuda:0, float32"
    cost = DENSE | {"peak_mem_mb_b1": 100.0}
    stopped = "interrupted"
    write_trial(first, [0.5], cost=cost, measured_on=on, gpu="L40", status=stopped)
    write_trial(second, [0.6], first_epoch=1, resumed_from=first, gpu="A100")
    (row,) = load_trials(tmp_path).to_dict("records")
    assert (row["device"], row["benchmark/peak_mem_mb_b1"]) == ("L40", 100.0)

    on = "cpu, qint8"
    third = tmp_path / "e1/t2/t000_s0"
    cost = {"size_mb": 11.0}
    write_trial(
        third,
        [0.6],
        resumed_from=first,
        first_epoch=1,
        cost=cost,
        gpu="A100",
        measured_on=on,
    )
    row = load_trials(tmp_path).set_index("run").loc["e1/t2/t000_s0"]
    assert (row["device"], row["dtypes"]) == ("cpu (Linux)", "qint8")
    assert row["benchmark/size_mb"] == 11.0
    assert pd.isna(row["benchmark/peak_mem_mb_b1"])  # the GPU's


@pytest.mark.parametrize("name", ["written_files.txt", "index.html"])
@pytest.mark.parametrize("exists", [True, False])
def test_a_linked_report_file_leaves_its_target(
    tmp_path: Path, name: str, exists: bool
) -> None:
    write_trial(tmp_path / "runs/e1/t0/t000_s0", [0.5])
    report, target = tmp_path / "reports/x", tmp_path / "mine"
    build_report(tmp_path / "runs", report)
    if exists:
        target.write_text("mine")
    (report / name).unlink()
    (report / name).symlink_to(target)
    build_report(tmp_path / "runs", report)
    assert not (report / name).is_symlink()
    assert "results_e1.csv" in (report / name).read_text()
    assert target.exists() == exists
    assert not exists or target.read_text() == "mine"


def test_a_list_that_is_not_utf8_deletes_only_the_names_it_holds(
    tmp_path: Path,
) -> None:
    write_trial(tmp_path / "runs/e1/t0/t000_s0", [0.5])
    report = tmp_path / "reports/x"
    build_report(tmp_path / "runs", report)
    # How other ways to decode the line below would read it, or split it at 0x85
    kept = [report / name for name in ("a\ufffdb.csv", "ab.csv", "b.csv")]
    for path in [*kept, report / "stale.csv"]:
        path.write_text("mine")
    (report / "written_files.txt").write_bytes(b"a\x85b.csv\nstale.csv\n")
    build_report(tmp_path / "runs", report)
    assert [path.read_text() for path in kept] == ["mine"] * 3
    assert not (report / "stale.csv").exists()
    assert "results_e1.csv" in (report / "written_files.txt").read_text()
