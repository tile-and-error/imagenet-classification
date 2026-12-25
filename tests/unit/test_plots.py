from pathlib import Path

import torch
from matplotlib.axes import Axes

from lwfm.results.curves import ConfusionMatrix, Lines, PRCurve, ROCCurve
from lwfm.results.events import RunEvent
from lwfm.results.plots import PlotSink
from lwfm.results.router import OutputRouter
from lwfm.training import Trainer

from conftest import accuracy, confusion, fit, is_png


def png_names(plot_dir: Path) -> list[str]:
    paths = sorted(plot_dir.glob("*.png"))
    assert all(is_png(path) for path in paths)
    return [path.name for path in paths]


def test_scalars_and_curves_become_one_png_each(tmp_path: Path) -> None:
    sink = PlotSink(tmp_path / "plots")
    for step, loss in enumerate([1.0, 0.5, 0.25], start=1):
        sink.write(
            RunEvent("scalar", "train/loss/total", torch.tensor(loss), step=step)
        )
    roc = ROCCurve([0.0, 0.5, 1.0], [0.0, 0.9, 1.0], 0.7)
    sink.write(RunEvent("table", "eval/val/roc", roc))
    # A table is drawn when it arrives; the scalars only once they are all in
    assert png_names(tmp_path / "plots") == ["eval_val_roc.png"]
    sink.close()
    assert png_names(tmp_path / "plots") == ["eval_val_roc.png", "train_loss_total.png"]
    assert sink.scalar_series["train/loss/total"] == [(1, 1.0), (2, 0.5), (3, 0.25)]


def test_events_that_cannot_be_plotted_are_ignored(tmp_path: Path) -> None:
    sink = PlotSink(tmp_path)
    sink.write(RunEvent("scalar", "eval/test/top1", 0.9))  # no step
    sink.write(RunEvent("table", "per_class", [[0, 0.9], [1, 0.8]]))  # no draw
    sink.write(RunEvent("table", "columns", {"x": [0.0, 1.0], "y": [1.0, 2.0]}))
    sink.write(RunEvent("message", "note", "hello"))
    sink.close()
    assert png_names(tmp_path) == []


def test_curve_types_are_drawn(tmp_path: Path) -> None:
    sink = PlotSink(tmp_path)
    sink.write(
        RunEvent("table", "roc", ROCCurve([0.0, 0.2, 1.0], [0.0, 0.8, 1.0], 0.8))
    )
    sink.write(RunEvent("table", "pr", PRCurve([0.5, 1.0], [1.0, 0.0], 0.5)))
    confusion = ConfusionMatrix([[5, 1], [2, 4]], ["cat", "dog"])
    sink.write(RunEvent("table", "confusion", confusion))
    lines = Lines({"epoch": [1, 2], "top1": [0.5, 0.7], "top5": [0.8, 0.9]})
    sink.write(RunEvent("table", "accuracy", lines))
    sink.close()
    assert png_names(tmp_path) == [
        "accuracy.png",
        "confusion.png",
        "pr.png",
        "roc.png",
    ]


def test_a_table_with_a_draw_method_draws_itself(tmp_path: Path) -> None:
    class Dots:
        def draw(self, axes: Axes) -> None:
            axes.scatter([0, 1], [1, 0])

    sink = PlotSink(tmp_path)
    sink.write(RunEvent("table", "eval/val/dots", Dots(), step=5))
    assert png_names(tmp_path) == ["eval_val_dots_step5.png"]


def test_each_validation_step_keeps_its_own_table_plot(tmp_path: Path) -> None:
    sink = PlotSink(tmp_path)
    for step in [100, 200]:
        roc = ROCCurve([0.0, 1.0], [0.0, 1.0], 0.5)
        sink.write(RunEvent("table", "eval/val/roc", roc, step=step))
    assert png_names(tmp_path) == [
        "eval_val_roc_step100.png",
        "eval_val_roc_step200.png",
    ]


def test_close_is_safe_to_call_twice(tmp_path: Path) -> None:
    sink = PlotSink(tmp_path)
    sink.close()
    sink.close()


def test_a_training_run_plots_its_curves_at_each_validation(tmp_path: Path) -> None:
    with OutputRouter(PlotSink(tmp_path)) as sink:
        trainer = Trainer(
            device="cpu", max_steps=4, val_every_n_steps=2, curves_every_n_validations=1
        )
        fit(trainer, 4, metrics=accuracy(), curves=[confusion()], sink=sink)
    assert {"eval_val_confusion_step2.png", "eval_val_confusion_step4.png"} <= set(
        png_names(tmp_path)
    )
