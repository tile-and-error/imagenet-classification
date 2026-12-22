"""The tables and plots of a report. To add one, write a function from the trials
table (its columns are listed in trials.py) to a DataFrame (or several, by
name), saved as CSV, or a Figure, saved as PNG. Then add it to OUTPUTS. Its docstring
is shown on the page.

Give each table `seeds`, `epochs` and `smoke` columns. Figures get theirs as a title.
"""

from collections.abc import Callable

import pandas as pd
from matplotlib.figure import Figure, SubFigure

from experiments.pipeline.report.trials import history, varying_settings


def results(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Final metrics of each configuration: mean and sample standard deviation over
    seeds (none for one seed). An "n" column appears if some seeds lack a metric. One
    table per experiment."""
    experiments = trials.groupby("name", sort=False)
    return {str(name): results_table(group) for name, group in experiments}


def results_table(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration."""
    measured = trials.dropna(axis="columns", how="all").columns
    quality = [column for column in measured if column.startswith("eval/")]
    cost = [column for column in measured if column.startswith("benchmark/")]
    settings = varying_settings(trials)
    rows = []
    for _, seeds in trials.groupby("config", sort=False):
        first = seeds.iloc[0]
        row = {"name": first["name"], **first[settings]}
        row |= {"seeds": len(seeds), "epochs": first["epochs"], "smoke": first["smoke"]}
        for metric in quality + cost:
            row[f"{metric} mean"] = seeds[metric].mean()
            row[f"{metric} std"] = seeds[metric].std()
            if 0 < seeds[metric].count() < len(seeds):
                row[f"{metric} n"] = seeds[metric].count()
        row["device"] = ", ".join(seeds["device"].unique())
        rows.append(row)
    return pd.DataFrame(rows)


def training_curves(trials: pd.DataFrame) -> Figure:
    """Training loss and validation metrics during training: the mean over seeds, in a
    band of one standard deviation. One row of plots per experiment."""
    experiments = list(trials.groupby("name", sort=False))
    figure = Figure(figsize=(16, 4 * len(experiments)), layout="constrained")
    rows = figure.subfigures(len(experiments), squeeze=False)[:, 0]
    for row, (name, group) in zip(rows, experiments, strict=True):
        row.suptitle(str(name))
        draw_curves(row, group)
    return figure


def draw_curves(figure: SubFigure, trials: pd.DataFrame) -> None:
    """One plot per metric, one line per configuration."""
    curves = pd.concat(
        [
            history(path).assign(config=config)
            for path, config in zip(trials["path"], trials["config"], strict=True)
        ]
    ).dropna(subset="step")
    shown = [
        name
        for name in curves["name"].unique()
        if name == "train/loss/total" or name.startswith("eval/")
    ]
    if len(shown) == 0:
        return
    axes = figure.subplots(1, len(shown), squeeze=False)[0]
    settings = varying_settings(trials)
    for i, (config, seeds) in enumerate(trials.groupby("config", sort=False)):
        values = seeds.iloc[0][settings].dropna()
        label = ", ".join(f"{address}={value}" for address, value in values.items())
        label += f" ({plural(len(seeds), 'seed')})"
        style = {
            "color": f"C{i % 10}",
            "linestyle": ["-", "--", ":", "-."][i // 10 % 4],
        }
        for ax, name in zip(axes, shown, strict=True):
            points = curves[(curves["config"] == config) & (curves["name"] == name)]
            line = points.groupby("step")["value"].agg(["mean", "std"])
            steps, mean, std = line.index, line["mean"], line["std"]
            marker = "." if len(steps) <= 50 else None
            ax.plot(steps, mean, marker=marker, label=label, **style)
            band = mean - std, mean + std  # NaN, so not drawn, for one seed
            ax.fill_between(steps, *band, color=style["color"], alpha=0.2)
    for ax, name in zip(axes, shown, strict=True):
        ax.set(xlabel="step", title=name)
        ax.grid(alpha=0.3)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="small")


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


type Output = pd.DataFrame | dict[str, pd.DataFrame] | Figure

OUTPUTS: dict[str, Callable[[pd.DataFrame], Output]] = {
    "results": results,
    "training_curves": training_curves,
}
