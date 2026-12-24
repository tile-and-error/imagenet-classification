"""The tables and plots of a report. To add one, write a function from the trials
table (its columns are listed in trials.py) to a DataFrame, saved as CSV, a Figure,
saved as PNG, or a note. To return several, use a dict from heading to each. Then add
the function to OUTPUTS. Its docstring is shown on the page.

Give each table `seeds`, `epochs` and `smoke` columns. Figures get theirs as a title.
"""

from collections.abc import Callable, Mapping

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from experiments.pipeline.report.trials import (
    EXACT_COSTS,
    history,
    same_student,
    varying_settings,
)

COSTS = {  # benchmark metric -> axis label
    "params_m": "parameters (millions)",
    "size_mb": "size (MB)",
    "gflops": "GFLOPs for one image",
    "throughput_img_s": "throughput (images/s, higher is better)",
    "latency_ms_median": "median latency of one image (ms)",
    "peak_mem_mb_b1": "peak GPU memory at batch 1 (MB)",
    "peak_mem_mb_b64": "peak GPU memory at batch 64 (MB)",
    "peak_mem_mb_best": "peak GPU memory at the fastest batch size (MB)",
}

# To be drawn against a cost
NEEDED = "a score and a single value of this cost (see dtypes in results)"


def results(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Final metrics of each configuration, one table per experiment. Shows the mean and
    sample standard deviation over seeds (none for one seed). An "n" column appears if
    some seeds lack a metric.

    `device` is what the costs were measured on, and `dtypes` those of the weights. A
    cost is blank if its seeds differ in dtypes or, unless it is parameters, size or
    FLOPs, in device. Those three are averaged over seeds with and without recorded
    dtypes."""
    experiments = trials.groupby("name", sort=False)
    return {str(name): results_table(group) for name, group in experiments}


def results_table(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration."""
    measured = trials.dropna(axis="columns", how="all").columns
    quality = [column for column in measured if column.startswith("eval/")]
    cost = [column for column in measured if column.startswith("benchmark/")]
    settings = varying_settings(trials)
    rows = []
    exact = [f"benchmark/{metric}" for metric in EXACT_COSTS]
    for _, seeds in trials.groupby("config", sort=False):
        first = seeds.iloc[0]
        same_dtypes = seeds["dtypes"].nunique() <= 1
        same_device = seeds["device"].nunique() <= 1
        row = {"name": first["name"], **first[settings]}
        row |= {"seeds": len(seeds), "epochs": first["epochs"], "smoke": first["smoke"]}
        for metric in quality + cost:
            values = seeds[metric]
            comparable = same_dtypes and (same_device or metric in exact)
            if metric in cost and not comparable:
                values = values.iloc[:0]
            row[f"{metric} mean"] = values.mean()
            row[f"{metric} std"] = values.std()
            if 0 < values.count() < len(seeds):
                row[f"{metric} n"] = values.count()
        for column in ("device", "dtypes"):
            row[column] = "; ".join(seeds[column].dropna().unique())
        rows.append(row)
    return pd.DataFrame(rows)


def training_curves(trials: pd.DataFrame) -> Figure:
    """Training loss and validation metrics during training, one row of plots per
    experiment. Lines are means over seeds, in a band of one standard deviation."""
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
        label = config_label(seeds, settings)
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


def quality_vs_cost(trials: pd.DataFrame) -> dict[str, Figure | str]:
    """Quality against each cost, with one point per configuration and one plot per
    experiment, and per device if the cost depends on it. Quality is the mean of the
    experiment's objective over seeds, with one sample standard deviation as the error
    bar (none for one seed). Ringed points are on the Pareto front, so no other point in
    the plot is at least as good on both axes and better on one. It compares means, so a
    gap smaller than the error bars may be noise. Older runs that did not record their
    objective are left out.

    Each cost is the median over all trials of the same student in the experiment, as
    their timings differ only by noise. Two trials have the same student if they were
    measured on the same device with weights of the same dtypes, have equal parameters,
    size and FLOPs, and agree on every setting except those of the losses, metrics,
    optimizer, scheduler, objective, training and models that are not deployed. A
    quantised or pruned version is therefore another student, whether the deployed
    model, a callback or the recipe sets it. A configuration whose seeds were measured
    at different dtypes has no single cost, so it is not drawn."""
    objective = ["objective.metric", "objective.goal"]
    if not set(objective) <= set(trials.columns):  # only runs without settings
        return {"Skipped": "No trial recorded its objective."}
    experiments = list(trials.groupby(["name", *objective], sort=False))

    output: dict[str, Figure | str] = {}
    empty = []
    for cost, label in COSTS.items():
        plots, unmeasured = [], []
        for _, group in experiments:
            name, metric, goal = group.iloc[0][["name", *objective]]
            devices = list(group["device"].dropna().unique())
            split = cost not in EXACT_COSTS and len(devices) > 0
            for device in devices if split else [None]:
                points = cost_points(group, f"eval/{metric}", cost, device)
                title = str(name) if device is None else f"{name} on {device}"
                if points["cost"].count() == 0:
                    unmeasured.append(title)
                else:
                    plots.append((title, metric, goal, group, points))
        if len(plots) == 0:
            output[cost] = f"Skipped: no configuration has {NEEDED}."
            continue
        if len(unmeasured) > 0:
            empty.append(f"{cost} ({', '.join(unmeasured)})")
        figure = Figure(figsize=(16, 4.5 * len(plots)), layout="constrained")
        rows = figure.subplots(len(plots), squeeze=False)[:, 0]
        for ax, (title, metric, goal, group, points) in zip(rows, plots, strict=True):
            draw_front(ax, group, points, cost, goal)
            missing = points["cost"].isna().sum()
            if missing > 0:
                left_out = plural(missing, "configuration")
                title += f" ({left_out} not drawn, without {NEEDED})"
            ax.set(title=title, xlabel=label, ylabel=metric)
        output[cost] = figure
    if len(empty) > 0:
        output["Experiments not drawn"] = (
            f"No configuration of these has {NEEDED}: {'; '.join(empty)}."
        )
    return output


def cost_points(
    trials: pd.DataFrame, quality: str, cost: str, device: str | None = None
) -> pd.DataFrame:
    """Quality (mean, std and count over seeds) and pooled cost of each configuration in
    one experiment. The cost is NaN if not measured, or at several dtypes. `device`
    leaves out configurations measured only on others."""
    column = f"benchmark/{cost}"
    trials = trials.reindex(columns=trials.columns.union([quality, column], sort=False))
    measured = trials
    if device is not None:
        never = trials.groupby("config")["device"].transform("count") == 0
        measured = trials[(trials["device"] == device) | never]
    # The median of equal values is exactly that value, unlike their mean, so equal
    # costs stay tied
    pools = measured.groupby(same_student(trials), dropna=False, sort=False)
    pooled = measured.assign(cost=pools[column].transform("median"))
    rows = {}
    for config, group in pooled.groupby("config", sort=False):
        scores = trials.loc[trials["config"] == config, quality]
        dtypes = trials.loc[trials["config"] == config, "dtypes"]
        known = scores.count() > 0 and dtypes.nunique() <= 1
        cost_or_nan = group["cost"].median() if known else float("nan")
        rows[config] = {
            "mean": scores.mean(),
            "std": scores.std(),
            "count": scores.count(),
            "cost": cost_or_nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def pareto_front(cost: pd.Series, quality: pd.Series) -> pd.Series:
    """Whether each point is on the front, for a low cost and a high quality."""
    front = [
        not any((cost <= c) & (quality >= q) & ((cost < c) | (quality > q)))
        for c, q in zip(cost, quality, strict=True)
    ]
    return pd.Series(front, index=cost.index, dtype=bool)


def draw_front(
    ax: Axes, trials: pd.DataFrame, points: pd.DataFrame, cost: str, goal: str
) -> None:
    settings = varying_settings(trials)
    for i, (config, seeds) in enumerate(trials.groupby("config", sort=False)):
        if config not in points.index or pd.isna(points.loc[config, "cost"]):
            continue
        point = points.loc[config]
        ax.errorbar(
            point["cost"],
            point["mean"],
            yerr=None if pd.isna(point["std"]) else point["std"],
            label=config_label(seeds, settings, int(point["count"])),
            color=f"C{i % 10}",
            marker="os^D"[i // 10 % 4],
            linestyle="none",
            capsize=3,
        )
    drawn = points.dropna(subset=["cost"]).sort_values("cost")
    low_cost = drawn["cost"] * (-1 if cost == "throughput_img_s" else 1)
    high_quality = drawn["mean"] * (1 if goal == "max" else -1)
    front = drawn.loc[pareto_front(low_cost, high_quality)]
    if len(front) > 0:
        ax.plot(
            front["cost"],
            front["mean"],
            label="Pareto front",
            color="black",
            linestyle="--",
            linewidth=1,
            marker="o",
            markersize=12,
            markerfacecolor="none",
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="small")
    ax.grid(alpha=0.3)


def config_label(
    seeds: pd.DataFrame, settings: list[str], count: int | None = None
) -> str:
    """Its values of `settings`, or its experiment if it has none, and its number of
    seeds (`count`, if some lack a metric)."""
    first = seeds.iloc[0]
    values = first[settings].dropna()
    label = ", ".join(f"{address}={value}" for address, value in values.items())
    if len(values) == 0:
        label = first["name"]
    return f"{label} ({plural(len(seeds) if count is None else count, 'seed')})"


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


type Part = pd.DataFrame | Figure | str
type Output = Part | Mapping[str, Part]

OUTPUTS: dict[str, Callable[[pd.DataFrame], Output]] = {
    "results": results,
    "training_curves": training_curves,
    "quality_vs_cost": quality_vs_cost,
}
