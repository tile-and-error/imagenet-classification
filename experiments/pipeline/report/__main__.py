"""Turns a folder of runs into reports/<name>/, from the repository root:

    python -m experiments.pipeline.report                    # all of runs/
    python -m experiments.pipeline.report runs/e1_logit_kd   # one experiment
    python -m experiments.pipeline.report --smoke            # with smoke runs

Open its index.html. The tables and plots are in outputs.py.
"""

import argparse
import inspect
from collections.abc import Collection
from html import escape
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from experiments.pipeline.report.outputs import OUTPUTS, plural
from experiments.pipeline.report.trials import (
    count_unfinished,
    latest_per_seed,
    load_trials,
)
from experiments.utils.paths import REPO, RUNS

STYLE = """body { font-family: sans-serif; margin: 2em; } img { max-width: 100%; }
table { border-collapse: collapse; } td, th { padding: 4px 10px; text-align: right;
border-bottom: 1px solid #ccc; } .warning { color: #b00; font-weight: bold; }"""


def build_report(runs: Path, report: Path, *, smoke: bool = False) -> Path:
    """Writes every output and an index page into `report`; returns the page's path."""
    completed = load_trials(runs)
    if len(completed) == 0:
        raise SystemExit(f"no completed trials in {runs}")
    kept = completed if smoke else completed.query("not smoke")
    if len(kept) == 0:
        raise SystemExit(f"only smoke trials in {runs}: add --smoke to report them")
    trials = latest_per_seed(kept)
    # Settings and metrics that only the trials left out had
    empty = trials.columns[trials.isna().all()]
    unused = [column for column in empty if "." in column or "/" in column]
    trials = trials.drop(columns=unused)
    left_out = (
        f"Left out: {plural(len(completed) - len(kept), 'smoke trial')}, "
        f"{plural(len(kept) - len(trials), 'older repeat')} of the same settings and "
        f"seed, {plural(count_unfinished(runs, completed), 'unfinished trial')}."
    )

    cut = trials[trials["missing_parent"].notna()]
    warnings = [
        f'<p class="warning">{escape(run)} is missing its first part: it was resumed '
        f"from {escape(parent)}, which is not there. Its curves start late, and its "
        "epochs are blank if they had to be counted.</p>\n"
        for run, parent in zip(cut["run"], cut["missing_parent"], strict=True)
    ]

    report.mkdir(parents=True, exist_ok=True)
    title = describe(trials)
    sections = [_section(name, trials, report, title) for name in OUTPUTS]
    index = report / "index.html"
    index.write_text(
        f"""<!doctype html>
<meta charset="utf-8">
<title>{escape(report.name)}</title>
<style>{STYLE}</style>
<h1>{escape(report.name)}</h1>
<p{' class="warning"' if any(trials["smoke"]) else ""}>{escape(title)}</p>
<p>{escape(left_out)} Read from {escape(str(runs))}.</p>
{"".join(warnings)}{"".join(sections)}""",
        encoding="utf-8",
    )
    return index


def describe(trials: pd.DataFrame) -> str:
    """The seeds and epochs behind an output, and whether it holds smoke runs."""
    seeds = trials["config"].value_counts()
    epochs = list(trials["epochs"].dropna())
    trained = "unknown" if len(epochs) == 0 else _span(epochs)
    text = (
        f"{plural(len(seeds), 'configuration')}. "
        f"Seeds per configuration: {_span(seeds)}. Epochs: {trained}."
    )
    if seeds.min() < 3:
        text += " Fewer than 3 seeds only ranks settings."
    if any(trials["smoke"]):
        smoke = plural(sum(trials["smoke"]), "smoke trial")
        text += f" WARNING: includes {smoke}, which are not results."
    return text


def _span(counts: Collection[float]) -> str:
    low, high = int(min(counts)), int(max(counts))
    return str(low) if low == high else f"{low} to {high}"


def _section(name: str, trials: pd.DataFrame, report: Path, title: str) -> str:
    output = OUTPUTS[name](trials)
    about = escape(inspect.getdoc(OUTPUTS[name]) or "")
    section = f"<h2>{name}</h2>\n<p>{about}</p>\n"
    if isinstance(output, Figure):
        output.suptitle(title)
        output.savefig(report / f"{name}.png", dpi=120)
        return section + f'<img src="{name}.png" alt="{name}">\n'
    if isinstance(output, pd.DataFrame):
        return section + _table(name, output, report)
    for experiment, table in output.items():
        section += f"<h3>{escape(experiment)}</h3>\n"
        section += _table(f"{name}_{experiment.replace('/', '_')}", table, report)
    return section


def _table(stem: str, table: pd.DataFrame, report: Path) -> str:
    table.to_csv(report / f"{stem}.csv", index=False)
    shown = table.to_html(index=False, na_rep="", float_format="{:.4g}".format)
    file = escape(f"{stem}.csv")
    return f'<p><a href="{file}">{file}</a></p>\n{shown}\n'


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m experiments.pipeline.report")
    parser.add_argument("runs", type=Path, nargs="?", default=RUNS)
    parser.add_argument("--name", help="folder in reports/; default: that of the runs")
    parser.add_argument("--smoke", action="store_true", help="include smoke runs")
    args = parser.parse_args()
    name = args.name or args.runs.resolve().name
    print(build_report(args.runs, REPO / "reports" / name, smoke=args.smoke))


if __name__ == "__main__":
    main()
