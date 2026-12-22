"""Turns a folder of runs into reports/<name>/, from the repository root:

    python -m experiments.pipeline.report                    # all of runs/
    python -m experiments.pipeline.report runs/e1_logit_kd   # one experiment
    python -m experiments.pipeline.report --smoke            # with smoke runs

Open its index.html. The tables and plots are in outputs.py.
"""

import argparse
import inspect
import re
from collections.abc import Collection, Mapping
from html import escape
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from experiments.pipeline.report.outputs import OUTPUTS, Part, plural
from experiments.pipeline.report.trials import (
    count_unfinished,
    latest_per_seed,
    load_trials,
)
from experiments.utils.paths import REPO, RUNS

LISTING = "written_files.txt"  # what the next report may delete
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

    title = describe(trials)
    files: dict[str, Figure | pd.DataFrame] = {}
    sections = [_section(name, trials, title, files) for name in OUTPUTS]
    _replace_files(report, files)  # last, so a failed output leaves the old report
    index = report / "index.html"
    index.unlink(missing_ok=True)  # if it is a link, writing would change its target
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


def _section(
    name: str, trials: pd.DataFrame, title: str, files: dict[str, Figure | pd.DataFrame]
) -> str:
    """The HTML of one output. Adds the files it shows to `files`, by name."""
    output = OUTPUTS[name](trials)
    about = escape(inspect.getdoc(OUTPUTS[name]) or "").replace("\n\n", "</p>\n<p>")
    section = f"<h2>{name}</h2>\n<p>{about}</p>\n"
    if not isinstance(output, Mapping):
        return section + _part(name, output, title, files)
    for heading, part in output.items():
        section += f"<h3>{escape(heading)}</h3>\n"
        section += _part(f"{name}_{heading}", part, title, files)
    return section


def _part(
    name: str, part: Part, title: str, files: dict[str, Figure | pd.DataFrame]
) -> str:
    if isinstance(part, str):
        return f"<p>{escape(part)}</p>\n"
    stem = _new_stem(name, files)
    if isinstance(part, Figure):
        part.suptitle(title)
        files[f"{stem}.png"] = part
        return f'<img src="{stem}.png" alt="{stem}">\n'
    files[f"{stem}.csv"] = part
    shown = part.to_html(index=False, na_rep="", float_format="{:.4g}".format)
    return f'<p><a href="{stem}.csv">{stem}.csv</a></p>\n{shown}\n'


def _new_stem(name: str, files: Collection[str]) -> str:
    """`name` as a file name that needs no escaping in a link and is not in use."""
    stem = safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    used = {Path(file).stem.lower() for file in files}  # macOS ignores case
    number = 2
    while stem.lower() in used:
        stem = f"{safe}_{number}"
        number += 1
    return stem


def _replace_files(report: Path, files: dict[str, Figure | pd.DataFrame]) -> None:
    """Deletes the tables and plots the last report listed as its own, then writes
    these. Only looks inside the folder, as the list may have been edited."""
    report.mkdir(parents=True, exist_ok=True)
    listing = report / LISTING
    if listing.is_file():
        # Bytes that are not UTF-8 are kept as they are, so they match no other name
        text = listing.read_text(encoding="utf-8", errors="surrogateescape")
        listed = text.split("\n")  # splitlines would also split at U+2028
        for path in list(report.iterdir()):
            ours = path.name in listed and path.suffix in (".csv", ".png")
            if ours and (path.is_file() or path.is_symlink()):
                path.unlink()  # of a symlink, only the link
    listing.unlink(missing_ok=True)  # like index.html, it may be a link
    listing.write_text("".join(f"{file}\n" for file in files), encoding="utf-8")
    for file, content in files.items():
        path = report / file
        path.unlink(missing_ok=True)
        if isinstance(content, Figure):
            content.savefig(path, dpi=120)
        else:
            content.to_csv(path, index=False)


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
