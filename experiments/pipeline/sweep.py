from dataclasses import dataclass

from lwfm.orchestration.hyperparameters import HyperparameterTable


@dataclass(frozen=True)
class Sweep:
    """The settings to try on top of a task's YAML, with one trial per row and seed.

    A row sets `<entry>.<param>` values that exist in the YAML, and the rest stay as
    written. Settings of a model that no row's losses use have no effect."""

    rows: HyperparameterTable
    objective: str | None = None  # a val/ metric, if not the YAML's
