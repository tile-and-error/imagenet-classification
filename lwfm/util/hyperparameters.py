import math
from collections import Counter
from collections.abc import Sequence

from lwfm.orchestration.hyperparameters import (
    HyperParameters,
    HyperparameterTable,
    HyperparameterValue,
)


def grid(axes: HyperparameterTable) -> HyperparameterTable:
    return cartesian(*({name: column} for name, column in axes.items()))


def cartesian(*tables: HyperparameterTable) -> HyperparameterTable:
    _check_disjoint(tables)
    lengths = [len(HyperParameters(table)) for table in tables]
    result: dict[str, list[HyperparameterValue]] = {}
    for index, table in enumerate(tables):
        # repeat each value per row of later tables, the block per row of earlier
        inner = math.prod(lengths[index + 1 :])
        outer = math.prod(lengths[:index])
        for name, column in table.items():
            result[name] = [value for value in column for _ in range(inner)] * outer
    return result


def hstack(*tables: HyperparameterTable) -> HyperparameterTable:
    _check_disjoint(tables)
    result = {name: list(column) for table in tables for name, column in table.items()}
    HyperParameters(result)  # raises if the tables' row counts differ
    return result


def vstack(*tables: HyperparameterTable) -> HyperparameterTable:
    if len({frozenset(table) for table in tables}) > 1:
        raise ValueError("tables have differing hyperparameter names")
    for table in tables:
        HyperParameters(table)  # raises if a table's columns differ in length
    names = next(iter(tables), {})
    return {
        name: [value for table in tables for value in table[name]] for name in names
    }


def _check_disjoint(tables: Sequence[HyperparameterTable]) -> None:
    counts = Counter(name for table in tables for name in table)
    shared = sorted(name for name, count in counts.items() if count > 1)
    if len(shared) > 0:
        raise ValueError(f"hyperparameters appear in more than one table: {shared}")
