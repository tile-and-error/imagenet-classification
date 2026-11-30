import math
from collections import Counter

from lwfm.orchestration.hyperparameters import (
    HyperParameters,
    HyperparameterTable,
    HyperparameterValue,
)


def grid(axes: HyperparameterTable) -> HyperparameterTable:
    return {}


def cartesian(*tables: HyperparameterTable) -> HyperparameterTable:
    names = Counter(name for table in tables for name in table)
    duplicates = sorted(name for name, count in names.items() if count > 1)
    if len(duplicates) > 0:
        raise ValueError(f"columns appear in more than one table: {duplicates}")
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
    return {}


def vstack(*tables: HyperparameterTable) -> HyperparameterTable:
    return {}
