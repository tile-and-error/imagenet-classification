from collections.abc import Iterator, Mapping, Sequence
from typing import Any, overload

type HyperparameterName = str
type HyperparameterValue = Any
type HyperparameterRow = dict[str, HyperparameterValue]
type HyperparameterColumn = Sequence[HyperparameterValue]
type HyperparameterTable = Mapping[str, HyperparameterColumn]
type NamedHyperparameterColumn = tuple[HyperparameterName, HyperparameterColumn]


class HyperParameters:
    def __init__(self, hyperparameters: HyperparameterTable) -> None:
        columns = list(hyperparameters.values())
        # Count no. of rows
        length = len(next(iter(columns), ()))
        # Check every column has the same number of values
        if not all(len(column) == length for column in columns):
            raise ValueError("columns have differing lengths")
        # Convert each column into tuple
        self._table = {name: tuple(column) for name, column in hyperparameters.items()}
        self._length = length

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._table)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[HyperparameterRow]:
        for index in range(self._length):
            yield self[index]

    @overload
    def __getitem__(self, index: int) -> HyperparameterRow: ...
    @overload
    def __getitem__(self, index: str) -> Sequence[HyperparameterValue]: ...
    def __getitem__(
        self, index: int | str
    ) -> HyperparameterRow | Sequence[HyperparameterValue]:
        if isinstance(index, str):
            return self._table[index]
        return {name: column[index] for name, column in self._table.items()}
