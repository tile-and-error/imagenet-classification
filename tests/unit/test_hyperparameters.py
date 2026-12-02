import pytest

from lwfm.orchestration.hyperparameters import HyperParameters, HyperparameterTable
from lwfm.util.hyperparameters import cartesian, grid, hstack, vstack

TABLE: HyperparameterTable = {
    "lr": [0.1, 0.01, 0.001],
    "optimizer": ["sgd", "adam", "sgd"],
}


def test_rows_pair_values_by_index() -> None:
    assert list(HyperParameters(TABLE)) == [
        {"lr": 0.1, "optimizer": "sgd"},
        {"lr": 0.01, "optimizer": "adam"},
        {"lr": 0.001, "optimizer": "sgd"},
    ]


def test_iterates_more_than_once() -> None:
    hyperparameters = HyperParameters(TABLE)
    assert list(hyperparameters) == list(hyperparameters)


def test_length_and_names() -> None:
    hyperparameters = HyperParameters(TABLE)
    assert len(hyperparameters) == 3
    assert hyperparameters.names == ("lr", "optimizer")


def test_getitem_by_index_and_name() -> None:
    hyperparameters = HyperParameters(TABLE)
    assert hyperparameters[1] == {"lr": 0.01, "optimizer": "adam"}
    assert hyperparameters["optimizer"] == ("sgd", "adam", "sgd")


def test_copies_input_columns() -> None:
    column = [0.1, 0.01]
    hyperparameters = HyperParameters({"lr": column})
    column.append(0.001)
    assert len(hyperparameters) == 2
    assert hyperparameters["lr"] == (0.1, 0.01)


def test_hyperparameters_table_iterable() -> None:
    hyperparameters = HyperParameters(TABLE)
    columns = hyperparameters.names
    rows = list(zip(*(TABLE[param_name] for param_name in columns), strict=True))

    assert len(hyperparameters) == len(rows)
    it = iter(hyperparameters)
    for i in range(len(hyperparameters)):
        row_dict = {
            columns[column_idx]: rows[i][column_idx]
            for column_idx in range(len(columns))
        }
        assert row_dict == next(it)

    # Exhausted after the last row
    with pytest.raises(StopIteration):
        next(it)


@pytest.mark.parametrize("table", [{}, {"lr": []}, {"lr": [], "optimizer": []}])
def test_empty_tables_have_no_rows(table: HyperparameterTable) -> None:
    hyperparameters = HyperParameters(table)
    assert len(hyperparameters) == 0
    assert list(hyperparameters) == []


@pytest.mark.parametrize(
    "table",
    [{"lr": [0.1], "optimizer": ["sgd", "adam"]}, {"lr": [], "optimizer": ["sgd"]}],
)
def test_uneven_columns_raise(table: HyperparameterTable) -> None:
    with pytest.raises(ValueError, match="differing lengths"):
        HyperParameters(table)


def test_concat() -> None:
    pass


def test_hstack() -> None:
    assert hstack({"a": [1, 2]}, {"b": ["x", "y"], "c": [3, 4]}) == {
        "a": [1, 2],
        "b": ["x", "y"],
        "c": [3, 4],
    }


def test_hstack_differing_rows_raises() -> None:
    with pytest.raises(ValueError, match="differing lengths"):
        hstack({"a": [1]}, {"b": [1, 2]})


def test_hstack_shared_hyperparameter_names_raises() -> None:
    with pytest.raises(ValueError, match="more than one table"):
        hstack({"a": [1]}, {"a": [2]})


def test_vstack() -> None:
    assert vstack({"a": [1], "b": ["x"]}, {"b": ["y", "z"], "a": [2, 3]}) == {
        "a": [1, 2, 3],
        "b": ["x", "y", "z"],
    }


def test_vstack_differing_column_lengths_raises() -> None:
    with pytest.raises(ValueError, match="differing lengths"):
        vstack({"a": [1], "b": []}, {"a": [2], "b": ["y"]})


def test_vstack_differing_column_hyperparameter_names_raises() -> None:
    with pytest.raises(ValueError, match="differing hyperparameter names"):
        vstack({"a": [1]}, {"b": [2]})


@pytest.mark.parametrize(
    "tables,expected",
    [
        (
            [{"a": [1, 2, 3, 4]}, {"b": ["sqrt", "log"]}],
            {
                "a": [1, 1, 2, 2, 3, 3, 4, 4],
                "b": ["sqrt", "log", "sqrt", "log", "sqrt", "log", "sqrt", "log"],
            },
        ),
        (
            [{"a": [1, 2, 3, 4]}, {"b": ["sqrt", "log"]}, {"c": ["f", "g", "h"]}],
            {
                "a": [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6,
                "b": (["sqrt"] * 3 + ["log"] * 3) * 4,
                "c": ["f", "g", "h"] * 8,
            },
        ),
    ],
)
def test_cartesian(
    tables: list[HyperparameterTable], expected: HyperparameterTable
) -> None:
    assert cartesian(*tables) == expected


def test_cartesian_shared_hyperparameter_names_raises() -> None:
    with pytest.raises(ValueError, match="more than one table"):
        cartesian({"a": [1]}, {"a": [2]})


@pytest.mark.parametrize(
    "table,expected",
    [
        (
            {"a": [1, 2, 3, 4], "b": ["sqrt", "log"]},
            {
                "a": [1, 1, 2, 2, 3, 3, 4, 4],
                "b": ["sqrt", "log"] * 4,
            },
        ),
        (
            {"a": [1, 2, 3, 4], "b": ["sqrt", "log"], "c": ["f", "g", "h"]},
            {
                "a": [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6,
                "b": (["sqrt"] * 3 + ["log"] * 3) * 4,
                "c": ["f", "g", "h"] * 8,
            },
        ),
    ],
)
def test_grid(table: HyperparameterTable, expected: HyperparameterTable) -> None:
    assert grid(table) == expected
