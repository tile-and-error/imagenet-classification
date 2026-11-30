import pytest

from lwfm.orchestration.hyperparameters import HyperParameters, HyperparameterTable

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
