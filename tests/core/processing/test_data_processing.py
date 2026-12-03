"""Unit tests for missing-value detection and each treatment strategy."""

import math

import pandas as pd
import pytest
from pandas import DataFrame

from sustentable.core.processing.data_processing import NanStrategy, detect_nan_values, has_nan_values, parse_constant, process_nan_values

NAN = math.nan
COLUMNS = ["x", "y"]


@pytest.fixture
def train() -> DataFrame:
    """Training rows with one missing x and one missing y; ``note`` is not selected."""
    return DataFrame({"x": [1.0, NAN, 3.0, 8.0], "y": [10.0, 20.0, NAN, 40.0], "note": [None, "a", "b", "c"]})


@pytest.fixture
def test() -> DataFrame:
    """Test rows with one missing x."""
    return DataFrame({"x": [NAN, 5.0], "y": [50.0, 60.0], "note": ["d", None]})


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------


def test_detect_counts_each_selected_column_per_subset(train: DataFrame, test: DataFrame) -> None:
    """Missing values are counted per selected column and subset, once per column even if it is selected twice.

    Case: the counts mix both subsets, include unselected columns, or repeat a column selected twice.
    Affects: core.processing.data_processing.detect_nan_values
    How: training with one missing x and one missing y, test with one missing x, selection ``["x", "y", "x"]``.
    """
    report = detect_nan_values(train, test, ["x", "y", "x"])

    assert report.to_dict("records") == [{"column": "x", "train": 1, "test": 1}, {"column": "y", "train": 1, "test": 0}]


def test_detect_ignores_missing_values_in_unselected_columns() -> None:
    """A clean selected column gets zero counts even when another column is all missing.

    Case: missing values of unselected columns are counted, so the user is asked to treat data they do not use.
    Affects: core.processing.data_processing.detect_nan_values
    How: column ``x`` without missing values and column ``other`` all missing; only ``x`` is selected.
    """
    clean = DataFrame({"x": [1, 2], "other": [NAN, NAN]})

    assert detect_nan_values(clean, clean, ["x"]).train.sum() == 0


@pytest.mark.parametrize(
    ("train_x", "test_x", "expected"),
    [([1.0, NAN], [1.0], True), ([1.0], [NAN], True), ([1.0], [2.0], False)],
    ids=["missing-in-train", "missing-in-test", "clean"],
)
def test_has_nan_values_looks_at_both_subsets(train_x: list[float], test_x: list[float], expected: bool) -> None:
    """``has_nan_values`` is true when a selected column has a missing value in either subset.

    Case: only one subset is checked, so missing test values reach the model.
    Affects: core.processing.data_processing.has_nan_values
    How: one missing x in training, one in test, or none, with an all-missing unselected column ``other``.
    """
    train = DataFrame({"x": train_x, "other": NAN})
    test = DataFrame({"x": test_x, "other": NAN})

    assert has_nan_values(train, test, ["x"]) is expected


@pytest.mark.parametrize("columns", [[], ["missing"]])
def test_detect_rejects_invalid_columns(train: DataFrame, test: DataFrame, columns: list[str]) -> None:
    """An empty selection or an unknown column raises ``ValueError``.

    Case: an unknown column raises ``KeyError`` from pandas, or an empty selection reports no missing values.
    Affects: core.processing.data_processing.detect_nan_values
    How: the training and test fixtures with selections ``[]`` and ``["missing"]``.
    """
    with pytest.raises(ValueError):
        detect_nan_values(train, test, columns)


# ----------------------------------------------------------------------------
# Strategies
# ----------------------------------------------------------------------------


def test_delete_removes_affected_rows_in_both_subsets(train: DataFrame, test: DataFrame) -> None:
    """DELETE removes the rows with a missing selected value from both subsets and reindexes them.

    Case: rows are only removed from one subset, rows with missing unselected values are removed, or the index keeps gaps.
    Affects: core.processing.data_processing.process_nan_values
    How: training with missing x and y in two rows and a missing ``note``, test with one missing x; x and y selected.
    """
    result = process_nan_values(train, test, COLUMNS, NanStrategy.DELETE)

    assert result.train.x.tolist() == [1.0, 8.0] and result.test.x.tolist() == [5.0]
    assert (result.train_changes, result.test_changes) == (2, 1)
    assert list(result.train.index) == [0, 1]


@pytest.mark.parametrize(("strategy", "x_fill", "y_fill"), [(NanStrategy.MEAN, 4.0, 70 / 3), (NanStrategy.MEDIAN, 3.0, 20.0)])
def test_mean_and_median_use_training_values_for_both_subsets(
    train: DataFrame, test: DataFrame, strategy: NanStrategy, x_fill: float, y_fill: float
) -> None:
    """The fill value comes from the training subset only and is reused for the test subset.

    Case: the fill value is computed with the test rows too (data leakage) or separately for each subset.
    Affects: core.processing.data_processing.process_nan_values
    How: training x = 1, 3, 8 and y = 10, 20, 40 with one gap each, test with one missing x; MEAN and MEDIAN.
    """
    result = process_nan_values(train, test, COLUMNS, strategy)

    assert result.train.x[1] == x_fill and result.test.x[0] == x_fill
    assert result.train.y[2] == pytest.approx(y_fill)
    assert (result.train_changes, result.test_changes) == (2, 1)


def test_constant_fills_selected_columns(train: DataFrame, test: DataFrame) -> None:
    """CONSTANT replaces every missing value of the selected columns with the given number.

    Case: the constant is ignored, or only fills one subset.
    Affects: core.processing.data_processing.process_nan_values
    How: the training and test fixtures with x and y selected and constant -1.5.
    """
    result = process_nan_values(train, test, COLUMNS, "constant", -1.5)

    assert result.train.x[1] == -1.5 and result.train.y[2] == -1.5 and result.test.x[0] == -1.5
    assert not has_nan_values(result.train, result.test, COLUMNS)


def test_inputs_are_not_modified(train: DataFrame, test: DataFrame) -> None:
    """Every strategy works on copies and leaves the subsets it receives as they were.

    Case: a strategy fills or drops in place, so discarding the preprocessing cannot restore the split.
    Affects: core.processing.data_processing.process_nan_values
    How: every strategy is applied to the fixtures, which are then compared with copies taken before.
    """
    before = train.copy(), test.copy()

    for strategy in NanStrategy:
        process_nan_values(train, test, COLUMNS, strategy, 0.0)

    assert train.equals(before[0]) and test.equals(before[1])


@pytest.mark.parametrize("value", [None, "1", math.inf, True])
def test_constant_requires_a_finite_number(train: DataFrame, test: DataFrame, value: object) -> None:
    """CONSTANT rejects a missing, textual, infinite or boolean constant with ``ValueError``.

    Case: an invalid constant is written into the data, leaving text, infinity or ``True`` in a numeric column.
    Affects: core.processing.data_processing.process_nan_values
    How: the fixtures with constants ``None``, ``"1"``, infinity and ``True``.
    """
    with pytest.raises(ValueError):
        process_nan_values(train, test, COLUMNS, NanStrategy.CONSTANT, value)


@pytest.mark.parametrize("strategy", [NanStrategy.MEAN, NanStrategy.MEDIAN])
@pytest.mark.parametrize(
    ("values", "message"),
    [(["a", None], "not numeric"), ([NAN, NAN], "no values")],
    ids=["text", "all-missing"],
)
def test_mean_and_median_need_numeric_training_values(test: DataFrame, strategy: NanStrategy, values: list[object], message: str) -> None:
    """MEAN and MEDIAN reject a text column or a training column without values, explaining why.

    Case: pandas raises its own error for text, or an all-missing column is "filled" with NaN.
    Affects: core.processing.data_processing.process_nan_values
    How: training column x with text values, or with only missing values; MEAN and MEDIAN.
    """
    with pytest.raises(ValueError, match=message):
        process_nan_values(DataFrame({"x": values}), test, ["x"], strategy)


def test_unknown_strategy(train: DataFrame, test: DataFrame) -> None:
    """A strategy that is not listed raises ``ValueError``.

    Case: an unknown strategy is silently ignored and the data is returned untreated.
    Affects: core.processing.data_processing.process_nan_values
    How: the fixtures with the strategy name ``"mode"``.
    """
    with pytest.raises(ValueError, match="Unknown strategy"):
        process_nan_values(train, test, COLUMNS, "mode")


# ----------------------------------------------------------------------------
# parse_constant()
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), [("2", 2.0), (" -1.5 ", -1.5), ("3,25", 3.25), ("1e3", 1000.0)])
def test_parse_constant_accepts_numbers(text: str, expected: float) -> None:
    """Integers, decimals with either separator, surrounding spaces and scientific notation are accepted.

    Case: a decimal comma, as typed with a Spanish keyboard, or surrounding spaces are rejected.
    Affects: core.processing.data_processing.parse_constant
    How: the texts ``"2"``, ``" -1.5 "``, ``"3,25"`` and ``"1e3"``.
    """
    assert parse_constant(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "nan", "inf", "1.2.3"])
def test_parse_constant_rejects_other_text(text: str) -> None:
    """Empty, non-numeric and non-finite text raises ``ValueError``.

    Case: ``float()`` accepts ``"nan"`` or ``"inf"``, so a non-finite constant reaches the data.
    Affects: core.processing.data_processing.parse_constant
    How: the texts ``""``, ``"abc"``, ``"nan"``, ``"inf"`` and ``"1.2.3"``.
    """
    with pytest.raises(ValueError):
        parse_constant(text)


@pytest.mark.parametrize("text", ["1e309", "-1e309"])
def test_parse_constant_rejects_overflow(text: str) -> None:
    """A number too large for a float is rejected as not finite.

    Case: ``float()`` turns the overflow into infinity without an error, and infinity reaches the data.
    Affects: core.processing.data_processing.parse_constant
    How: the texts ``"1e309"`` and ``"-1e309"``.
    """
    with pytest.raises(ValueError, match="finite"):
        parse_constant(text)


@pytest.mark.xfail(strict=True, reason="float() accepts underscores between digits, so '1_000' is read as 1000")
def test_parse_constant_rejects_underscores() -> None:
    """Text with underscores between digits is not accepted as a number.

    Case: Python syntax such as ``1_000``, which a user would not type as a number, is accepted.
    Affects: core.processing.data_processing.parse_constant
    How: the text ``"1_000"``.
    """
    with pytest.raises(ValueError):
        parse_constant("1_000")


# ----------------------------------------------------------------------------
# Nullable integer columns (Int64 with pd.NA)
# ----------------------------------------------------------------------------


@pytest.fixture
def int_train() -> DataFrame:
    """Training rows with a nullable integer column; the mean (4) and median (3) of ``n`` are whole numbers."""
    return DataFrame({"n": pd.array([1, pd.NA, 3, 8], dtype="Int64")})


@pytest.fixture
def int_test() -> DataFrame:
    """Test rows with a nullable integer column."""
    return DataFrame({"n": pd.array([pd.NA, 5], dtype="Int64")})


def test_detect_counts_pd_na_in_int64(int_train: DataFrame, int_test: DataFrame) -> None:
    """``pd.NA`` in an ``Int64`` column counts as a missing value.

    Case: only ``NaN`` is counted, so missing values of nullable integer columns go unnoticed.
    Affects: core.processing.data_processing.detect_nan_values
    How: an ``Int64`` column with one ``pd.NA`` in training and one in test.
    """
    assert detect_nan_values(int_train, int_test, ["n"]).to_dict("records") == [{"column": "n", "train": 1, "test": 1}]


@pytest.mark.parametrize(
    ("strategy", "constant", "train_n", "test_n"),
    [
        (NanStrategy.DELETE, None, [1, 3, 8], [5]),
        (NanStrategy.MEAN, None, [1, 4, 3, 8], [4, 5]),
        (NanStrategy.MEDIAN, None, [1, 3, 3, 8], [3, 5]),
        (NanStrategy.CONSTANT, 0.0, [1, 0, 3, 8], [0, 5]),
    ],
)
def test_int64_with_whole_fill_value_stays_int64(
    int_train: DataFrame, int_test: DataFrame, strategy: NanStrategy, constant: float | None, train_n: list[int], test_n: list[int]
) -> None:
    """When the fill value is a whole number, every strategy removes the ``pd.NA`` and keeps the ``Int64`` type.

    Case: a strategy leaves ``pd.NA`` behind or turns the column into ``float64`` or ``object``.
    Affects: core.processing.data_processing.process_nan_values
    How: an ``Int64`` column whose mean (4) and median (3) are whole, with every strategy and constant 0.
    """
    result = process_nan_values(int_train, int_test, ["n"], strategy, constant)

    assert result.train.n.tolist() == train_n and result.test.n.tolist() == test_n
    assert result.train.n.dtype == result.test.n.dtype == "Int64"


@pytest.mark.xfail(strict=True, reason="pandas raises TypeError when a non-whole fill value is put into an Int64 column")
@pytest.mark.parametrize(("strategy", "constant"), [(NanStrategy.MEAN, None), (NanStrategy.MEDIAN, None), (NanStrategy.CONSTANT, 2.5)])
def test_int64_with_fractional_fill_value_does_not_leak_type_error(strategy: NanStrategy, constant: float | None) -> None:
    """A fill value with decimals in an ``Int64`` column either works or raises ``ValueError``, never a pandas error.

    Case: pandas raises ``TypeError`` when a fractional value is put in an ``Int64`` column, and the interface does not catch it.
    Affects: core.processing.data_processing.process_nan_values
    How: an ``Int64`` column with mean 4.25 and median 3.5, filled with MEAN, MEDIAN and constant 2.5.
    """
    train = DataFrame({"n": pd.array([1, pd.NA, 2, 9, 5], dtype="Int64")})
    test = DataFrame({"n": pd.array([pd.NA, 5], dtype="Int64")})
    try:
        process_nan_values(train, test, ["n"], strategy, constant)
    except ValueError:
        pass


# ----------------------------------------------------------------------------
# Unselected columns and column types
# ----------------------------------------------------------------------------


@pytest.fixture
def mixed_train() -> DataFrame:
    """Training rows with one column of each common type. Only ``x`` is selected; the others also have missing values."""
    return DataFrame(
        {
            "x": [1.0, NAN, 3.0, 8.0],
            "count": [1, 2, 3, 4],
            "nullable": pd.array([pd.NA, 2, 3, 4], dtype="Int64"),
            "ratio": [0.5, NAN, 1.5, 2.5],
            "label": pd.array(["a", "b", None, "d"], dtype="str"),
            "flag": [True, False, True, False],
        }
    )


@pytest.fixture
def mixed_test() -> DataFrame:
    """Test rows with the same columns as ``mixed_train``."""
    return DataFrame(
        {
            "x": [NAN, 5.0],
            "count": [5, 6],
            "nullable": pd.array([5, pd.NA], dtype="Int64"),
            "ratio": [NAN, 3.5],
            "label": pd.array([None, "f"], dtype="str"),
            "flag": [True, True],
        }
    )


@pytest.mark.parametrize("strategy", list(NanStrategy))
def test_unselected_columns_are_left_intact(mixed_train: DataFrame, mixed_test: DataFrame, strategy: NanStrategy) -> None:
    """Every strategy leaves the unselected columns as they were, missing values included, in the rows it keeps.

    Case: a strategy is applied to the whole frame instead of the selected columns.
    Affects: core.processing.data_processing.process_nan_values
    How: columns of every common type with missing values; only ``x`` is selected; every strategy.
    """
    result = process_nan_values(mixed_train, mixed_test, ["x"], strategy, 0.0)
    for original, processed in [(mixed_train, result.train), (mixed_test, result.test)]:
        # DELETE drops the rows where x is missing; the other strategies keep every row.
        kept = original[original.x.notna()] if strategy is NanStrategy.DELETE else original
        expected = kept.drop(columns="x").reset_index(drop=True)
        pd.testing.assert_frame_equal(processed.drop(columns="x"), expected)


@pytest.mark.parametrize("strategy", list(NanStrategy))
def test_column_types_are_kept(mixed_train: DataFrame, mixed_test: DataFrame, strategy: NanStrategy) -> None:
    """No strategy changes the type of any column, selected or not.

    Case: filling or dropping rows converts integer, boolean or text columns to ``float64`` or ``object``.
    Affects: core.processing.data_processing.process_nan_values
    How: columns of every common type; ``x`` and ``ratio`` selected; every strategy with constant 0.
    """
    result = process_nan_values(mixed_train, mixed_test, ["x", "ratio"], strategy, 0.0)

    pd.testing.assert_series_equal(result.train.dtypes, mixed_train.dtypes)
    pd.testing.assert_series_equal(result.test.dtypes, mixed_test.dtypes)


# ----------------------------------------------------------------------------
# DELETE limits and CONSTANT on text
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("train_x", "test_x", "emptied"),
    [
        ([NAN, NAN], [1.0], "training"),
        ([1.0], [NAN, NAN], "test"),
        ([NAN], [NAN], "training"),
    ],
    ids=["train-empty", "test-empty", "both-empty"],
)
def test_delete_refuses_to_empty_either_subset(train_x: list[float], test_x: list[float], emptied: str) -> None:
    """DELETE raises ``ValueError`` naming the subset it would empty, checking training first.

    Case: DELETE returns an empty subset, and the model fails later with an unrelated error.
    Affects: core.processing.data_processing.process_nan_values
    How: one-column subsets where every training row, every test row, or both, are missing.
    """
    with pytest.raises(ValueError, match=f"{emptied} subset empty"):
        process_nan_values(DataFrame({"x": train_x}), DataFrame({"x": test_x}), ["x"], NanStrategy.DELETE)


@pytest.mark.xfail(strict=True, reason="fillna() puts the number among the text and turns the column into object")
def test_constant_on_text_column_is_rejected() -> None:
    """A numeric constant cannot fill a text column, so CONSTANT rejects it like MEAN and MEDIAN do.

    Case: the number is mixed with the text and the column becomes ``object``.
    Affects: core.processing.data_processing.process_nan_values
    How: a ``str`` column with one missing value per subset, filled with constant -1.5.
    """
    train = DataFrame({"label": pd.array(["a", None, "c"], dtype="str")})
    test = DataFrame({"label": pd.array([None, "d"], dtype="str")})
    with pytest.raises(ValueError, match="not numeric"):
        process_nan_values(train, test, ["label"], NanStrategy.CONSTANT, -1.5)


# ----------------------------------------------------------------------------
# Representativeness of the mean and median
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", [NanStrategy.MEAN, NanStrategy.MEDIAN])
def test_mean_and_median_refuse_columns_missing_most_training_values(test: DataFrame, strategy: NanStrategy) -> None:
    """More than half of the training values missing makes the fill value unrepresentative, so it is refused.

    Case: a column with one known value out of four is filled with that value as if it were representative.
    Affects: core.processing.data_processing.process_nan_values
    How: training x with 3 of 4 values missing; MEAN and MEDIAN.
    """
    train = DataFrame({"x": [1.0, NAN, NAN, NAN]})

    with pytest.raises(ValueError, match=r"missing 3 of its 4 training values \(75%\)"):
        process_nan_values(train, test, ["x"], strategy)


@pytest.mark.parametrize("strategy", [NanStrategy.MEAN, NanStrategy.MEDIAN])
def test_mean_and_median_warn_about_columns_missing_many_training_values(train: DataFrame, test: DataFrame, strategy: NanStrategy) -> None:
    """Columns missing more than a fifth of their training values are named in the warnings, but still filled.

    Case: the warning is missing, names the wrong column, or stops the column from being filled.
    Affects: core.processing.data_processing.process_nan_values
    How: training x with 1 of 4 values missing (25 %) and y complete; MEAN and MEDIAN.
    """
    clean = train.assign(y=[10.0, 20.0, 30.0, 40.0])

    result = process_nan_values(clean, test, COLUMNS, strategy)

    assert len(result.warnings) == 1 and "'x' is missing 25%" in result.warnings[0] and "only 3 values" in result.warnings[0]
    assert not has_nan_values(result.train, result.test, COLUMNS)


@pytest.mark.parametrize(("missing", "warned"), [(2, False), (3, True), (5, True)])
def test_limits_are_exclusive(test: DataFrame, missing: int, warned: bool) -> None:
    """Out of 10 training values, exactly 20 % missing does not warn and exactly 50 % missing is still filled.

    Case: the limits use ``>=`` instead of ``>``, so a column at exactly 20 % warns or at exactly 50 % is refused.
    Affects: core.processing.data_processing.process_nan_values
    How: training x with 2, 3 and 5 of 10 values missing; MEAN.
    """
    train = DataFrame({"x": [NAN] * missing + [1.0] * (10 - missing)})

    assert bool(process_nan_values(train, test, ["x"], NanStrategy.MEAN).warnings) is warned


@pytest.mark.parametrize("strategy", [NanStrategy.DELETE, NanStrategy.CONSTANT])
def test_other_strategies_ignore_the_missing_share(test: DataFrame, strategy: NanStrategy) -> None:
    """Deleting rows or filling a constant does not depend on the training values, so it is never refused or warned.

    Case: the representativeness check is applied to every strategy and blocks DELETE or CONSTANT.
    Affects: core.processing.data_processing.process_nan_values
    How: training x with 3 of 4 values missing; DELETE and CONSTANT 0.
    """
    train = DataFrame({"x": [1.0, NAN, NAN, NAN]})

    assert process_nan_values(train, test, ["x"], strategy, 0.0).warnings == ()
