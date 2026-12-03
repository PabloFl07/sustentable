"""Unit tests for splitting a dataset into training and test subsets."""

import math
import random

import numpy as np
import pandas as pd
import pytest

from sustentable.core.processing.data_split import MIN_SPLIT_ROWS, count_test_rows, split_dataset


@pytest.fixture
def frame() -> pd.DataFrame:
    """Ten rows with a unique id to track where each row ends up."""
    return pd.DataFrame({"id": range(10), "value": [x * 10 for x in range(10)]})


def test_returns_train_before_test(frame: pd.DataFrame) -> None:
    """The first subset returned is the training one and the second the test one.

    Case: the subsets are returned in the opposite order, so the model trains on the small test subset.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows, test 0.2, seed 42; the first subset has 8 rows and the second 2.
    """
    train, test = split_dataset(frame, 0.2, seed=42)

    assert (len(train), len(test)) == (8, 2)


@pytest.mark.parametrize(
    ("rows", "fraction", "expected_test"),
    [(10, 0.2, 2), (10, 0.25, 3), (10, 0.04, 1), (10, 0.5, 5), (10, 0.21, 3), (10, 0.29, 3), (6, 0.34, 3), (6, 0.33, 2), (7, 0.5, 4)],
)
def test_test_subset_size_is_rounded_up(rows: int, fraction: float, expected_test: int) -> None:
    """The test subset gets the fraction of the rows rounded up, and the preview count agrees with the real split.

    Case: the split rounds to the nearest row, or ``count_test_rows`` and ``split_dataset`` round differently.
    Affects: core.processing.data_split.count_test_rows, core.processing.data_split.split_dataset
    How: datasets of 6, 7 and 10 rows split with fractions that give whole and fractional row counts.
    """
    train, test = split_dataset(pd.DataFrame({"id": range(rows)}), fraction, seed=42)

    assert count_test_rows(rows, fraction) == len(test) == expected_test
    assert len(train) == rows - expected_test


def test_every_row_ends_up_in_exactly_one_subset(frame: pd.DataFrame) -> None:
    """No row is lost or duplicated by the split.

    Case: the sampling repeats rows or drops some, so the subsets do not add up to the dataset.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows with ids 0 to 9, test 0.3, seed 42; the ids of both subsets together are 0 to 9 once each.
    """
    train, test = split_dataset(frame, 0.3, seed=42)

    assert sorted([*train.id, *test.id]) == list(range(10))


def test_both_subsets_keep_the_original_columns(frame: pd.DataFrame) -> None:
    """Both subsets have the same columns as the dataset, in the same order.

    Case: a column is dropped or reordered in one of the subsets.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows with columns ``id`` and ``value``, test 0.3, seed 42.
    """
    train, test = split_dataset(frame, 0.3, seed=42)

    assert list(train.columns) == list(test.columns) == list(frame.columns)


def test_rows_are_shuffled(frame: pd.DataFrame) -> None:
    """The training subset is not simply the first rows of the dataset.

    Case: the split cuts the dataset in order without shuffling, so sorted data gives biased subsets.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows with ids 0 to 9, test 0.2, seed 42; the training ids are not 0 to 7 in order.
    """
    train, _ = split_dataset(frame, 0.2, seed=42)

    assert list(train.id) != list(range(8))


def test_same_seed_gives_the_same_split() -> None:
    """Splitting twice with the same seed gives the same subsets.

    Case: the split ignores the seed it receives, so each run gives different rows.
    Affects: core.processing.data_split.split_dataset
    How: 100 rows, test 0.5, seed 1, split twice; both results are compared.
    """
    frame = pd.DataFrame({"id": range(100)})

    first_train, first_test = split_dataset(frame, 0.5, seed=1)
    again_train, again_test = split_dataset(frame, 0.5, seed=1)

    pd.testing.assert_frame_equal(first_train, again_train)
    pd.testing.assert_frame_equal(first_test, again_test)


def test_different_seed_gives_a_different_split() -> None:
    """Changing the seed changes the rows of each subset.

    Case: the seed is replaced by a constant, so every seed gives the same split.
    Affects: core.processing.data_split.split_dataset
    How: 100 rows, test 0.5, split with seeds 1 and 2; the training subsets differ.
    """
    frame = pd.DataFrame({"id": range(100)})

    first_train, _ = split_dataset(frame, 0.5, seed=1)
    other_train, _ = split_dataset(frame, 0.5, seed=2)

    assert not first_train.equals(other_train)


def test_subset_indices_start_at_zero(frame: pd.DataFrame) -> None:
    """Each subset is indexed from zero, without the positions the rows had in the dataset.

    Case: the subsets keep the original index, so positional lookups such as ``loc[0]`` pick the wrong row.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows, test 0.3, seed 42; the index of each subset is 0 to its length minus one.
    """
    train, test = split_dataset(frame, 0.3, seed=42)

    assert list(train.index) == list(range(len(train)))
    assert list(test.index) == list(range(len(test)))


def test_changing_a_subset_does_not_change_the_dataset(frame: pd.DataFrame) -> None:
    """The subsets are copies, so editing them leaves the dataset as it was.

    Case: the subsets are views of the dataset, so preprocessing a subset changes the loaded data.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows, test 0.3, seed 42; a training cell is changed and the dataset is compared with a copy taken before.
    """
    original = frame.copy(deep=True)

    train, _ = split_dataset(frame, 0.3, seed=42)
    train.loc[0, "value"] = -999

    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_fraction_outside_the_open_interval_is_rejected(frame: pd.DataFrame, fraction: float) -> None:
    """A test fraction that is not strictly between 0 and 1 raises ``ValueError``.

    Case: a fraction of 0, 1 or out of range is accepted and leaves a subset empty or fails inside pandas.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows split with fractions 0, 1, -0.1 and 1.5.
    """
    with pytest.raises(ValueError):
        split_dataset(frame, fraction, seed=42)


@pytest.mark.parametrize("rows", range(MIN_SPLIT_ROWS))
def test_dataset_with_too_few_rows_is_rejected(rows: int) -> None:
    """Splitting a dataset with fewer than five rows reports the minimum size.

    Case: undersized datasets are split or fail without explaining the row limit.
    Affects: core.processing.data_split.split_dataset
    How: request a 50/50 split for each size from zero to four rows.
    """
    with pytest.raises(ValueError, match=f"At least {MIN_SPLIT_ROWS} rows"):
        split_dataset(pd.DataFrame({"id": range(rows)}), 0.5, seed=42)


def test_dataset_with_the_minimum_rows_is_split() -> None:
    """Exactly five rows are enough to split.

    Case: the minimum-size check also rejects the first valid size.
    Affects: core.processing.data_split.split_dataset
    How: split five rows with 20 % for testing and check the sizes of both subsets.
    """
    train, test = split_dataset(pd.DataFrame({"id": range(MIN_SPLIT_ROWS)}), 0.2, seed=42)

    assert (len(train), len(test)) == (4, 1)


# ----------------------------------------------------------------------------
# Reproducibility: only the seed argument matters
# ----------------------------------------------------------------------------


def test_split_ignores_global_random_state(frame: pd.DataFrame) -> None:
    """Seeding or advancing the global generators of ``random`` and NumPy does not change the split.

    Case: the split uses the global random generators, so other code that uses them changes the result.
    Affects: core.processing.data_split.split_dataset
    How: 10 rows, test 0.3, seed 42, split after seeding the global generators with 0 and again after seeding them with 123.
    """
    random.seed(0)
    np.random.seed(0)
    first_train, first_test = split_dataset(frame, 0.3, seed=42)

    random.seed(123)
    np.random.seed(123)
    np.random.rand(50)
    again_train, again_test = split_dataset(frame, 0.3, seed=42)

    pd.testing.assert_frame_equal(first_train, again_train)
    pd.testing.assert_frame_equal(first_test, again_test)


def test_split_does_not_change_global_random_state(frame: pd.DataFrame) -> None:
    """Splitting leaves the global generators as they were.

    Case: the split seeds the global generators, which changes the results of any other random code.
    Affects: core.processing.data_split.split_dataset
    How: the states of ``random`` and NumPy are saved, 10 rows are split with seed 42, and the states are compared.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    split_dataset(frame, 0.3, seed=42)

    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0]
    assert np.array_equal(after[1], numpy_state[1])
    assert after[2:] == numpy_state[2:]


# ----------------------------------------------------------------------------
# Minimum sizes and limits: both subsets always get at least one row
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "fraction", "expected_train", "expected_test"),
    [
        (5, 0.5, 2, 3),  # The smallest dataset that can be split.
        (5, 0.01, 4, 1),  # A tiny fraction still gives the test subset one row.
        (4, 0.5, None, None),  # Fewer than five rows are not split.
        (10, 0.01, 9, 1),
        (10, 0.9, 1, 9),  # The largest fraction that leaves one training row.
        (10, 0.99, None, None),  # Rounding up would leave training empty.
        (1, 0.5, None, None),  # A single row cannot fill both subsets.
        (0, 0.5, None, None),  # An empty dataset cannot be split.
    ],
    ids=["5-rows-half", "5-rows-tiny", "4-rows", "10-rows-tiny", "10-rows-90", "10-rows-99", "1-row", "empty"],
)
def test_split_limits(rows: int, fraction: float, expected_train: int | None, expected_test: int | None) -> None:
    """At the limits each subset keeps at least one row, or the split is rejected with ``ValueError``.

    Case: a tiny fraction leaves the test subset empty, or a large one leaves training empty, instead of being rejected.
    Affects: core.processing.data_split.split_dataset
    How: datasets of 0, 1, 4, 5 and 10 rows split with fractions from 0.01 to 0.99.
    """
    frame = pd.DataFrame({"id": range(rows)})
    if expected_test is None:
        with pytest.raises(ValueError):
            split_dataset(frame, fraction, seed=42)
        return

    train, test = split_dataset(frame, fraction, seed=42)
    assert (len(train), len(test)) == (expected_train, expected_test)


def test_valid_splits_never_leave_a_subset_empty() -> None:
    """For every dataset of 5 to 30 rows and every whole percentage, an accepted split fills both subsets.

    Case: a combination of size and percentage not covered by the limit cases leaves a subset empty.
    Affects: core.processing.data_split.count_test_rows, core.processing.data_split.split_dataset
    How: every size from 5 to 30 rows with every percentage from 1 to 99 that ``count_test_rows`` accepts.
    """
    for rows in range(MIN_SPLIT_ROWS, 31):
        frame = pd.DataFrame({"id": range(rows)})
        for percent in range(1, 100):
            fraction = percent / 100
            if count_test_rows(rows, fraction) >= rows:
                continue
            train, test = split_dataset(frame, fraction, seed=42)
            assert len(train) >= 1
            assert len(test) >= 1
            assert len(train) + len(test) == rows


@pytest.mark.xfail(
    strict=True,
    reason="percent / 100 * rows has floating point error (0.07 * 100 = 7.000000000000001), so ceil() adds an extra row",
)
@pytest.mark.parametrize(("rows", "percent"), [(100, 7), (50, 14), (25, 28)])
def test_exact_percentage_is_not_rounded_up(rows: int, percent: int) -> None:
    """When the percentage gives a whole number of rows, no extra row is added to the test subset.

    Case: floating point error in ``percent / 100 * rows`` makes the upward rounding add one row too many.
    Affects: core.processing.data_split.count_test_rows, core.processing.data_split.split_dataset
    How: 100 rows at 7 %, 50 rows at 14 % and 25 rows at 28 %, passed as ``percent / 100`` like the interface does.
    """
    _, test = split_dataset(pd.DataFrame({"id": range(rows)}), percent / 100, seed=42)

    expected = math.ceil(percent * rows / 100)
    assert count_test_rows(rows, percent / 100) == len(test) == expected
