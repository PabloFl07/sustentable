"""Split a dataset into training and test subsets with scikit-learn."""

import math

from pandas import DataFrame
from sklearn.model_selection import train_test_split

# Fewer rows than this cannot give a meaningful training and test split.
MIN_SPLIT_ROWS = 5


def count_test_rows(total_rows: int, test_fraction: float) -> int:
    """Return how many of ``total_rows`` ``split_dataset`` puts in the test subset, rounding up.

    The product is rounded first, so floating point error (``0.07 * 100 = 7.000000000000001``) does not add a row.
    """
    return math.ceil(round(test_fraction * total_rows, 9))


def split_dataset(frame: DataFrame, test_fraction: float, seed: int) -> tuple[DataFrame, DataFrame]:
    """Shuffle the rows of ``frame`` and split them into training and test subsets.

    Args:
        frame: Dataset to split. It is not modified.
        test_fraction: Share of rows assigned to the test subset, strictly between 0 and 1.
        seed: Random seed, so the same inputs always produce the same subsets.

    Returns:
        The training and test subsets, each with a fresh ``0..n-1`` index.

    Raises:
        ValueError: If ``frame`` has fewer than ``MIN_SPLIT_ROWS`` rows, ``test_fraction`` is not strictly between 0 and 1
            or either subset would be empty.
    """
    if len(frame) < MIN_SPLIT_ROWS:
        raise ValueError(f"At least {MIN_SPLIT_ROWS} rows are needed to split the dataset; it has {len(frame)}.")
    if not 0 < test_fraction < 1:
        raise ValueError(f"The test fraction must be strictly between 0 and 1, got {test_fraction}.")
    test_rows = count_test_rows(len(frame), test_fraction)
    if test_rows >= len(frame):
        raise ValueError(f"A test fraction of {test_fraction} would leave the training subset empty.")
    # The row count is passed instead of the fraction, because scikit-learn rounds the fraction with the same floating point error.
    train, test = train_test_split(frame, test_size=test_rows, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), test.reset_index(drop=True)
