"""Unit tests for training, evaluating and describing linear regression models."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame

from sustentable.core.model.regression import (
    UNDEFINED,
    FitPlot,
    FitPlot3D,
    Metrics,
    compute_metrics,
    create_model,
    fit_plot,
    format_formula,
    format_metric,
    restore_model,
)

NAN = math.nan


def _line(x: list[float]) -> DataFrame:
    """Rows that lie exactly on the line y = 2x + 1."""
    return DataFrame({"x": x, "y": [2 * value + 1 for value in x]})


def _plane(a: list[float], b: list[float], offset: float = 0.0) -> DataFrame:
    """Rows on y = 3a - 2b + 5, moved up by ``offset``, plus an unselected text column."""
    return DataFrame({"a": a, "b": b, "y": [3 * i - 2 * j + 5 + offset for i, j in zip(a, b, strict=True)], "note": "row"})


@pytest.fixture
def plane_train() -> DataFrame:
    """Training rows whose inputs are not collinear, so both coefficients can be recovered."""
    return _plane([0, 1, 2, 3, 4, 5], [1, 0, 2, 5, 3, 4])


@pytest.fixture
def plane_test() -> DataFrame:
    """Test rows three units above the plane, so the model misses each of them by 3."""
    return _plane([6, 7, 8], [1, 8, 2], offset=3)


# ----------------------------------------------------------------------------
# Training and metrics
# ----------------------------------------------------------------------------


def test_simple_regression_recovers_the_line() -> None:
    """One input column gives a simple regression with the exact slope, intercept and metrics of the line.

    Case: the coefficients are not those of the fitted line, or the metrics are computed on the wrong subset sizes.
    Affects: core.model.regression.create_model, core.model.regression.RegressionModel
    How: 4 training and 2 test rows exactly on y = 2x + 1; x is the only input.
    """
    model = create_model(_line([0, 1, 2, 3]), _line([4, 5]), ["x"], "y")

    assert model.is_simple
    assert (model.inputs, model.output) == (("x",), "y")
    assert model.coefficients == pytest.approx((2.0,))
    assert model.intercept == pytest.approx(1.0)
    assert model.formula == "y = 2.0000 * x + 1.0000"
    for metrics, rows in ((model.train_metrics, 4), (model.test_metrics, 2)):
        assert metrics.r2 == pytest.approx(1.0)
        assert metrics.mse == pytest.approx(0.0, abs=1e-12)
        assert metrics.rows == rows


def test_model_is_fitted_with_the_training_subset_only() -> None:
    """Test rows with a different relation change the test metrics, never the coefficients.

    Case: the model is fitted with the test rows too (data leakage), so the test metrics are not an honest evaluation.
    Affects: core.model.regression.create_model
    How: training rows on y = 2x + 1 and two test rows far from that line; the expected test MSE and R² are worked out by hand.
    """
    train = _line([0, 1, 2, 3])
    test = DataFrame({"x": [4.0, 5.0], "y": [0.0, -10.0]})

    model = create_model(train, test, ["x"], "y")

    assert model.coefficients == pytest.approx((2.0,))
    assert model.intercept == pytest.approx(1.0)
    assert model.train_metrics.r2 == pytest.approx(1.0)
    # Predictions 9 and 11 miss by 9 and 21; the test values have a mean of -5.
    assert model.test_metrics.mse == pytest.approx((9**2 + 21**2) / 2)
    assert model.test_metrics.r2 == pytest.approx(1 - (9**2 + 21**2) / (5**2 + 5**2))


def test_multiple_regression_subtracts_the_negative_coefficient(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """Several inputs give a multiple regression whose negative coefficient is written as a subtraction.

    Case: the coefficients are assigned to the wrong inputs, or the formula shows ``+ -2.0000``.
    Affects: core.model.regression.create_model
    How: 6 training rows on y = 3a - 2b + 5 and 3 test rows 3 units above that plane; inputs a and b.
    """
    model = create_model(plane_train, plane_test, ["a", "b"], "y")

    assert not model.is_simple
    assert model.coefficients == pytest.approx((3.0, -2.0))
    assert model.intercept == pytest.approx(5.0)
    assert model.formula == "y = 3.0000 * a - 2.0000 * b + 5.0000"
    assert "+ -" not in model.formula
    assert model.train_metrics.mse == pytest.approx(0.0, abs=1e-12)
    assert model.test_metrics.mse == pytest.approx(9.0)


@pytest.mark.parametrize(
    ("slope", "intercept", "formula"),
    [(0.5, -4.0, "y = 0.5000 * x - 4.0000"), (-1.5, 2.0, "y = -1.5000 * x + 2.0000"), (-0.25, -7.0, "y = -0.2500 * x - 7.0000")],
    ids=["negative-intercept", "negative-first-coefficient", "both-negative"],
)
def test_trained_formula_with_negative_values(slope: float, intercept: float, formula: str) -> None:
    """The formula of a trained model writes its negative values with a minus sign, never as ``+ -``.

    Case: ``create_model`` builds the formula without the sign handling of ``format_formula``.
    Affects: core.model.regression.create_model
    How: lines with a negative intercept, a negative slope, and both negative; 4 training and 2 test rows on each.
    """

    def rows(x: list[float]) -> DataFrame:
        return DataFrame({"x": x, "y": [slope * value + intercept for value in x]})

    model = create_model(rows([0, 2, 4, 6]), rows([1, 3]), ["x"], "y")

    assert model.formula == formula


def test_metrics_of_known_predictions() -> None:
    """R² and the mean squared error match a hand calculation.

    Case: R² or MSE use the wrong formula, or the arguments are swapped.
    Affects: core.model.regression.compute_metrics
    How: actual values 1, 2, 3, 4 and predictions 1, 2, 3, 5; MSE 0.25 and R² 0.8.
    """
    metrics = compute_metrics([1, 2, 3, 4], [1, 2, 3, 5])

    # One error of 1 over four values; the actual values vary by 5 around their mean of 2.5.
    assert metrics.mse == pytest.approx(0.25)
    assert metrics.r2 == pytest.approx(1 - 1 / 5)
    assert metrics.rows == 4


def test_r2_is_undefined_for_a_single_row() -> None:
    """A single test row still has an error, but its R² is not a number, and no warning is raised.

    Case: R² over one row is shown as a misleading number, or scikit-learn's warning reaches the user.
    Affects: core.model.regression.create_model, core.model.regression.compute_metrics
    How: 3 training rows on y = 2x + 1 and one test row 4 units below the line, with warnings turned into errors.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = create_model(_line([0, 1, 2]), DataFrame({"x": [3.0], "y": [9.0]}), ["x"], "y")

    assert math.isnan(model.test_metrics.r2)
    assert model.test_metrics.mse == pytest.approx(4.0)


@pytest.mark.parametrize(("actual", "predicted"), [([], []), ([1, 2], [1])])
def test_metrics_need_matching_values(actual: list[float], predicted: list[float]) -> None:
    """No values, or a different number of predicted and actual values, raises ``ValueError``.

    Case: the metrics are computed on mismatched lists, or scikit-learn raises its own error.
    Affects: core.model.regression.compute_metrics
    How: two empty lists, and a list of 2 actual values with 1 prediction.
    """
    with pytest.raises(ValueError):
        compute_metrics(actual, predicted)


def test_nullable_integer_and_boolean_columns_can_be_used() -> None:
    """``Int64`` and boolean columns without missing values are accepted as inputs.

    Case: only ``float64`` and ``int64`` columns count as numeric, so valid columns are rejected.
    Affects: core.model.regression.create_model
    How: an ``Int64`` column and a boolean column on y = 2n + 1 + flag; 4 training rows and 1 test row.
    """
    train = DataFrame({"n": pd.array([0, 1, 2, 3], dtype="Int64"), "flag": [False, True, False, True], "y": [1.0, 4.0, 5.0, 8.0]})
    test = DataFrame({"n": pd.array([4], dtype="Int64"), "flag": [False], "y": [9.0]})

    model = create_model(train, test, ["n", "flag"], "y")

    # y = 2n + 1 + flag
    assert model.coefficients == pytest.approx((2.0, 1.0))
    assert model.intercept == pytest.approx(1.0)


def test_inputs_are_not_modified(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """Training, evaluating and plotting leave the subsets they receive as they were.

    Case: the model or the chart data work on the subsets in place, so the shown data changes.
    Affects: core.model.regression.create_model, core.model.regression.fit_plot
    How: the plane fixtures are used to create a model and its chart, then compared with copies taken before.
    """
    before = plane_train.copy(), plane_test.copy()

    model = create_model(plane_train, plane_test, ["a", "b"], "y")
    fit_plot(model, plane_train, plane_test)

    pd.testing.assert_frame_equal(plane_train, before[0])
    pd.testing.assert_frame_equal(plane_test, before[1])


# ----------------------------------------------------------------------------
# Invalid selections and data
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inputs", "output", "message"),
    [
        ([], "y", "at least one input"),
        (["a", "a"], "y", "only be chosen once"),
        (["a", "y"], "y", "both an input and the output"),
        (["missing"], "y", "'missing' is not available in the training subset"),
        (["a"], "note", "'note' is not numeric"),
    ],
)
def test_invalid_selection_is_rejected(plane_train: DataFrame, plane_test: DataFrame, inputs: list[str], output: str, message: str) -> None:
    """Each problem with the selected columns raises ``ValueError`` with its own explanation.

    Case: a bad selection reaches scikit-learn and fails with a message the user cannot act on.
    Affects: core.model.regression.create_model
    How: no inputs, a repeated input, the output as an input, an unknown column, and a text column as output.
    """
    with pytest.raises(ValueError, match=message):
        create_model(plane_train, plane_test, inputs, output)


@pytest.mark.parametrize(
    ("train", "test", "message"),
    [
        (DataFrame({"x": [0.0, NAN, 2.0], "y": [1.0, 3.0, 5.0]}), _line([3]), "1 missing value in the training subset"),
        (_line([0, 1, 2]), DataFrame({"x": [3.0, 4.0], "y": [NAN, NAN]}), "'y' has 2 missing values in the test subset"),
        (DataFrame({"x": [0.0, math.inf], "y": [1.0, 3.0]}), _line([3]), "'x' has infinite values in the training subset"),
        (_line([0, 1, 2]), DataFrame({"y": [7.0]}), "'x' is not available in the test subset"),
        (DataFrame([[0.0, 1.0, 1.0], [1.0, 2.0, 3.0]], columns=["x", "x", "y"]), _line([3]), "'x' appears more than once"),
        (_line([0]), _line([1]), "At least two training rows"),
        (_line([0, 1]), _line([]), "test subset is empty"),
    ],
    ids=["missing-train", "missing-test", "infinite", "absent-in-test", "repeated-label", "one-training-row", "empty-test"],
)
def test_unusable_data_is_rejected(train: DataFrame, test: DataFrame, message: str) -> None:
    """Data the model cannot be fitted or evaluated with raises an explanatory ``ValueError``.

    Case: missing or infinite values, absent columns, repeated labels or too few rows reach scikit-learn.
    Affects: core.model.regression.create_model
    How: one small pair of subsets for each problem, with input x and output y.
    """
    with pytest.raises(ValueError, match=message):
        create_model(train, test, ["x"], "y")


# ----------------------------------------------------------------------------
# Formula and metric text
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "inputs", "coefficients", "intercept", "formula"),
    [
        ("y", ["x"], [2.0], 1.0, "y = 2.0000 * x + 1.0000"),
        ("y", ["x"], [-1.5], 2.0, "y = -1.5000 * x + 2.0000"),
        ("y", ["a", "b", "c"], [3.0, -2.0, -0.5], -5.0, "y = 3.0000 * a - 2.0000 * b - 0.5000 * c - 5.0000"),
        ("y", ["x"], [1.23456], 9.87654, "y = 1.2346 * x + 9.8765"),
        ("y", ["x"], [-0.00004], -0.00004, "y = 0.0000 * x + 0.0000"),
        ("energy use", ["floor area", 42], [0.5, -0.25], 10.0, "energy use = 0.5000 * floor area - 0.2500 * 42 + 10.0000"),
    ],
    ids=["positive", "negative-first", "negative-later-and-intercept", "rounded", "rounds-to-zero", "column-names"],
)
def test_formula_format(output: str, inputs: list[object], coefficients: list[float], intercept: float, formula: str) -> None:
    """Formula values are rounded to four decimals and negative ones are subtracted.

    Case: the rounding is missing, a negative value shows ``+ -``, a rounded zero shows ``-0.0000``, or non-text labels fail.
    Affects: core.model.regression.format_formula
    How: positive, negative, rounded and almost-zero values, and labels with spaces and numbers.
    """
    assert format_formula(output, inputs, coefficients, intercept) == formula


def test_formula_decimals_can_be_changed() -> None:
    """The number of decimals of the formula is a parameter.

    Case: ``decimals`` is ignored and four decimals are always written.
    Affects: core.model.regression.format_formula
    How: coefficient 2/3 and intercept -1/3 with two decimals.
    """
    assert format_formula("y", ["x"], [2 / 3], -1 / 3, decimals=2) == "y = 0.67 * x - 0.33"


def test_formula_needs_one_coefficient_per_input() -> None:
    """A formula with a different number of coefficients and inputs raises ``ValueError``.

    Case: ``zip`` silently drops the extra input, so the formula leaves out a column.
    Affects: core.model.regression.format_formula
    How: inputs a and b with a single coefficient.
    """
    with pytest.raises(ValueError, match="one coefficient per input"):
        format_formula("y", ["a", "b"], [1.0], 0.0)


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.98766, "0.9877"), (1234567.891, "1,234,567.8910"), (-0.5, "-0.5000"), (-0.00001, "0.0000"), (NAN, UNDEFINED)],
)
def test_metric_format(value: float, text: str) -> None:
    """Metrics are rounded to four decimals, grouped by thousands, and NaN is shown as not defined.

    Case: large values are hard to read, a rounded zero shows ``-0.0000``, or NaN is shown as ``nan``.
    Affects: core.model.regression.format_metric
    How: a fraction, a large number, a negative value, an almost-zero negative value and NaN.
    """
    assert format_metric(value) == text


# ----------------------------------------------------------------------------
# Predictions and chart data
# ----------------------------------------------------------------------------


def test_predict_uses_the_input_columns_by_name(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """New rows are predicted by column name, whatever their order and extra columns.

    Case: ``predict`` takes the columns by position, so reordered rows give wrong predictions.
    Affects: core.model.regression.RegressionModel.predict
    How: model of y = 3a - 2b + 5; rows with b before a and an extra text column.
    """
    model = create_model(plane_train, plane_test, ["a", "b"], "y")

    predicted = model.predict(DataFrame({"other": ["x", "y"], "b": [0.0, 1.0], "a": [1.0, 0.0]}))

    assert predicted == pytest.approx([8.0, 3.0])


def test_predict_rejects_rows_without_an_input_column(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """Rows without one of the input columns raise ``ValueError`` naming it.

    Case: pandas raises ``KeyError``, which the interface does not explain.
    Affects: core.model.regression.RegressionModel.predict
    How: model with inputs a and b; a row with only column a.
    """
    model = create_model(plane_train, plane_test, ["a", "b"], "y")

    with pytest.raises(ValueError, match="'b' is not available in the data"):
        model.predict(DataFrame({"a": [1.0]}))


def test_simple_fit_plot_shows_both_subsets_and_the_regression_line() -> None:
    """The simple fit chart puts the input on the x axis, the output on the y axis, and a line over both subsets.

    Case: the line only spans the training inputs, or the points are not plain floats the chart can draw.
    Affects: core.model.regression.fit_plot
    How: training rows on y = 2x + 1 and test rows at x = -2 and x = 6, outside the training range.
    """
    train = _line([0, 1, 2, 3])
    test = DataFrame({"x": [-2.0, 6.0], "y": [0.0, 10.0]})
    model = create_model(train, test, ["x"], "y")

    plot = fit_plot(model, train, test)

    assert (plot.x_label, plot.y_label, plot.line_label) == ("x", "y", "Regression line")
    assert plot.train_points == ((0.0, 1.0), (1.0, 3.0), (2.0, 5.0), (3.0, 7.0))
    assert plot.test_points == ((-2.0, 0.0), (6.0, 10.0))
    assert all(type(value) is float for point in (*plot.train_points, *plot.test_points, *plot.line) for value in point)
    start, end = plot.line
    assert start == pytest.approx((-2.0, -3.0))
    assert end == pytest.approx((6.0, 13.0))


def test_two_input_fit_plot_shows_both_subsets_and_the_regression_plane(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """With two inputs the chart is three-dimensional, and its plane covers both subsets.

    Case: the plane is drawn from the wrong formula, or the test points are moved onto the plane instead of keeping their actual output.
    Affects: core.model.regression.fit_plot
    How: training rows on y = 3a - 2b + 5 and test rows 3 units above it; the plane corners and the first test point are checked.
    """
    model = create_model(plane_train, plane_test, ["a", "b"], "y")

    plot = fit_plot(model, plane_train, plane_test)

    assert type(plot) is FitPlot3D
    assert (plot.x_label, plot.y_label, plot.z_label, plot.plane_label) == ("a", "b", "y", "Regression plane")
    for points, subset in ((plot.train_points, plane_train), (plot.test_points, plane_test)):
        expected = tuple((float(row.a), float(row.b), float(row.y)) for row in subset.itertuples(index=False))
        assert points == expected
    assert all(type(value) is float for point in (*plot.train_points, *plot.test_points, *plot.plane) for value in point)
    assert [(x, y) for x, y, _ in plot.plane] == [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)]
    for a, b, height in plot.plane:
        assert height == pytest.approx(3 * a - 2 * b + 5)
    # The test rows sit three units above the plane, so the chart keeps the actual output.
    assert plot.test_points[0][2] == pytest.approx(3 * plot.test_points[0][0] - 2 * plot.test_points[0][1] + 8)


def test_multiple_fit_plot_compares_actual_and_predicted_values() -> None:
    """With three or more inputs, actual values are on the x axis and predictions on the y axis.

    Case: actual and predicted values are swapped, or the reference line does not cover every value.
    Affects: core.model.regression.fit_plot
    How: 4 training and 2 test rows with inputs a, b and c.
    """
    train = DataFrame({"a": [0, 1, 2, 3], "b": [0, 1, 0, 1], "c": [1, 0, 1, 0], "y": [1, 2, 3, 4]})
    test = DataFrame({"a": [4, 5], "b": [1, 0], "c": [0, 1], "y": [9, 6]})
    model = create_model(train, test, ["a", "b", "c"], "y")

    plot = fit_plot(model, train, test)

    assert type(plot) is FitPlot
    assert (plot.x_label, plot.y_label, plot.line_label) == ("Actual value (y)", "Predicted value (y)", "Predicted = actual")
    for points, subset in ((plot.train_points, train), (plot.test_points, test)):
        actual, predicted = zip(*points, strict=True)
        assert list(actual) == subset.y.tolist()
        assert predicted == pytest.approx(model.predict(subset))
    values = np.concatenate([train.y, test.y, model.predict(train), model.predict(test)])
    (start_x, start_y), (end_x, end_y) = plot.line
    assert (start_x, start_y, end_x, end_y) == pytest.approx((values.min(), values.min(), values.max(), values.max()))


# ----------------------------------------------------------------------------
# Restoring a model from its parameters
# ----------------------------------------------------------------------------


def test_restored_model_predicts_exactly_like_the_original(plane_train: DataFrame, plane_test: DataFrame) -> None:
    """A model restored from its parameters equals the original and predicts exactly the same values.

    Case: the restored model loses a coefficient or the intercept, or keeps a fitted estimator that is not rebuilt.
    Affects: core.model.regression.restore_model
    How: a model of y = 3a - 2b + 5 is restored from its parameters and both predict three new rows, including large values.
    """
    original = create_model(plane_train, plane_test, ["a", "b"], "y")

    restored = restore_model(
        original.inputs, original.output, original.coefficients, original.intercept, original.train_metrics, original.test_metrics
    )

    assert restored == original, "Same columns and metrics."
    assert (restored.coefficients, restored.intercept, restored.formula) == (original.coefficients, original.intercept, original.formula)
    rows = DataFrame({"a": [-3.5, 0.0, 1e6], "b": [2.25, 0.0, -7.0]})
    np.testing.assert_array_equal(restored.predict(rows), original.predict(rows))


@pytest.mark.parametrize(
    ("inputs", "output", "coefficients", "intercept", "message"),
    [
        ([], "y", [], 0.0, "at least one input"),
        (["a", "a"], "y", [1.0, 2.0], 0.0, "only be chosen once"),
        (["a", "y"], "y", [1.0, 2.0], 0.0, "both an input and the output"),
        (["a", "b"], "y", [1.0], 0.0, "exactly one coefficient per input"),
        (["a"], "y", [NAN], 0.0, "finite numbers"),
        (["a"], "y", [1.0], math.inf, "finite numbers"),
    ],
)
def test_restoring_invalid_parameters_is_rejected(
    inputs: list[str], output: str, coefficients: list[float], intercept: float, message: str
) -> None:
    """Parameters that no trained model could have raise ``ValueError``.

    Case: a damaged file gives a model that predicts NaN or fails later with an unrelated error.
    Affects: core.model.regression.restore_model
    How: no inputs, repeated inputs, the output as an input, a missing coefficient, and NaN or infinite values.
    """
    metrics = Metrics(r2=1.0, mse=0.0, rows=2)
    with pytest.raises(ValueError, match=message):
        restore_model(inputs, output, coefficients, intercept, metrics, metrics)
