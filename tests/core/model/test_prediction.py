"""Unit tests for predicting the output of a model from the values typed by the user."""

import math

import numpy as np
import pytest
from pandas import DataFrame

from sustentable.core.model.prediction import PredictionInputError, format_prediction, parse_number, predict_value
from sustentable.core.model.regression import RegressionModel, create_model


def _plane(a: list[float], b: list[float]) -> DataFrame:
    """Rows exactly on y = 3a - 2b + 5."""
    return DataFrame({"a": a, "b": b, "y": [3 * i - 2 * j + 5 for i, j in zip(a, b, strict=True)]})


@pytest.fixture
def plane_model() -> RegressionModel:
    """Multiple regression trained on rows of y = 3a - 2b + 5, so its formula can be checked by hand."""
    return create_model(_plane([0, 1, 2, 3, 4, 5], [1, 0, 2, 5, 3, 4]), _plane([6, 7], [1, 8]), ["a", "b"], "y")


@pytest.fixture
def line_model() -> RegressionModel:
    """Simple regression trained on rows of y = 2x + 1."""
    train = DataFrame({"x": [0, 1, 2, 3], "y": [1, 3, 5, 7]})
    test = DataFrame({"x": [4, 5], "y": [9, 11]})
    return create_model(train, test, ["x"], "y")


# ----------------------------------------------------------------------------
# Parsing numbers
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"), [("3.5", 3.5), ("3,5", 3.5), (" -2 ", -2.0), ("0", 0.0), ("-0,25", -0.25), (".5", 0.5), ("1e3", 1000.0)]
)
def test_numbers_accept_a_point_or_a_comma_as_decimal_separator(text: str, expected: float) -> None:
    """Typed numbers are read with either decimal separator, a sign, surrounding spaces or scientific notation.

    Case: a decimal comma, as typed with a Spanish keyboard, is rejected or read as a thousands separator.
    Affects: core.model.prediction.parse_number
    How: texts such as ``"3,5"``, ``" -2 "``, ``".5"`` and ``"1e3"``.
    """
    assert parse_number(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "abc", "3,5,1", "1,234.5", "1.234,5", "1_000", "nan", "inf", "-Infinity", "3.5.1", "12a"])
def test_text_that_is_not_a_finite_number_is_rejected(text: str) -> None:
    """Blank, ambiguous, non-numeric and non-finite text raises ``ValueError``.

    Case: ``float()`` accepts ``"nan"``, ``"inf"`` or ``"1_000"``, or a number with both separators is guessed.
    Affects: core.model.prediction.parse_number
    How: blank text, words, numbers with several separators, underscores and non-finite spellings.
    """
    with pytest.raises(ValueError, match="not a valid number"):
        parse_number(text)


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------


def test_simple_prediction_matches_the_formula_by_hand(line_model: RegressionModel) -> None:
    """A simple model predicts the value of its line.

    Case: the prediction uses the wrong coefficient or leaves out the intercept.
    Affects: core.model.prediction.predict_value
    How: model of y = 2x + 1 and x = ``"10"``; the result is 21.
    """
    assert predict_value(line_model, {"x": "10"}) == pytest.approx(21.0)


def test_multiple_prediction_matches_the_formula_by_hand(plane_model: RegressionModel) -> None:
    """A multiple model predicts the value of its plane, with each value multiplied by its own coefficient.

    Case: the typed values are passed to the model in the wrong column order.
    Affects: core.model.prediction.predict_value
    How: model of y = 3a - 2b + 5 with a = ``"2,5"`` and b = ``"-1"``; the result is 14.5.
    """
    assert predict_value(plane_model, {"a": "2,5", "b": "-1"}) == pytest.approx(3 * 2.5 - 2 * -1 + 5)


@pytest.mark.parametrize(
    "values", [{"a": "1.5", "b": "0.25"}, {"a": "1,5", "b": "0,25"}, {"a": 1.5, "b": 0.25}], ids=["point", "comma", "numbers"]
)
def test_every_accepted_form_of_a_value_gives_the_same_prediction(plane_model: RegressionModel, values: dict[str, object]) -> None:
    """Text with a point, text with a comma and numbers give the same prediction.

    Case: ``predict_value`` does not use ``parse_number``, or fails when it receives numbers instead of text.
    Affects: core.model.prediction.predict_value
    How: model of y = 3a - 2b + 5 with a = 1.5 and b = 0.25 in each form; the result is 9.
    """
    assert predict_value(plane_model, values) == pytest.approx(9.0)


def test_prediction_ignores_the_order_and_extra_values(plane_model: RegressionModel) -> None:
    """Values are matched to inputs by name, and values for other columns are ignored.

    Case: values are taken in the order they were given, or an extra value makes the prediction fail.
    Affects: core.model.prediction.predict_value
    How: model of y = 3a - 2b + 5 with b given before a, plus values for ``y`` and ``other``.
    """
    value = predict_value(plane_model, {"b": "4", "a": "7", "y": "ignored", "other": 1})

    assert value == pytest.approx(float(plane_model.predict(DataFrame({"a": [7.0], "b": [4.0]}))[0]))
    assert isinstance(value, float)


def test_missing_values_are_named(plane_model: RegressionModel) -> None:
    """Every input without a value is named in the error.

    Case: only the first missing input is reported, or blank text is treated as zero.
    Affects: core.model.prediction.predict_value, core.model.prediction.PredictionInputError
    How: model with inputs a and b; a is blank and b is not given.
    """
    with pytest.raises(PredictionInputError) as caught:
        predict_value(plane_model, {"a": "  "})

    assert caught.value.missing == ("a", "b") and caught.value.invalid == ()
    assert str(caught.value) == "Enter a value for 'a' and 'b'."


def test_values_that_are_not_numbers_are_named(plane_model: RegressionModel) -> None:
    """Every input whose value is not a number is named in the error.

    Case: the ``ValueError`` of ``parse_number`` escapes without saying which input is wrong.
    Affects: core.model.prediction.predict_value, core.model.prediction.PredictionInputError
    How: model with inputs a and b; a = ``"abc"`` and b = ``"2"``.
    """
    with pytest.raises(PredictionInputError) as caught:
        predict_value(plane_model, {"a": "abc", "b": "2"})

    assert caught.value.invalid == ("a",) and caught.value.missing == ()
    assert str(caught.value) == "The value of 'a' is not a valid number."


def test_missing_and_invalid_values_are_reported_together(plane_model: RegressionModel) -> None:
    """When some values are missing and others are invalid, one error reports both.

    Case: the first problem found stops the check, so the user has to fix the fields one at a time.
    Affects: core.model.prediction.predict_value, core.model.prediction.PredictionInputError
    How: model with inputs a and b; a = NaN and b blank.
    """
    with pytest.raises(PredictionInputError) as caught:
        predict_value(plane_model, {"a": math.nan, "b": ""})

    assert (caught.value.missing, caught.value.invalid) == (("b",), ("a",))
    assert str(caught.value) == "Enter a value for 'b'. The value of 'a' is not a valid number."


def test_input_error_is_a_value_error(plane_model: RegressionModel) -> None:
    """The input error can be caught as a ``ValueError``.

    Case: ``PredictionInputError`` does not derive from ``ValueError``, so callers that catch ``ValueError`` crash.
    Affects: core.model.prediction.PredictionInputError
    How: model with inputs a and b; both values are words.
    """
    with pytest.raises(ValueError):
        predict_value(plane_model, {"a": "x", "b": "y"})


def test_any_object_with_inputs_output_and_predict_can_be_used() -> None:
    """A model loaded from a file only needs the same interface as a created model.

    Case: ``predict_value`` requires a ``RegressionModel`` or reads attributes that a loaded model does not have.
    Affects: core.model.prediction.predict_value
    How: a minimal class with ``inputs``, ``output`` and ``predict`` that returns 10a + b; a = ``"1,5"`` and b = ``"2"``.
    """

    class Loaded:
        inputs = ("a", "b")
        output = "y"

        def predict(self, frame: DataFrame) -> np.ndarray:
            return (frame["a"] * 10 + frame["b"]).to_numpy(dtype=float)

    assert predict_value(Loaded(), {"a": "1,5", "b": "2"}) == 17.0


# ----------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "value", "decimals", "text"),
    [
        ("y", 21.0, None, "y = 21.0000"),
        ("energy", -1.234567, None, "energy = -1.2346"),
        ("y", -0.00001, None, "y = 0.0000"),
        ("y", 1.23456, 2, "y = 1.23"),
    ],
    ids=["whole", "rounded", "negative-zero", "two-decimals"],
)
def test_result_uses_the_output_name_and_the_formula_decimals(output: str, value: float, decimals: int | None, text: str) -> None:
    """The result is written as ``output = value`` with four decimals by default, never as ``-0.0000``.

    Case: the output name is missing, the decimals differ from the formula, or a tiny negative value shows ``-0.0000``.
    Affects: core.model.prediction.format_prediction
    How: whole, rounded and tiny negative values with the default decimals, and one value with two decimals.
    """
    arguments = {} if decimals is None else {"decimals": decimals}

    assert format_prediction(output, value, **arguments) == text
