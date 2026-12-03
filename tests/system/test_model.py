"""System tests for model creation: cases CP-34 to CP-38 of ``docs/test_plan.md``.

Each test follows the steps of its case on the real application, driven through the browser with Playwright.
The file browser is the only part replaced: the test chooses the file a user would select in it.
"""

import re

import pytest

from sustentable.gui.dataset_window import LINE_COLOR, TEST_COLOR, TRAIN_COLOR

OUTPUT = "median_house_value"
INCOME = ("median_income",)
INCOME_AND_AGE = ("median_income", "housing_median_age")
FOUR_INPUTS = ("total_rooms", "total_bedrooms", "households", "median_income")
DELETE_ROWS = "Delete rows with missing values"
STEPS = ("Dataset", "Split", "Preprocess", "Model", "Predict")
# Text that only each step shows, so that the step is open when it is on screen.
STEP_CONTENT = {"Split": "Random seed", "Preprocess": "Apply preprocessing", "Model": "Create model", "Predict": "Make prediction"}
PREDICTION = re.compile(r"^median_house_value = -?\d+\.\d+$")

# Number of chart marks of each color: SVG elements filled or stroked with it.
_COUNT_MARKS = """colors => colors.map(color => [...document.querySelectorAll('svg [fill], svg [stroke]')]
    .filter(node => node.getAttribute('fill') === color || node.getAttribute('stroke') === color).length)"""


def _expect_chart(app, *labels: str) -> None:
    """Check that the chart draws training points, test points of another color, the fit, and the ``labels``, all inside the window."""
    train, test, fit = app.page.evaluate(_COUNT_MARKS, [TRAIN_COLOR, TEST_COLOR, LINE_COLOR])
    assert train > 0 and test > 0, f"training points: {train}, test points: {test}"
    assert fit > 0, "the fit is not drawn"
    # The chart is drawn after the steps, whose metrics table also shows "Training" and "Test".
    app.expect_whole(*labels, index=-1)


def test_cp34_simple_model_shows_formula_metrics_and_chart(app, housing_csv):
    """A model of median_income reports its creation and shows its formula, its metrics per set and a labelled fit chart.

    Case: the formula, the metrics or the chart do not match the model, or the sets cannot be told apart.
    Affects: CP-34; gui.dataset_window.DatasetWindow.model_step_on_create_model, gui.steps.model_step, gui.controls.scatter_chart
    How: load housing.csv, confirm median_income → median_house_value, confirm the split, continue, click
    "Create model", read the message, click "OK" and read the model step.
    """
    app.load_dataset(housing_csv)
    app.select_columns(INCOME, OUTPUT)
    app.confirm_split()
    app.click("Continue")

    app.click("Create model")
    app.expect_text("Model created successfully.")
    app.click("OK")

    app.expect_text("median_house_value = 41933.8494 * median_income + 44459.7292")
    app.expect_text("Metric Training Test Determination (R²) 0.4770 0.4589 Mean squared error 6,991,447,170.1828 7,091,157,771.7655")
    _expect_chart(app, "median_income", "median_house_value", "Training", "Test", "Regression line")


def test_cp35_multiple_model_shows_negative_coefficient_and_actual_vs_predicted(app, housing_csv):
    """A model of four inputs writes its negative coefficient with a minus sign and charts actual against predicted values.

    Case: a negative coefficient is written as "+ -", or a model of several inputs gets a chart that does not fit it.
    Affects: CP-35; core.model.regression.format_formula, gui.dataset_window.DatasetWindow._show_fit
    How: load housing.csv, confirm total_rooms, total_bedrooms, households and median_income → median_house_value,
    confirm the split, delete the rows with missing values, continue, create the model and read the model step.
    """
    app.load_dataset(housing_csv)

    app.prepare_model(FOUR_INPUTS, OUTPUT, DELETE_ROWS)

    app.expect_text(
        "median_house_value = -31.3794 * total_rooms + 139.2164 * total_bedrooms + 30.9758 * households"
        " + 49239.4710 * median_income + 8557.7415"
    )
    app.expect_no_text("+ -")
    app.expect_text("Determination (R²) 0.5117 0.4971 Mean squared error 6,527,164,594.9129 6,609,145,225.3845")
    _expect_chart(app, "Actual value (median_house_value)", "Predicted value (median_house_value)", "Training", "Test", "Predicted = actual")


def test_cp36_two_input_model_shows_formula_with_negative_intercept(app, housing_csv):
    """A model of median_income and housing_median_age writes both terms and a negative intercept with a minus sign, and its metrics.

    Case: a negative intercept is written as "+ -", or the metrics of a model of two inputs are wrong.
    Affects: CP-36; core.model.regression.format_formula, gui.steps.model_step.ModelStep
    How: load housing.csv, confirm median_income and housing_median_age → median_house_value, confirm the split,
    continue, create the model and read the model step. The formula lists the inputs in the order of the dataset,
    so each term is checked on its own.
    """
    app.load_dataset(housing_csv)

    app.prepare_model(INCOME_AND_AGE, OUTPUT)

    formula = app.get(re.compile(r"^median_house_value = ")).text_content()
    assert formula.endswith(" - 11029.7493"), formula
    assert "43342.2840 * median_income" in formula and "1748.5735 * housing_median_age" in formula, formula
    assert "+ -" not in formula, formula
    app.expect_text("Determination (R²) 0.5128 0.4941 Mean squared error 6,513,066,873.6164 6,629,874,283.0482")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="found by the automation: two inputs draw the 3D plane of CP-63, not the actual against predicted chart that CP-36 expects",
)
def test_cp36_two_input_model_charts_actual_vs_predicted(app, housing_csv):
    """A model of two inputs charts actual against predicted values, with both sets, the identity line and a legend.

    Case: the model of two inputs gets a chart without the actual and predicted values.
    Affects: CP-36; gui.dataset_window.DatasetWindow._show_fit
    How: load housing.csv, confirm median_income and housing_median_age → median_house_value, confirm the split,
    continue, create the model and read the chart.
    """
    app.load_dataset(housing_csv)

    app.prepare_model(INCOME_AND_AGE, OUTPUT)

    _expect_chart(app, "Actual value (median_house_value)", "Predicted value (median_house_value)", "Training", "Test", "Predicted = actual")


def test_cp37_new_model_replaces_previous_one(app, housing_csv):
    """Creating a second model replaces the formula, metrics, chart and prediction fields, and clears the previous prediction.

    Case: parts of the previous model (prediction fields or result, chart) stay after creating another one.
    Affects: CP-37; gui.dataset_window.DatasetWindow.model_step_on_create_model, gui.steps.model_step, gui.steps.predict_step
    How: load housing.csv, create a model of median_income, describe it as "Previous model", predict 3.5; then also
    check housing_median_age, confirm the columns and the split, continue, create the model and continue to "Predict".
    """
    app.load_dataset(housing_csv)
    app.prepare_model(INCOME, OUTPUT)
    app.type_description("Previous model")
    app.click("Continue")
    app.type_input("median_income", "3.5")
    app.click("Make prediction")
    previous_prediction = app.get(PREDICTION).text_content()
    app.tab("Dataset")
    app.check_input("housing_median_age")

    app.click("Confirm columns")
    app.confirm_split()
    app.click("Continue")
    app.create_model()

    formula = app.get(re.compile(r"^median_house_value = ")).text_content()
    assert "43342.2840 * median_income" in formula and "1748.5735 * housing_median_age" in formula and formula.endswith(" - 11029.7493"), (
        formula
    )
    app.expect_text("Determination (R²) 0.5128 0.4941 Mean squared error 6,513,066,873.6164 6,629,874,283.0482")
    app.expect_text("housing.csv · multiple regression plane")
    app.expect_whole("housing_median_age", index=-1)

    app.click("Continue")

    app.expect_text("INPUTS · 2")
    assert app.page.get_by_text("e.g. 3.5", exact=True).count() == 2, "the two input fields are not empty"
    app.expect_text("PREDICTION · median_house_value —")
    app.expect_no_text(previous_prediction)


def test_cp38_steps_open_in_order(app, housing_csv):
    """The steps are labelled and ordered, and each one only opens once the previous ones are done.

    Case: a step, or the "Create model" button, can be used before the steps it depends on are complete.
    Affects: CP-38; gui.dataset_window.DatasetWindow._refresh, gui.steps.model_step.ModelStep.set_prerequisite
    How: close the start dialog and click every tab; load housing.csv with "Browse" and click every tab; confirm
    median_income → median_house_value and click every tab.
    """
    app.click("×")
    positions = [app.stable_box(app.get(step))["x"] for step in STEPS]
    assert positions == sorted(positions), f"the steps are not in order: {dict(zip(STEPS, positions, strict=True))}"
    app.expect_text("Dataset path")
    for step in STEPS[1:]:
        app.expect_tab_unavailable(step, STEP_CONTENT[step])

    app.files.choose(housing_csv)
    app.click("Browse")
    app.expect_text("housing.csv · ")
    for step in STEPS[1:]:
        app.expect_tab_unavailable(step, STEP_CONTENT[step])

    app.select_columns(INCOME, OUTPUT)
    app.tab("Dataset")
    app.expect_text("Dataset path")
    app.tab("Split")
    app.expect_text("Random seed")
    for step in STEPS[2:]:
        app.expect_tab_unavailable(step, STEP_CONTENT[step])
