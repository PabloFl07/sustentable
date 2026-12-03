"""System tests for the training and test split: cases CP-17 to CP-24 of ``docs/test_plan.md``.

Each test follows the steps of its case on the real application, driven through the browser with Playwright.
The file browser is the only part replaced: the test chooses the file a user would select in it.
"""

import pytest

INCOME = ("median_income",)
OUTPUT = "median_house_value"
FOUR_INPUTS = ("total_rooms", "total_bedrooms", "households", "median_income")
DELETE_ROWS = "Delete rows with missing values"


def test_cp17_default_split(app, housing_csv):
    """The split is only reachable after confirming the columns, starts at 20 % test with seed 42, and confirms its row counts.

    Case: the split opens before the columns are confirmed, its defaults change, or the confirmed counts are wrong.
    Affects: CP-17; gui.steps.split_step.SplitStep, gui.dataset_window.DatasetWindow.advance_on_click
    How: load housing.csv, click the "Split" tab, confirm median_income → median_house_value, read the defaults,
    click "Confirm split". The confirmation is shown in the "Split" step, so the test reopens its tab to read it.
    """
    app.load_dataset(housing_csv)
    app.expect_tab_unavailable("Split", "Random seed")

    app.select_columns(INCOME, OUTPUT)
    app.expect_text("Train: 80.0% | Test: 20.0%")
    app.expect_text("Random seed 42")

    app.confirm_split()
    app.tab("Split")
    app.expect_text("Split confirmed with seed 42. Training: 16,512 rows · Test: 4,128 rows")


@pytest.mark.parametrize(("key", "percent"), [("Home", 0.0), ("End", 100.0)], ids=["0 %", "100 %"])
def test_cp18_rejects_test_percentage_at_limits(app, housing_csv, key, percent):
    """A test percentage of 0 or 100 shows a message about the percentage and the split is not performed.

    Case: the application splits the dataset into an empty training or test set.
    Affects: CP-18; gui.steps.split_step.SplitStep.problem, gui.dataset_window.DatasetWindow.advance_on_click
    How: load housing.csv, confirm median_income → median_house_value, click the slider, press Home (0 %) or End (100 %)
    and try to click "Confirm split".
    """
    app.load_dataset(housing_csv)
    app.select_columns(INCOME, OUTPUT)
    app.click_slider()
    app.page.keyboard.press(key)
    app.expect_text(f"Test: {percent:.1f}%")

    app.click("Confirm split")

    app.expect_text("Adjust the percentage so both training and test contain rows.")
    app.expect_no_text("Apply preprocessing")


def test_cp19_accepts_test_percentages_1_and_99(app, housing_csv):
    """Test percentages of 1 and 99 are accepted and give 20,433 + 207 and 206 + 20,434 rows.

    Case: the limits next to the invalid ones are rejected, or the rows of each set are rounded wrongly.
    Affects: CP-19; gui.steps.split_step.SplitStep, core.processing.data_split.count_test_rows
    How: load housing.csv, confirm median_income → median_house_value; on the slider press Home and the right arrow,
    confirm the split; reopen "Split", press End and the left arrow, confirm again. Each confirmation is read in "Split".
    """
    app.load_dataset(housing_csv)
    app.select_columns(INCOME, OUTPUT)

    app.click_slider()
    app.page.keyboard.press("Home")
    app.page.keyboard.press("ArrowRight")
    app.expect_text("Train: 99.0% | Test: 1.0%")
    app.confirm_split()
    app.tab("Split")
    app.expect_text("Split confirmed with seed 42. Training: 20,433 rows · Test: 207 rows")

    app.click_slider()
    app.page.keyboard.press("End")
    app.page.keyboard.press("ArrowLeft")
    app.expect_text("Train: 1.0% | Test: 99.0%")
    app.confirm_split()
    app.tab("Split")
    app.expect_text("Split confirmed with seed 42. Training: 206 rows · Test: 20,434 rows")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="CP-20 failed in execution 1: a decimal seed is rounded to an integer; letters are ignored without a message",
)
@pytest.mark.parametrize("seed", ["1.5", "abc"])
def test_cp20_rejects_seed_that_is_not_an_integer(app, housing_csv, seed):
    """A seed that is not an integer shows a message saying that the seed must be an integer, and the split is not performed.

    Case: the seed field rounds or drops what the user typed and splits with a seed the user did not choose.
    Affects: CP-20; gui.steps.split_step.SplitStep.seed
    How: load housing.csv, confirm median_income → median_house_value, type 1.5 or abc as the seed, press Enter and
    click "Confirm split".
    """
    app.load_dataset(housing_csv)
    app.select_columns(INCOME, OUTPUT)
    app.type_seed(seed)

    app.click("Confirm split")

    app.expect_text("integer")
    app.expect_no_text("Apply preprocessing")


def test_cp21_same_seed_same_split_and_model(open_app, housing_csv):
    """With 30 % test and seed 7, two separate runs give the same rows, formula and metrics.

    Case: the split ignores the seed or the percentage, so the model changes between runs.
    Affects: CP-21; gui.steps.split_step.SplitStep, core.processing.data_split.split_dataset, core.model.regression
    How: twice, each time in a newly opened application: load housing.csv, confirm median_income → median_house_value,
    set the slider to 30 % and the seed to 7, confirm the split, continue and create the model.
    """
    for _ in range(2):
        app = open_app()
        app.load_dataset(housing_csv)
        app.select_columns(INCOME, OUTPUT)
        app.click_slider()
        app.press_until_test_percent(30.0)
        app.type_seed("7")
        app.expect_text("Training: 14,448 rows · Test: 6,192 rows")
        app.confirm_split()
        app.click("Continue")
        app.create_model()

        app.expect_text("median_house_value = 41992.9363 * median_income + 44112.0295")
        app.expect_text("Determination (R²) 0.4747 0.4704 Mean squared error 6,984,089,065.3806 7,075,444,651.4935")


def test_cp22_new_split_discards_preprocessing_and_model(app, housing_csv):
    """Splitting again with seed 0 discards the preprocessing and the model, and reports 158 + 49 missing values.

    Case: the preprocessed sets or the model of the previous split stay in use after the split changes.
    Affects: CP-22; gui.dataset_window.DatasetWindow (split_step_on_edited, _clear_split)
    How: load housing.csv, confirm the four inputs → median_house_value, split, delete rows with missing values,
    create the model; then type seed 0 in "Split", confirm the split and try the "Model" and "Predict" tabs.
    """
    app.load_dataset(housing_csv)
    app.prepare_model(FOUR_INPUTS, OUTPUT, DELETE_ROWS)
    app.tab("Split")
    app.type_seed("0")

    app.confirm_split()

    app.expect_text("Missing values: training 158 · test 49")
    app.expect_text("Apply preprocessing to treat the missing values before creating the model.")
    app.expect_tab_unavailable("Model", "Create model")
    app.expect_tab_unavailable("Predict", "Make prediction")
    app.expect_no_text("49239.4710 * median_income")


def test_cp23_new_columns_discard_split(app, housing_csv):
    """Confirming a different column selection discards the split, which must be repeated before preprocessing or the model.

    Case: the split, or the model trained on it, stays in use after the columns change.
    Affects: CP-23; gui.dataset_window.DatasetWindow (columns_step_on_edited, _clear_selection)
    How: load housing.csv, create a model of median_income → median_house_value; in "Dataset" also check
    housing_median_age, confirm the columns and try the "Preprocess" and "Model" tabs.
    """
    app.load_dataset(housing_csv)
    app.prepare_model(INCOME, OUTPUT)
    app.tab("Dataset")
    app.check_input("housing_median_age")

    app.click("Confirm columns")

    app.expect_text("Random seed")
    app.expect_text("Confirm split to continue.")
    app.expect_tab_unavailable("Preprocess", "Apply preprocessing")
    app.expect_tab_unavailable("Model", "Create model")
    app.expect_no_text("41933.8494 * median_income")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="CP-24 failed in execution 1: a dataset with fewer than 5 rows is split")
def test_cp24_rejects_dataset_with_fewer_than_5_rows(app, tmp_path):
    """A dataset of 4 rows shows a message explaining that it has fewer than 5 rows, and the split is not performed.

    Case: the application splits a dataset too small to train and test a model.
    Affects: CP-24; gui.steps.split_step.SplitStep.problem
    How: load four_rows.csv (columns x and y, 4 rows, as the setup script creates it), confirm x → y and click
    "Confirm split".
    """
    four_rows = tmp_path / "four_rows.csv"
    four_rows.write_text("x,y\n1,2\n2,4\n3,6\n4,8\n", encoding="utf-8")
    app.load_dataset(four_rows)
    app.select_columns(("x",), "y")

    app.click("Confirm split")

    app.expect_text("fewer than 5 rows")
    app.expect_no_text("Apply preprocessing")
