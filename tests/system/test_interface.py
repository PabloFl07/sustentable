"""System tests for the interface and user experience: cases CP-57 to CP-60 of ``docs/test_plan.md``.

Each test follows the steps of its case on the real application, driven through the browser with Playwright.
The file browser is the only part replaced: the test chooses the file a user would select in it.
"""

import re
import sqlite3
from pathlib import Path

import pytest

OUTPUT = "median_house_value"
INCOME = ("median_income",)
FOUR_INPUTS = ("total_rooms", "total_bedrooms", "households", "median_income")
DELETE_ROWS = "Delete rows with missing values"
# Half of the reference screen of CP-60, as when the window is dragged to half the screen.
HALF_SCREEN = {"width": 683, "height": 768}
# The controls that section 3 of the test plan lists for each step, after the flow of CP-60, and the footer buttons.
STEP_CONTROLS = {
    "Dataset": ("Dataset path", "Browse", "INPUTS (X)", "OUTPUT (Y)"),
    "Split": ("Train: 80.0% | Test: 20.0%", "Random seed", "Training: 16,512 rows · Test: 4,128 rows"),
    "Preprocess": ("Missing values after preprocessing: training 0 · test 0", "Strategy", "Constant value", "Apply preprocessing"),
    "Model": (
        "Create model",
        "Load model",
        "Save model",
        "FORMULA · MULTIPLE REGRESSION",
        "METRICS",
        "Determination (R²)",
        "Mean squared error",
        "0.5117",
        "6,609,145,225.3845",
        "DESCRIPTION",
    ),
    "Predict": ("INPUTS · 4", "Make prediction", "PREDICTION · median_house_value"),
}
FOOTER = ("Back", "Continue")
# What a message must not contain: a traceback, a Python exception class or a path to Python code.
TECHNICAL = re.compile(r"Traceback|\b[A-Z]\w*(Error|Exception)\b|site-packages|\.py\b|File \"")


def _sqlite(path: Path, *statements: str) -> Path:
    """Create a SQLite database at ``path`` and run ``statements`` on it."""
    connection = sqlite3.connect(path)
    with connection:
        for statement in statements:
            connection.execute(statement)
    connection.close()
    return path


def _write(path: Path, content: bytes) -> Path:
    """Write ``content`` to ``path`` and return the path."""
    path.write_bytes(content)
    return path


# The invalid datasets of section 2.2 of the test plan, made as the setup script makes them; housing.db is replaced by
# a small database, which gives the same error.
INVALID_DATASETS = {
    "CP-06 empty.csv": lambda folder: _write(folder / "empty.csv", b""),
    "CP-07 header_only.csv": lambda folder: _write(folder / "header_only.csv", b"x,y\n"),
    "CP-08 fake.csv": lambda folder: _sqlite(folder / "fake.csv", "CREATE TABLE t (x)", "INSERT INTO t VALUES (1)"),
    "CP-08 fake.xlsx": lambda folder: _write(folder / "fake.xlsx", b"x,y\n1,2\n2,4\n"),
    "CP-09 no_tables.db": lambda folder: _sqlite(folder / "no_tables.db", "PRAGMA user_version = 1"),
    "CP-10 two_tables.db": lambda folder: _sqlite(folder / "two_tables.db", "CREATE TABLE a (x)", "CREATE TABLE b (x)"),
}
OPEN_ERROR = "Unable to open dataset"


def test_cp57_start_offers_dataset_and_model(app):
    """At startup the window explains that one can start from a dataset or from a saved model, and offers both.

    Case: the application opens without saying how to begin, or without one of the two ways to start.
    Affects: CP-57; gui.start_screen.StartScreen, gui.dataset_window.DatasetWindow._present_start_screen
    How: open the application and read the window.
    """
    app.expect_text("How do you want to start? Open a model you saved before, or load a dataset to create a new one.")
    app.expect_whole("Load model", "Load dataset")


def test_cp58_file_name_and_model_always_visible(app, housing_csv, tmp_path):
    """Through the whole flow the window shows the loaded file's name and, once a model exists, that there is one.

    Case: changing step or opening a dialog hides which file is loaded or whether a model exists.
    Affects: CP-58; gui.dataset_window.DatasetWindow (preview_label, fit_label, wizard)
    How: load housing.csv, create a model of median_income → median_house_value, continue, go back to "Model",
    save it without description as "status" and type "change" as the description, checking the window after each step.
    The step bar marks a completed step with a tick instead of its number, so the model step shows no "4".
    """

    def check(model: bool) -> None:
        app.expect_text("housing.csv")
        if model:
            app.expect_no_text(" 4 Model ")

    app.load_dataset(housing_csv)
    check(model=False)
    app.check_input(*INCOME)
    check(model=False)
    app.choose_output(OUTPUT)
    check(model=False)
    app.click("Confirm columns")
    check(model=False)
    app.confirm_split()
    check(model=False)
    app.click("Continue")
    check(model=False)
    app.create_model()
    check(model=True)
    app.click("Continue")
    check(model=True)
    app.tab("Model")
    check(model=True)
    app.files.choose(tmp_path / "status")
    app.click("Save model")
    check(model=True)
    app.click("Save without description")
    app.expect_text("Model saved to:")
    check(model=True)
    app.click("OK")
    check(model=True)
    app.type_description("change")
    check(model=True)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="found by the automation: after creating a model nothing says that it is not saved (execution 1 marked CP-58 Pass)",
)
def test_cp58_new_model_shown_as_not_saved(app, housing_csv):
    """Right after a model is created, the window says that it is not saved.

    Case: the user cannot tell that a new model would be lost when closing the application.
    Affects: CP-58; gui.dataset_window.DatasetWindow._refresh, gui.steps.model_step.ModelStep.status
    How: load housing.csv, create a model of median_income → median_house_value and read the window.
    """
    app.load_dataset(housing_csv)

    app.prepare_model(INCOME, OUTPUT)

    app.wait_idle()
    assert re.search(r"not (been )?saved|unsaved", app.text(), re.IGNORECASE), app.text()


def test_cp58_saved_model_then_unsaved_description(app, housing_csv, tmp_path):
    """After saving, the window says the model is saved; after editing the description, that it has unsaved changes.

    Case: the save status does not follow saving or a later edit of the description.
    Affects: CP-58; gui.steps.model_step.ModelStep (show_saved, has_unsaved_changes), gui.dataset_window.DatasetWindow._save_model
    How: load housing.csv, create a model of median_income → median_house_value, save it without description as
    "status" (the browser adds .onnx), close the message and type "change" as the description.
    """
    app.load_dataset(housing_csv)
    app.prepare_model(INCOME, OUTPUT)
    app.files.choose(tmp_path / "status")
    app.click("Save model")
    app.click("Save without description")
    app.click("OK")

    app.expect_text(f"Model saved to {tmp_path / 'status.onnx'}")
    app.expect_no_text("unsaved changes")

    app.type_description("change")

    app.expect_text(f"Model saved to {tmp_path / 'status.onnx'}. The description has unsaved changes.")


@pytest.mark.parametrize("case", INVALID_DATASETS)
def test_cp59_error_messages_are_pop_ups_without_technical_details(app, tmp_path, case):
    """An invalid dataset shows its error in the same pop-up, titled and with an "OK" button, with no technical details.

    Case: an error is shown in a different place, or leaks a traceback, an exception class or a library path.
    Affects: CP-59; gui.dataset_window.DatasetWindow (_browse_dataset, show_dataset), gui.controls.error_dialog
    How: for each invalid file of CP-06 to CP-10, created in a temporary folder: close the start dialog, click
    "Browse", choose the file and read the message. The start dialog is closed first because an error cannot open over
    it (see the next test). The other messages of CP-59 belong to cases this file does not run.
    """
    app.click("×")
    app.files.choose(INVALID_DATASETS[case](tmp_path))

    app.click("Browse")

    app.expect_text(OPEN_ERROR)
    app.expect_whole("OK")
    message = app.text().split(OPEN_ERROR, 1)[1].rsplit("OK", 1)[0]
    assert len(message.split()) >= 3, f"the message does not explain the error: {message!r}"
    assert not TECHNICAL.search(message), f"the message has technical details: {message!r}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="found by the automation: an error cannot open over the start dialog (LifecycleError), and the window stays on 'Loading dataset…'",
)
def test_cp59_error_message_shown_over_start_dialog(app, tmp_path):
    """An invalid dataset chosen from the start dialog shows its error message, as when it is chosen with "Browse".

    Case: the error of a file chosen in the start dialog is never shown, so the user gets no message.
    Affects: CP-59 (with the steps of CP-07); gui.dataset_window.DatasetWindow.show_dataset, gui.controls.error_dialog
    How: click "Load dataset" in the start dialog, choose header_only.csv (only the header x,y) and read the window.
    """
    app.files.choose(INVALID_DATASETS["CP-07 header_only.csv"](tmp_path))

    app.click("Load dataset")

    app.expect_text(OPEN_ERROR)


def _complete_flow(app, housing_csv: Path) -> None:
    """Steps 2 to 12 of CP-60: a model of four inputs, after deleting the rows with missing values."""
    app.load_dataset(housing_csv)
    app.prepare_model(FOUR_INPUTS, OUTPUT, DELETE_ROWS)


def _cut_off(step: str, reason: str) -> object:
    """A parameter for ``step`` that is expected to fail because a control is cut off, as ``reason`` describes."""
    return pytest.param(step, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"found by the automation: {reason}"))


@pytest.mark.parametrize(
    "step",
    ["Dataset", "Split", _cut_off("Preprocess", "the label 'Constant value' is shortened to 'Constant val…'"), "Model", "Predict"],
)
def test_cp60_every_control_visible_on_reference_screen(app, housing_csv, step):
    """On a 1366 × 768 screen, every control of the step is drawn whole and inside the window.

    Case: a control is cut off or out of reach at the smallest screen size the application supports.
    Affects: CP-60; gui.dataset_window.DatasetWindow.build and the layout of the gui.steps modules
    How: the browser window is the 1366 × 768 screen; load housing.csv, create a model of total_rooms, total_bedrooms,
    households and median_income → median_house_value after deleting the rows with missing values, open the step
    and check its controls of section 3 and the footer buttons.
    """
    _complete_flow(app, housing_csv)

    app.tab(step)

    app.expect_whole(*STEP_CONTROLS[step], *FOOTER)


@pytest.mark.parametrize(
    "step",
    [
        "Dataset",
        "Split",
        _cut_off("Preprocess", "the missing values summary and 'Constant value' are shortened"),
        _cut_off("Model", "the formula caption is shortened and the metrics table is cut off"),
        "Predict",
    ],
)
def test_cp60_controls_rearrange_at_half_screen(app, housing_csv, step):
    """With the window at half the screen, every control of the step is drawn whole and none covers another.

    Case: the layout does not adapt to a smaller window, so controls are cut off or overlap.
    Affects: CP-60; gui.dataset_window.DatasetWindow.build and the layout of the gui.steps modules
    How: same flow as the previous test, then the window is shrunk to 683 × 768, the step is opened and its controls
    of section 3 and the footer buttons are checked.
    """
    _complete_flow(app, housing_csv)
    app.page.set_viewport_size(HALF_SCREEN)

    app.tab(step)

    app.expect_whole(*STEP_CONTROLS[step], *FOOTER)
    app.expect_apart(*STEP_CONTROLS[step], *FOOTER)
