"""Tests for the guided workflow: columns, split, preprocessing, model, saving and predictions.

The window uses Pysual's real event dispatcher without a display; file and message dialogs are simulated.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from threading import Event as ThreadEvent
from threading import get_ident
from unittest.mock import AsyncMock, Mock

import onnx
import pytest
from pandas import DataFrame
from pysual import ClickEvent
from pysual.events import Dispatcher

from sustentable.core.io.export_model import ModelExportError
from sustentable.core.processing.data_processing import NanStrategy, detect_nan_values, has_nan_values
from sustentable.gui import dataset_window
from sustentable.gui.controls.confirm_dialog import ConfirmDialog
from sustentable.gui.controls.error_dialog import ErrorDialog
from sustentable.gui.dataset_window import CREATED_TITLE, MODEL_ERROR_TITLE, SAVE_ERROR_TITLE, SAVED_TITLE, DatasetWindow
from sustentable.gui.steps import split_step
from sustentable.gui.steps.model_step import NOT_SAVED
from sustentable.gui.steps.preprocess_step import STRATEGY_LABELS


class WorkflowWindow(DatasetWindow):
    """Attach Pysual's real dispatcher while leaving native presentation closed."""

    def build(self) -> None:
        """Build the production controls and enable their normal event delivery."""
        super().build()
        self._attach_dispatcher(Dispatcher())

    async def settle(self) -> None:
        """Wait for nested control events and fail on callback errors."""
        async with asyncio.timeout(5):
            await self._dispatcher.drain()

    def ui_thread_id(self) -> int:
        """Identify the UI owner so worker regressions can distinguish its thread."""
        return get_ident()

    async def choose_columns(self, inputs: tuple[int, ...] = (0,), output: int = 2) -> None:
        """Select columns through the actual radio and checkbox controls."""
        self.columns_step._outputs[output].checked = True
        for index, checkbox in enumerate(self.columns_step._inputs):
            checkbox.checked = index in inputs
        await self.settle()

    async def press_continue(self) -> None:
        """Dispatch the common footer action as a click."""
        self.advance.click.emit(ClickEvent(source=self.advance))
        await self.settle()

    async def request_step(self, index: int) -> None:
        """Exercise the same validation path as a header click or arrow key."""
        self.wizard._request_select(index)
        await self.settle()

    async def create_model(self) -> None:
        """Dispatch the model step's button as a click."""
        button = self.model_step.create_button
        button.click.emit(ClickEvent(source=button))
        await self.settle()


@pytest.fixture
def window() -> Iterator[WorkflowWindow]:
    """Dispose every control after each workflow scenario."""
    window = WorkflowWindow()
    window.build()
    yield window
    window.destroy()


def _load(path: Path) -> dict[str, object]:
    """Every metadata entry of a saved model, decoded."""
    return {prop.key: json.loads(prop.value) for prop in onnx.load(path).metadata_props}


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    """Create enough rows to exercise the existing default 80/20 split."""
    path = tmp_path / "energy.csv"
    DataFrame({"area": range(10), "occupants": range(10, 20), "energy": range(20, 30)}).to_csv(path, index=False)
    return path


async def _confirmed_split(window: WorkflowWindow, path: Path) -> None:
    """Load ``path``, confirm the first column as input and the third as output, confirm the default split and open the preprocessing step."""
    await window.show_dataset(path)
    await window.choose_columns()
    await window.press_continue()
    await window.press_continue()
    assert window.wizard.selected_index == 2


def test_guidance_confirmation_optional_steps_and_shared_preview(window: WorkflowWindow, dataset_path: Path) -> None:
    """Each step must be confirmed before the next opens, prediction needs a model, and the raw table stays visible throughout.

    Case: a later step can be opened before the previous one is confirmed, or the table is replaced while moving between steps.
    Affects: gui.dataset_window.DatasetWindow.advance_on_click, gui.dataset_window.DatasetWindow.back_on_click,
        gui.dataset_window.DatasetWindow._refresh
    How: a 10-row CSV is taken through every step, trying to jump ahead at each one.
    """

    async def exercise() -> None:
        assert window.wizard.orientation == "horizontal" and window.wizard.linear
        assert not window.advance.enabled
        await window.request_step(4)
        assert window.wizard.selected_index == 0
        await window.show_dataset(dataset_path)
        assert window.wizard.selected_index == 0
        assert "output" in window.feedback.text
        assert not window.advance.enabled
        await window.choose_columns()
        assert window.advance.enabled and window.advance.text == "Confirm columns"
        await window.request_step(4)
        assert window.wizard.selected_index == 0
        assert window.selection is None
        await window.press_continue()
        assert window.selection == (["area"], "energy")
        assert window.wizard.selected_index == 1
        assert "Training: 8 rows" in window.split_step.counts.text
        await window.request_step(3)
        assert window.wizard.selected_index == 1
        await window.press_continue()
        assert len(window.train_data) == 8 and len(window.test_data) == 2
        assert sorted([*window.train_data.area, *window.test_data.area]) == list(range(10))
        raw_rows = window.dataset_grid.rows
        assert window.preprocess_step.completed and not window.preprocess_step.has_missing_values
        await window.request_step(4)
        assert window.wizard.selected_index == 3, "Predictions need a model first."
        await window.create_model()
        assert window.wizard.steps[4] is window.predict_step and window.predict_step.optional
        await window.request_step(4)
        assert window.wizard.selected_index == 4
        assert not window.advance.enabled
        assert window.preview.visible and window.dataset_grid.visible and window.dataset_grid.rows == raw_rows
        window.back.click.emit(ClickEvent(source=window.back))
        await window.settle()
        assert window.wizard.selected_index == 3

    asyncio.run(exercise())


def test_back_preserves_results_and_column_edits_invalidate_dependents(window: WorkflowWindow, dataset_path: Path) -> None:
    """Going back keeps the results, but changing the columns discards the confirmed selection and both subsets.

    Case: going back clears the split, or a column change keeps subsets built for the old columns.
    Affects: gui.dataset_window.DatasetWindow.columns_step_on_edited, gui.dataset_window.DatasetWindow._clear_selection
    How: after a confirmed split, the user goes back to the dataset step and adds a second input.
    """

    async def exercise() -> None:
        await _confirmed_split(window, dataset_path)
        train, test = window.train_data, window.test_data
        await window.request_step(0)
        assert window.train_data is train and window.test_data is test
        assert window.columns_step.input_columns == ["area"]
        await window.choose_columns((0, 1))
        assert window.selection is None and window.train_data is None and window.test_data is None
        assert not window.wizard.can_select(1)
        assert window.columns_step.mode.text == "Multiple regression"
        await window.press_continue()
        assert window.selection == (["area", "occupants"], "energy")
        await window.press_continue()
        assert window.train_data.equals(train) and window.test_data.equals(test)

    asyncio.run(exercise())


@pytest.mark.parametrize("invalid_percentage", [0, 99, 100])
def test_split_edits_clear_results_and_empty_subsets_block_confirmation(
    window: WorkflowWindow, dataset_path: Path, invalid_percentage: int
) -> None:
    """Changing the split percentage discards the subsets, and a percentage that empties a subset cannot be confirmed.

    Case: subsets of the old percentage are kept, or a split with an empty subset is accepted.
    Affects: gui.dataset_window.DatasetWindow.split_step_on_edited, gui.steps.split_step
    How: after a confirmed split, the test percentage is set to 0, 99 or 100 and then to 40.
    """

    async def exercise() -> None:
        await _confirmed_split(window, dataset_path)
        await window.request_step(1)
        window.split_step.share.value = invalid_percentage
        await window.settle()
        assert window.train_data is None and window.test_data is None
        assert not window.advance.enabled
        assert "both training and test" in window.feedback.text
        await window.request_step(4)
        assert window.wizard.selected_index == 1
        window.split_step.share.value = 40
        await window.settle()
        assert window.advance.enabled
        await window.press_continue()
        assert len(window.train_data) == 6 and len(window.test_data) == 4

    asyncio.run(exercise())


def test_replacement_resets_workflow_but_failed_load_keeps_confirmed_results(
    window: WorkflowWindow, dataset_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a successful new dataset clears the selection, split and model; a failed one keeps them.

    Case: a failed load discards the confirmed work, or a successful one keeps results of the old dataset.
    Affects: gui.dataset_window.DatasetWindow.show_dataset, gui.dataset_window.DatasetWindow._discard_dataset,
        gui.dataset_window.DatasetWindow._may_discard_model
    How: after creating a model, a missing file and then a valid CSV are loaded, accepting the discard confirmation.
    """
    errors, confirm = Mock(), AsyncMock(return_value=True)
    monkeypatch.setattr(ErrorDialog, "show_error", errors)
    monkeypatch.setattr(ConfirmDialog, "ask", confirm)

    async def exercise() -> None:
        await _confirmed_split(window, dataset_path)
        await window.create_model()
        train, test, selected, model = window.train_data, window.test_data, window.selection, window.model
        await window.show_dataset(tmp_path / "missing.csv")
        assert "has not been saved" in confirm.call_args.args[0]
        assert errors.call_count == 1
        assert window.wizard.selected_index == 2
        assert window.train_data is train and window.test_data is test and window.selection == selected
        assert window.model is model and model is not None
        assert window.wizard.can_select(4)
        await window.show_dataset(dataset_path)
        await window.settle()
        assert window.wizard.selected_index == 0
        assert window.selection is None and window.train_data is None and window.test_data is None
        assert window.model is None and not window.fit_chart.point_series
        assert not window.columns_step.input_columns and window.columns_step.output_column is None
        assert not window.wizard.can_select(1)

    asyncio.run(exercise())


def test_output_exclusion_and_duplicate_labels_remain_supported(window: WorkflowWindow) -> None:
    """Repeated column names get distinct labels, and the column chosen as output cannot also be an input.

    Case: two columns with the same name are confused, or the output stays selected as an input.
    Affects: gui.steps.columns_step
    How: columns ``value``, ``value`` and ``42``; the second is chosen as output after checking the first two as inputs.
    """

    async def exercise() -> None:
        window.columns_step.load_columns(["value", "value", 42])
        await window.choose_columns((0, 1), output=1)
        assert [control.text for control in window.columns_step._inputs] == ["value (#1)", "value (#2)", "42"]
        assert window.columns_step.input_columns == ["value"]
        assert not window.columns_step._inputs[1].enabled
        assert not window.columns_step._inputs[1].checked
        assert window.columns_step.output_chip_texts == ["value (#2)"]
        assert window.columns_step.input_chip_texts == ["value (#1)"]

    asyncio.run(exercise())


def test_slider_preview_does_not_shuffle_and_confirmation_runs_in_worker(
    window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moving the slider only updates the counts; the split runs once, on confirmation, outside the UI thread.

    Case: every slider move shuffles the dataset, freezing the UI with large files.
    Affects: gui.steps.split_step, gui.dataset_window.DatasetWindow.advance_on_click
    How: the slider is moved through every value from 1 to 99 and then confirmed at 40.
    """
    split = split_step.split_dataset
    sampling_threads = []

    def observe_split(*args: object, **kwargs: object) -> tuple[DataFrame, DataFrame]:
        sampling_threads.append(get_ident())
        return split(*args, **kwargs)

    monkeypatch.setattr(split_step, "split_dataset", observe_split)

    async def exercise() -> None:
        await window.show_dataset(dataset_path)
        await window.press_continue()
        await window.choose_columns()
        await window.press_continue()
        for percentage in range(1, 100):
            window.split_step.share.value = percentage
            await window.settle()
        window.split_step.share.value = 40
        await window.settle()
        assert sampling_threads == [], "The preview must never shuffle or copy the dataset."
        assert window.split_step.counts.text == "Training: 6 rows · Test: 4 rows"
        await window.press_continue()
        assert len(sampling_threads) == 1
        assert sampling_threads[0] != window.ui_thread_id()
        assert len(window.train_data) == 6 and len(window.test_data) == 4

    asyncio.run(exercise())


def test_selected_seed_drives_the_split_is_shown_and_editing_it_clears_the_subsets(
    window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split uses the chosen seed, the confirmation shows it, and a new seed discards the old subsets.

    Case: the seed field is ignored, or changing it keeps subsets made with the previous seed.
    Affects: gui.steps.split_step, gui.dataset_window.DatasetWindow.split_step_on_edited
    How: a split with the default seed, then with seed 7, compared with ``split_dataset`` called directly.
    """
    split = split_step.split_dataset
    seeds = []

    def observe_split(frame: DataFrame, fraction: float, seed: int) -> tuple[DataFrame, DataFrame]:
        seeds.append(seed)
        return split(frame, fraction, seed)

    monkeypatch.setattr(split_step, "split_dataset", observe_split)

    async def exercise() -> None:
        await _confirmed_split(window, dataset_path)
        assert seeds == [split_step.SPLIT_SEED]
        await window.request_step(1)
        assert f"seed {split_step.SPLIT_SEED}" in window.feedback.text
        window.split_step.seed_input.value = 7
        await window.settle()
        assert window.train_data is None and window.test_data is None
        await window.press_continue()
        assert seeds == [split_step.SPLIT_SEED, 7]
        expected_train, expected_test = split(window.dataset, 0.2, 7)
        assert list(window.train_data.area) == list(expected_train.area)
        assert list(window.test_data.area) == list(expected_test.area)

    asyncio.run(exercise())


def test_browse_uses_the_step_handler_and_window_request_handler(
    window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dataset step's button reaches the window's handler and loads the chosen file.

    Case: the step's request is not connected to the window, so the button does nothing.
    Affects: gui.steps.dataset_step, gui.dataset_window.DatasetWindow.dataset_step_on_browse
    How: a click on the browse button with the file dialog simulated to return a 10-row CSV.
    """
    chooser = AsyncMock(return_value=dataset_path)
    monkeypatch.setattr(DatasetWindow, "choose_path", chooser)

    async def exercise() -> None:
        assert window.check_handlers(include_unbound=True) == ()
        window.dataset_step.open_dataset.click.emit(ClickEvent(source=window.dataset_step.open_dataset))
        await window.settle()
        chooser.assert_awaited_once()
        assert len(window.dataset) == 10
        assert window.dataset_step.path_text.text == str(dataset_path.resolve())

    asyncio.run(exercise())


@pytest.mark.parametrize("fail", [False, True])
def test_pending_split_stays_responsive_ignores_duplicate_clicks_and_recovers(
    window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """A slow or failed split never blocks the UI or accepts a second confirmation, and the user can continue afterwards.

    Case: the split blocks the UI, a double click splits twice, or the controls stay disabled after an error.
    Affects: gui.dataset_window.DatasetWindow.advance_on_click, gui.dataset_window.DatasetWindow._busy
    How: the split is held by an event while Continue is clicked again; then it succeeds or raises ``ValueError``.
    """
    started, release, finished = ThreadEvent(), ThreadEvent(), ThreadEvent()
    split = split_step.split_dataset
    calls = []
    errors = Mock()
    monkeypatch.setattr(ErrorDialog, "show_error", errors)

    def blocked_split(*args: object, **kwargs: object) -> tuple[DataFrame, DataFrame]:
        calls.append(get_ident())
        started.set()
        try:
            assert release.wait(5), "The test did not release the split worker."
            if fail:
                raise ValueError("Cannot split these rows.")
            return split(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(split_step, "split_dataset", blocked_split)

    async def exercise() -> None:
        await window.show_dataset(dataset_path)
        await window.press_continue()
        await window.choose_columns()
        await window.press_continue()
        pending = asyncio.create_task(window.press_continue())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert not window.wizard.enabled and not window.advance.enabled and not window.back.enabled
            assert window.loading_row.visible and window.loading_label.text == "Splitting dataset…"
            phase = window.loading_spinner.phase
            async with asyncio.timeout(5):
                while window.loading_spinner.phase == phase:
                    await asyncio.sleep(0.01)
            window.preview_label.text = "The UI remains responsive"
            assert window.preview_label.text == "The UI remains responsive"
            await window.advance_on_click(ClickEvent(source=window.advance))
            assert len(calls) == 1 and calls[0] != window.ui_thread_id()
            assert window.train_data is None and window.test_data is None
        finally:
            release.set()
            await pending
            assert await asyncio.to_thread(finished.wait, 5)
        assert window.wizard.enabled and not window.loading_row.visible
        if fail:
            errors.assert_called_once_with("Cannot split these rows.", title="Unable to split dataset")
            assert window.wizard.selected_index == 1 and window.advance.enabled
            assert window.train_data is None and window.test_data is None
            monkeypatch.setattr(split_step, "split_dataset", split)
            await window.press_continue()
        else:
            errors.assert_not_called()
        assert window.wizard.selected_index == 2
        assert len(window.train_data) == 8 and len(window.test_data) == 2

    asyncio.run(exercise())


def test_cancelled_split_discards_late_results_and_allows_retry(
    window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling a split restores navigation, and its late result never replaces a newer split.

    Case: the cancelled worker's subsets are committed after a newer split.
    Affects: gui.dataset_window.DatasetWindow.advance_on_click, gui.dataset_window.DatasetWindow._busy
    How: a held split is cancelled, a split at 40 % is confirmed, and the held split is released.
    """
    started, release, finished = ThreadEvent(), ThreadEvent(), ThreadEvent()
    split = split_step.split_dataset

    def blocked_split(*args: object, **kwargs: object) -> tuple[DataFrame, DataFrame]:
        started.set()
        try:
            assert release.wait(5)
            return split(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(split_step, "split_dataset", blocked_split)

    async def exercise() -> None:
        await window.show_dataset(dataset_path)
        await window.press_continue()
        await window.choose_columns()
        await window.press_continue()
        pending = asyncio.create_task(window.advance_on_click(ClickEvent(source=window.advance)))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            async with asyncio.timeout(5):
                while window.loading_row.visible:
                    await asyncio.sleep(0.01)
            assert window.train_data is None and window.test_data is None
            assert window.wizard.enabled and window.advance.enabled
            monkeypatch.setattr(split_step, "split_dataset", split)
            window.split_step.share.value = 40
            await window.settle()
            await window.press_continue()
            assert len(window.train_data) == 6 and len(window.test_data) == 4
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)
            assert await asyncio.to_thread(finished.wait, 5)
        assert len(window.train_data) == 6 and len(window.test_data) == 4

    asyncio.run(exercise())


@pytest.fixture
def missing_path(tmp_path: Path) -> Path:
    """Create a dataset with missing values in the input column and in an unselected column."""
    path = tmp_path / "missing.csv"
    area = [None if index in (1, 4, 7) else index for index in range(10)]
    DataFrame({"area": area, "occupants": [None] * 10, "energy": range(20, 30)}).to_csv(path, index=False)
    return path


async def _apply(window: WorkflowWindow, strategy: NanStrategy, constant: str = "") -> None:
    """Choose ``strategy`` and ``constant`` in the preprocessing step and click its apply button."""
    window.preprocess_step.strategy.selected_index = list(STRATEGY_LABELS).index(strategy)
    window.preprocess_step.constant.text = constant
    await window.settle()
    window.preprocess_step.apply_button.click.emit(ClickEvent(source=window.preprocess_step.apply_button))
    await window.settle()


def test_missing_values_block_the_model_until_preprocessing_is_applied(window: WorkflowWindow, missing_path: Path) -> None:
    """Missing values are counted per subset, and a treatment must be applied before continuing to the model.

    Case: the model step opens with missing values, or applying a treatment modifies the split itself.
    Affects: gui.dataset_window.DatasetWindow.preprocess_step_on_apply, gui.steps.preprocess_step
    How: a CSV with 3 missing inputs; MEAN, DELETE and CONSTANT -1 are applied in turn.
    """

    async def exercise() -> None:
        await _confirmed_split(window, missing_path)
        step = window.preprocess_step
        report = detect_nan_values(window.train_data, window.test_data, ["area", "energy"])
        assert step.has_missing_values and report.train.sum() + report.test.sum() == 3
        assert [row.text for row in step._rows][0] == f"area: training {report.train[0]} · test {report.test[0]}"
        assert not window.advance.enabled and "Apply preprocessing" in window.feedback.text
        await window.request_step(3)
        assert window.wizard.selected_index == 2
        assert not step.constant.enabled

        await _apply(window, NanStrategy.MEAN)
        train, test = window.preprocessed_data
        assert not has_nan_values(train, test, ["area", "energy"])
        assert test.area.isin([window.train_data.area.mean()]).sum() == report.test[0]
        assert "values filled" in step.status.text and window.advance.enabled
        assert window.train_data.area.isna().sum() == report.train[0], "The split itself is not modified."

        await _apply(window, NanStrategy.DELETE)
        train, test = window.preprocessed_data
        assert len(train) + len(test) == 7 and "rows removed" in step.status.text

        window.preprocess_step.strategy.selected_index = list(STRATEGY_LABELS).index(NanStrategy.CONSTANT)
        await window.settle()
        assert step.constant.enabled and window.preprocessed_data is None and not window.advance.enabled
        await _apply(window, NanStrategy.CONSTANT, "-1")
        assert window.preprocessed_data[0].area.min() == -1
        await window.press_continue()
        assert window.wizard.selected_index == 3

    asyncio.run(exercise())


def test_preprocessing_errors_keep_the_step_retryable(window: WorkflowWindow, missing_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-numeric constant shows an error without applying anything, and a valid one can be applied after.

    Case: the error leaves partial data applied, or the step stays blocked.
    Affects: gui.dataset_window.DatasetWindow.preprocess_step_on_apply
    How: CONSTANT with ``abc`` and then with ``0``.
    """
    errors = Mock()
    monkeypatch.setattr(ErrorDialog, "show_error", errors)

    async def exercise() -> None:
        await _confirmed_split(window, missing_path)
        await _apply(window, NanStrategy.CONSTANT, "abc")
        errors.assert_called_once()
        assert "number" in errors.call_args.args[0]
        assert window.preprocessed_data is None and not window.advance.enabled
        await _apply(window, NanStrategy.CONSTANT, "0")
        assert window.preprocessed_data is not None and window.advance.enabled

    asyncio.run(exercise())


def test_split_and_column_changes_require_preprocessing_again(window: WorkflowWindow, missing_path: Path) -> None:
    """Repeating the split or changing the columns discards the applied preprocessing.

    Case: preprocessing made for the old subsets or columns is reused.
    Affects: gui.dataset_window.DatasetWindow.split_step_on_edited, gui.dataset_window.DatasetWindow.columns_step_on_edited,
        gui.dataset_window.DatasetWindow._clear_split
    How: MEDIAN is applied, the split percentage is changed, MEDIAN is applied again and then the columns are changed.
    """

    async def exercise() -> None:
        await _confirmed_split(window, missing_path)
        await _apply(window, NanStrategy.MEDIAN)
        assert window.preprocessed_data is not None
        await window.request_step(1)
        window.split_step.share.value = 30
        await window.settle()
        assert window.preprocessed_data is None and not window.preprocess_step.has_missing_values
        await window.press_continue()
        assert window.wizard.selected_index == 2 and window.preprocessed_data is None
        await _apply(window, NanStrategy.MEDIAN)
        assert window.preprocessed_data is not None
        await window.request_step(0)
        await window.choose_columns((0, 1))
        assert window.preprocessed_data is None and not window.wizard.can_select(2)

    asyncio.run(exercise())


def test_applied_preprocessing_reloads_the_preview_and_the_counters(window: WorkflowWindow, missing_path: Path) -> None:
    """After applying a treatment the table and counters show the processed subsets, and return to the raw data when it is discarded.

    Case: the table keeps showing the raw data after the treatment, or the processed data after it is discarded.
    Affects: gui.dataset_window.DatasetWindow.preprocess_step_on_apply, gui.dataset_window.DatasetWindow._show_raw_preview,
        gui.steps.preprocess_step
    How: DELETE, then MEAN, then a change of strategy, then MEDIAN followed by a change of columns.
    """

    async def exercise() -> None:
        await _confirmed_split(window, missing_path)
        step = window.preprocess_step
        raw_rows, raw_caption = window.dataset_grid.rows, window.preview_label.text
        assert step.remaining_missing_values != (0, 0)
        original = detect_nan_values(window.train_data, window.test_data, ["area", "energy"])

        await _apply(window, NanStrategy.DELETE)
        train, test = window.preprocessed_data
        assert len(window.dataset_grid.rows) == len(train) + len(test) == 7
        assert window.preview_label.text == "missing.csv · preprocessed · training " + f"{len(train)} + test {len(test)} rows"
        assert step.remaining_missing_values == (0, 0)
        assert step.summary.text == "Missing values after preprocessing: training 0 · test 0"
        assert step._rows[0].text.startswith(f"area: training 0 (was {original.train[0]})")
        assert step._rows[1].text == "energy: training 0 · test 0"

        await _apply(window, NanStrategy.MEAN)
        assert len(window.dataset_grid.rows) == 10 and step.remaining_missing_values == (0, 0)

        window.preprocess_step.strategy.selected_index = list(STRATEGY_LABELS).index(NanStrategy.MEDIAN)
        await window.settle()
        assert window.dataset_grid.rows == raw_rows and window.preview_label.text == raw_caption
        assert step.remaining_missing_values == (int(original.train.sum()), int(original.test.sum()))
        assert "(was" not in step._rows[0].text

        await _apply(window, NanStrategy.MEDIAN)
        await window.request_step(0)
        await window.choose_columns((0,))
        await window.choose_columns((0,), output=1)
        assert window.dataset_grid.rows == raw_rows and window.preview_label.text == raw_caption

    asyncio.run(exercise())


def test_failed_preprocessing_restores_the_dataset_preview(window: WorkflowWindow, missing_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An error after a successful treatment discards it and shows the raw dataset again.

    Case: the table keeps the rows of the previous treatment after a failed one.
    Affects: gui.dataset_window.DatasetWindow.preprocess_step_on_apply, gui.dataset_window.DatasetWindow._show_raw_preview
    How: DELETE is applied, then CONSTANT with ``abc``.
    """
    monkeypatch.setattr(ErrorDialog, "show_error", Mock())

    async def exercise() -> None:
        await _confirmed_split(window, missing_path)
        raw_rows = window.dataset_grid.rows
        await _apply(window, NanStrategy.DELETE)
        assert len(window.dataset_grid.rows) == 7
        await _apply(window, NanStrategy.CONSTANT, "abc")
        assert window.preprocessed_data is None and window.dataset_grid.rows == raw_rows
        assert "(was" not in window.preprocess_step._rows[0].text

    asyncio.run(exercise())


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    """Create rows where energy = 2 * area - 3 * occupants + 50 exactly, plus a text column."""
    path = tmp_path / "model.csv"
    area = [3, 7, 1, 9, 4, 8, 2, 6, 5, 0]
    occupants = [1, 4, 2, 2, 5, 3, 0, 1, 4, 3]
    energy = [2 * a - 3 * o + 50 for a, o in zip(area, occupants, strict=True)]
    DataFrame({"area": area, "occupants": occupants, "energy": energy, "city": "Lugo"}).to_csv(path, index=False)
    return path


async def _open_model_step(window: WorkflowWindow, path: Path, inputs: tuple[int, ...]) -> None:
    """Load a dataset without missing values, confirm the columns and the default split, and open the model step."""
    await window.show_dataset(path)
    await window.choose_columns(inputs)
    for _ in range(3):
        await window.press_continue()
    assert window.wizard.selected_index == 3


def test_create_model_needs_confirmed_columns_split_and_no_missing_values(window: WorkflowWindow, missing_path: Path) -> None:
    """The create button explains each missing prerequisite and is only enabled once all are met; a new treatment discards the model.

    Case: a model is created from unconfirmed data or with missing values, or survives a change of treatment.
    Affects: gui.dataset_window.DatasetWindow.model_step_on_create_model, gui.dataset_window.DatasetWindow._model_prerequisite
    How: the button is checked at each step of a CSV with missing values; MEAN is applied, the model created, and DELETE applied.
    """

    async def exercise() -> None:
        step, button = window.model_step, window.model_step.create_button
        assert not button.enabled and "columns" in step.status.text
        await window.show_dataset(missing_path)
        await window.press_continue()
        await window.choose_columns()
        assert not button.enabled and "columns" in step.status.text
        await window.press_continue()
        assert not button.enabled and "split" in step.status.text
        await window.press_continue()
        assert not button.enabled and "missing values" in step.status.text
        await window.create_model()
        assert window.model is None

        await _apply(window, NanStrategy.MEAN)
        assert button.enabled and step.status.text.startswith("Ready")
        await window.press_continue()
        await window.create_model()
        train, test = window.preprocessed_data
        assert (window.model.train_metrics.rows, window.model.test_metrics.rows) == (len(train), len(test))

        await window.request_step(2)
        await _apply(window, NanStrategy.DELETE)
        assert window.model is None, "A new treatment changes the data, so the model must be created again."
        assert button.enabled and not step.completed

    asyncio.run(exercise())


def test_simple_model_shows_its_formula_metrics_and_fit(window: WorkflowWindow, dataset_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A simple model is trained in a worker on the confirmed subsets and shows its formula, metrics and fit chart.

    Case: the model is trained on the UI thread or on the raw data, or the chart does not replace the table on the model step.
    Affects: gui.dataset_window.DatasetWindow.model_step_on_create_model, gui.dataset_window.DatasetWindow._show_fit, gui.steps.model_step
    How: a CSV on energy = area + 20 with input area; the chart and notice are checked and steps are changed.
    """
    calls = []
    create = dataset_window.create_model

    def observe(*args: object) -> object:
        calls.append((get_ident(), args))
        return create(*args)

    monkeypatch.setattr(dataset_window, "create_model", observe)

    async def exercise() -> None:
        await _open_model_step(window, dataset_path, (0,))
        assert window.model is None and not window.advance.enabled and window.advance.text == "Continue"
        assert window.feedback.text == "Create the model to continue."
        assert window.preview.visible and not window.fit_panel.visible

        await window.create_model()
        model = window.model
        [(thread, (train, test, inputs, output))] = calls
        assert thread != window.ui_thread_id()
        assert train is window.preprocessed_data[0] and test is window.preprocessed_data[1]
        assert (inputs, output) == (["area"], "energy")
        step = window.model_step
        assert step.formula.text == model.formula == "energy = 1.0000 * area + 20.0000"
        assert [label.text for label in step.r2_values] == ["1.0000", "1.0000"]
        assert [label.text for label in step.mse_values] == ["0.0000", "0.0000"]
        assert window.notice_dialog.title == CREATED_TITLE
        assert window.notice_dialog.message_text.text == (
            "Model created successfully. Simple regression trained on 8 rows and tested on 2 rows."
        )
        assert step.status.text == NOT_SAVED
        assert window.feedback.text == NOT_SAVED
        assert step.completed and window.advance.enabled

        assert window.fit_panel.visible and not window.preview.visible
        chart = window.fit_chart
        assert chart.plane is None
        assert (chart.x_label, chart.y_label) == ("area", "energy")
        training, testing = chart.point_series
        assert (training.title, testing.title) == ("Training", "Test")
        assert (training.shape, testing.shape) == ("circle", "square") and training.color != testing.color
        assert sorted(training.points) == sorted(zip(train.area.astype(float), train.energy.astype(float), strict=True))
        assert len(testing.points) == 2
        (line,) = chart.line_series
        assert line.title == "Regression line"
        assert line.start == pytest.approx((0.0, 20.0)) and line.end == pytest.approx((9.0, 29.0))
        assert model.predict(DataFrame({"area": [100]})) == pytest.approx([120.0])

        await window.request_step(2)
        assert window.preview.visible and not window.fit_panel.visible
        await window.request_step(4)
        assert window.wizard.selected_index == 4 and window.model is model

    asyncio.run(exercise())


def test_new_model_replaces_the_previous_one_and_data_changes_discard_it(window: WorkflowWindow, model_path: Path) -> None:
    """Creating the model again replaces it; changing the columns or the split clears it and its chart.

    Case: an old model or chart stays after the data it was trained on changes.
    Affects: gui.dataset_window.DatasetWindow.model_step_on_create_model, gui.dataset_window.DatasetWindow._clear_model,
        gui.dataset_window.DatasetWindow._show_fit
    How: a simple model is created twice, the columns are changed to two inputs, a 3D model is created and the split is changed.
    """

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0,))
        await window.create_model()
        first = window.model
        step = window.model_step
        assert first.is_simple and step.formula_caption.text == "FORMULA · SIMPLE REGRESSION"
        await window.create_model()
        assert window.model is not first and window.model.formula == first.formula

        await window.request_step(0)
        await window.choose_columns((0, 1))
        assert window.model is None and not window.fit_chart.point_series and window.fit_chart.plane is None
        assert not window.fit_panel.visible
        assert step.formula.text == "Create the model to see its formula."
        assert [label.text for label in (*step.r2_values, *step.mse_values)] == ["—"] * 4
        assert not step.completed and not step.create_button.enabled

        for _ in range(3):
            await window.press_continue()
        await window.create_model()
        assert step.formula.text == "energy = 2.0000 * area - 3.0000 * occupants + 50.0000"
        assert step.formula_caption.text == "FORMULA · MULTIPLE REGRESSION"
        assert [label.text for label in step.r2_values] == ["1.0000", "1.0000"]
        assert window.fit_panel.visible
        chart = window.fit_chart
        assert (chart.x_label, chart.y_label, chart.z_label) == ("area", "occupants", "energy")
        assert chart.plane is not None and chart.plane.title == "Regression plane" and not chart.line_series
        training, testing = chart.point_series
        assert (training.shape, testing.shape) == ("circle", "square")
        assert (len(training.points), len(testing.points)) == (8, 2)
        for area, occupants, energy in (*training.points, *testing.points, *chart.plane.corners):
            assert energy == pytest.approx(2 * area - 3 * occupants + 50)

        await window.request_step(1)
        window.split_step.share.value = 30
        await window.settle()
        assert window.model is None and not window.fit_chart.point_series and window.fit_chart.plane is None

    asyncio.run(exercise())


def test_model_errors_are_reported_and_the_window_keeps_working(
    window: WorkflowWindow, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text input or a failed fit shows an error, keeps any previous model, and allows another try.

    Case: a training error escapes the handler, clears the previous model, or leaves the window disabled.
    Affects: gui.dataset_window.DatasetWindow.model_step_on_create_model
    How: a text column as input; then a valid model and a fit simulated to raise ``ValueError``.
    """
    errors = Mock()
    monkeypatch.setattr(ErrorDialog, "show_error", errors)

    async def exercise() -> None:
        await _open_model_step(window, model_path, (3,))
        await window.create_model()
        errors.assert_called_once()
        assert "'city' is not numeric" in errors.call_args.args[0]
        assert errors.call_args.kwargs == {"title": MODEL_ERROR_TITLE}
        assert window.model is None and not window.fit_panel.visible
        assert window.wizard.enabled and not window.loading_row.visible and window.model_step.create_button.enabled

        await window.request_step(0)
        await window.choose_columns((0,))
        for _ in range(3):
            await window.press_continue()
        await window.create_model()
        previous, points = window.model, window.fit_chart.point_series
        assert previous is not None

        def fail(*args: object) -> None:
            raise ValueError("The model could not be fitted: singular matrix.")

        monkeypatch.setattr(dataset_window, "create_model", fail)
        await window.create_model()
        errors.assert_called_with("The model could not be fitted: singular matrix.", title=MODEL_ERROR_TITLE)
        assert window.model is previous and window.fit_chart.point_series is points and window.fit_panel.visible
        assert window.model_step.formula.text == previous.formula
        assert window.wizard.enabled and window.model_step.create_button.enabled

    asyncio.run(exercise())


# ----------------------------------------------------------------------------
# Saving the model
# ----------------------------------------------------------------------------


@pytest.fixture
def dialogs(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, AsyncMock]:
    """Replace the error, notice and confirmation dialogs; every confirmation is accepted unless a test changes it."""
    errors, notices, confirm = Mock(), Mock(), AsyncMock(return_value=True)

    def show(dialog: ErrorDialog, *args: object, **kwargs: object) -> None:
        (notices if kwargs.get("title") == SAVED_TITLE else errors)(*args, **kwargs)

    monkeypatch.setattr(ErrorDialog, "show_error", show)
    monkeypatch.setattr(ConfirmDialog, "ask", confirm)
    return errors, notices, confirm


async def _save(window: WorkflowWindow) -> None:
    """Click the model step's save button and wait for its handlers."""
    button = window.model_step.save_button
    button.click.emit(ClickEvent(source=button))
    await window.settle()


def test_save_button_is_only_enabled_while_a_model_is_shown(window: WorkflowWindow, model_path: Path) -> None:
    """The save button is only enabled while a model is shown.

    Case: the user can save before creating a model, or after its data changed.
    Affects: gui.steps.model_step, gui.dataset_window.DatasetWindow._clear_model
    How: the button is checked before the model, after creating it and after changing the split.
    """

    async def exercise() -> None:
        button = window.model_step.save_button
        assert not button.enabled
        await _open_model_step(window, model_path, (0,))
        assert not button.enabled
        await window.create_model()
        assert button.enabled
        await window.request_step(1)
        window.split_step.share.value = 30
        await window.settle()
        assert not button.enabled

    asyncio.run(exercise())


def test_saving_writes_the_model_and_reports_its_path(
    window: WorkflowWindow, model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """Saving proposes an ONNX name, writes the model in a worker with the trimmed description, and shows the path.

    Case: the model is saved on the UI thread, without its description or columns, or the user is not told where.
    Affects: gui.dataset_window.DatasetWindow.model_step_on_save_model, gui.dataset_window.DatasetWindow._save_model
    How: a two-input model saved as ``Modelos de energía ñ/consumo`` with a description surrounded by spaces.
    """
    errors, notices, confirm = dialogs
    folder = tmp_path / "Modelos de energía ñ"
    folder.mkdir()
    chooser = AsyncMock(return_value=str(folder / "consumo"))
    monkeypatch.setattr(DatasetWindow, "choose_path", chooser)
    threads = []
    export = dataset_window.export_model

    def observe(*args: object) -> object:
        threads.append(get_ident())
        return export(*args)

    monkeypatch.setattr(dataset_window, "export_model", observe)

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0, 1))
        await window.create_model()
        window.model_step.description.text = "  Predice la energía.  "
        await _save(window)
        chooser.assert_awaited_once_with(save=True, title="Save model", suggested_name="energy_model.onnx", extensions=(".onnx",))
        confirm.assert_not_awaited()
        errors.assert_not_called()
        assert threads and threads[0] != window.ui_thread_id()
        model_file = folder / "consumo.onnx"
        metadata = _load(model_file)
        assert model_file.is_file()
        assert metadata["description"] == "Predice la energía."
        assert metadata["input_columns"] == ["area", "occupants"] and metadata["output_columns"] == ["energy"]
        notices.assert_called_once()
        assert str(model_file) in notices.call_args.args[0]
        assert window.model_step.status.text == f"Model saved to {model_file}"
        assert window.wizard.enabled and window.model_step.save_button.enabled

    asyncio.run(exercise())


def test_empty_description_warns_but_does_not_prevent_saving(
    window: WorkflowWindow, model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """Without a description the user is warned first, and can still save or go back to write one.

    Case: an empty description blocks saving, or is saved without warning.
    Affects: gui.dataset_window.DatasetWindow._save_model
    How: the warning is refused and then accepted.
    """
    _, notices, confirm = dialogs
    chooser = AsyncMock(return_value=str(tmp_path / "modelo.onnx"))
    monkeypatch.setattr(DatasetWindow, "choose_path", chooser)

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0,))
        await window.create_model()
        confirm.return_value = False
        await _save(window)
        confirm.assert_awaited_once()
        assert "no description" in confirm.call_args.args[0]
        chooser.assert_not_awaited()
        confirm.return_value = True
        await _save(window)
        assert _load(tmp_path / "modelo.onnx")["description"] == ""
        notices.assert_called_once()

    asyncio.run(exercise())


def test_cancelling_the_dialog_saves_nothing_and_shows_no_error(
    window: WorkflowWindow, model_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """Closing the save dialog without choosing a file saves nothing and shows no message.

    Case: a cancelled dialog is reported as an error or saved to an empty path.
    Affects: gui.dataset_window.DatasetWindow._save_model
    How: the save dialog is simulated to return nothing.
    """
    errors, notices, _ = dialogs
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(return_value=None))
    export = Mock()
    monkeypatch.setattr(dataset_window, "export_model", export)

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0,))
        await window.create_model()
        window.model_step.description.text = "Modelo"
        await _save(window)
        export.assert_not_called()
        errors.assert_not_called()
        notices.assert_not_called()
        assert window.notice_dialog.message_text.text.startswith("Model created successfully")
        assert window.model_step.status.text == NOT_SAVED

    asyncio.run(exercise())


def test_saving_does_not_confirm_a_separate_metadata_file(
    window: WorkflowWindow, model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """Saving does not ask to replace a separate metadata file, because the metadata is inside the ONNX file.

    Case: a leftover question about a second file blocks saving when the user refuses it.
    Affects: gui.dataset_window.DatasetWindow._save_model
    How: a model saved with every confirmation simulated to be refused.
    """
    _, notices, confirm = dialogs
    model_file = tmp_path / "modelo.onnx"
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(return_value=str(model_file)))

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0,))
        await window.create_model()
        window.model_step.description.text = "Modelo"
        confirm.return_value = False
        await _save(window)
        confirm.assert_not_awaited()
        assert _load(model_file)["description"] == "Modelo"
        notices.assert_called_once()
        assert str(model_file) in notices.call_args.args[0]

    asyncio.run(exercise())


def test_save_errors_are_reported_and_the_user_can_retry(
    window: WorkflowWindow, model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """A permission error is reported, the model is kept, and saving can be retried.

    Case: a save error escapes the handler, discards the model, or leaves the save button disabled.
    Affects: gui.dataset_window.DatasetWindow._save_model
    How: the export is simulated to raise ``ModelExportError`` once and then works.
    """
    errors, notices, _ = dialogs
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(return_value=str(tmp_path / "modelo.onnx")))
    export = dataset_window.export_model

    def denied(*args: object) -> None:
        raise ModelExportError(f"There is no permission to save the model in '{tmp_path}'. Choose another folder.")

    monkeypatch.setattr(dataset_window, "export_model", denied)

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0,))
        await window.create_model()
        window.model_step.description.text = "Modelo"
        await _save(window)
        errors.assert_called_once()
        assert "no permission" in errors.call_args.args[0] and errors.call_args.kwargs == {"title": SAVE_ERROR_TITLE}
        notices.assert_not_called()
        assert window.model is not None and window.wizard.enabled and window.model_step.save_button.enabled
        monkeypatch.setattr(dataset_window, "export_model", export)
        await _save(window)
        assert (tmp_path / "modelo.onnx").is_file()
        notices.assert_called_once()

    asyncio.run(exercise())


def test_saved_model_tracks_description_changes_and_proposes_the_same_file_again(
    window: WorkflowWindow, model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dialogs: tuple[Mock, Mock, AsyncMock]
) -> None:
    """A model is unsaved until saved, editing its description makes it unsaved again, and saving again proposes the same file.

    Case: the unsaved state is not tracked, spaces around the description count as a change, or a new model keeps the old file.
    Affects: gui.dataset_window.DatasetWindow._save_model, gui.dataset_window.DatasetWindow.model_step_on_edited, gui.steps.model_step
    How: a model is created, saved, edited, saved again, given extra spaces, and created again.
    """
    folder = tmp_path / "Modelos de energía ñ"
    folder.mkdir()
    model_file = folder / "consumo.onnx"
    chooser = AsyncMock(return_value=str(model_file))
    monkeypatch.setattr(DatasetWindow, "choose_path", chooser)

    async def exercise() -> None:
        step = window.model_step
        await _open_model_step(window, model_path, (0,))
        assert not step.has_unsaved_changes, "There is no model yet."
        await window.create_model()
        assert step.has_unsaved_changes and step.saved_path is None
        assert step.status.text == NOT_SAVED and window.feedback.text == NOT_SAVED
        step.description.text = "Primera versión"
        await _save(window)
        assert not step.has_unsaved_changes and step.saved_path == model_file

        step.description.text = "Segunda versión"
        await window.settle()
        assert step.has_unsaved_changes
        assert step.status.text == f"Model saved to {model_file}. The description has unsaved changes."
        assert window.feedback.text == step.status.text
        await _save(window)
        assert chooser.await_args.kwargs == {
            "save": True,
            "title": "Save model",
            "extensions": (".onnx",),
            "suggested_name": "consumo.onnx",
            "initial_directory": str(folder),
        }
        assert not step.has_unsaved_changes and step.status.text == f"Model saved to {model_file}"
        assert _load(model_file)["description"] == "Segunda versión"

        step.description.text = "  Segunda versión \n"
        await window.settle()
        assert not step.has_unsaved_changes, "Surrounding blank space is not saved, so removing it changes nothing."
        await window.create_model()
        assert step.has_unsaved_changes and step.saved_path is None, "A new model has not been saved yet."

    asyncio.run(exercise())


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------


async def _predict(window: WorkflowWindow, **values: str) -> None:
    """Type ``values`` in the prediction fields and click the prediction button."""
    for column, text in values.items():
        window.predict_step.fields[column].text = text
    button = window.predict_step.predict_button
    button.click.emit(ClickEvent(source=button))
    await window.settle()


def test_prediction_step_is_disabled_until_a_model_exists(window: WorkflowWindow, model_path: Path) -> None:
    """Without a model the prediction step has no fields, its button is disabled and it cannot be opened.

    Case: the user can open the prediction step and predict without a model.
    Affects: gui.steps.predict_step, gui.dataset_window.DatasetWindow.advance_on_click
    How: the step is checked before and after creating a two-input model.
    """

    async def exercise() -> None:
        step = window.predict_step
        assert step.model is None and not step.fields and not step.predict_button.enabled
        assert step.status.text == "Create or load a model to make predictions."
        await _open_model_step(window, model_path, (0, 1))
        await window.request_step(4)
        assert window.wizard.selected_index == 3
        await window.create_model()
        assert step.model is window.model and step.predict_button.enabled
        await window.press_continue()
        assert window.wizard.selected_step is step

    asyncio.run(exercise())


def test_prediction_with_the_created_model_shows_the_output_value(window: WorkflowWindow, model_path: Path) -> None:
    """The prediction step has one field per input and shows the output with the formula decimals, using comma or point.

    Case: the fields are not those of the model, or one decimal separator gives a different result.
    Affects: gui.steps.predict_step
    How: model of energy = 2 area - 3 occupants + 50; area 10 and occupants 2,5, then 10.0 and 2.5.
    """

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0, 1))
        await window.create_model()
        step = window.predict_step
        assert list(step.fields) == ["area", "occupants"]
        await _predict(window, area="10", occupants="2,5")
        assert step.result.text == "energy = 62.5000" and not step.has_error
        await _predict(window, area="10.0", occupants="2.5")
        assert step.result.text == "energy = 62.5000"

    asyncio.run(exercise())


def test_prediction_errors_name_the_fields_and_the_user_can_retry(window: WorkflowWindow, model_path: Path) -> None:
    """Missing and non-numeric values are reported by field, and a correct value then gives the prediction.

    Case: an input error escapes the handler, leaves an old result shown, or blocks the step.
    Affects: gui.steps.predict_step
    How: occupants empty, then ``tres``, then 1.
    """

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0, 1))
        await window.create_model()
        step = window.predict_step
        await _predict(window, area="3")
        assert step.has_error and step.status.text == "Enter a value for 'occupants'." and step.result.text == "—"
        await _predict(window, occupants="tres")
        assert step.has_error and step.status.text == "The value of 'occupants' is not a valid number."
        await _predict(window, occupants="1")
        assert not step.has_error and step.result.text == "energy = 53.0000"
        assert window.wizard.enabled

    asyncio.run(exercise())


def test_new_or_discarded_models_regenerate_the_fields_and_clear_the_result(window: WorkflowWindow, model_path: Path) -> None:
    """The fields follow the current model's inputs, and a previous prediction is never left shown.

    Case: fields of the old model remain, or the old result is shown for the new model.
    Affects: gui.steps.predict_step, gui.dataset_window.DatasetWindow._clear_model
    How: a prediction with two inputs, a change to one input, a new model, a prediction and another new model.
    """

    async def exercise() -> None:
        await _open_model_step(window, model_path, (0, 1))
        await window.create_model()
        step = window.predict_step
        await _predict(window, area="1", occupants="1")
        assert step.result.text != "—"

        await window.request_step(0)
        await window.choose_columns((0,))
        assert step.model is None and not step.fields and step.result.text == "—" and not step.predict_button.enabled

        for _ in range(3):
            await window.press_continue()
        await window.create_model()
        assert list(step.fields) == ["area"] and step.fields["area"].text == "" and step.result.text == "—"
        await _predict(window, area="0")
        assert step.result.text == f"energy = {window.model.intercept:.4f}"
        await window.create_model()
        assert step.fields["area"].text == "" and step.result.text == "—"

    asyncio.run(exercise())


@pytest.mark.parametrize(("rows", "problem"), [(4, "At least 5 rows are needed to split the dataset; it has 4."), (5, "")])
def test_split_step_needs_at_least_five_rows(rows: int, problem: str) -> None:
    """A dataset with fewer than five rows cannot be split, whatever the percentage."""
    step = split_step.SplitStep()
    step.reset(DataFrame({"area": range(rows), "energy": range(rows)}))

    assert step.problem == problem
