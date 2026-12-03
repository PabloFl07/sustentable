"""Tests for the dataset window.

File dialogs and error presentation are mocked; file reads and PandaGrid conversion use their real implementations.
"""

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pandas import DataFrame
from pysual import CapabilityError, GridColumn, GridRow, UiEvent, get_theme
from pysual.errors import LifecycleError

from sustentable.core.io.exceptions import CorruptedFileError, MissingFileError, UnsupportedExtensionError
from sustentable.core.io.readers import SUPPORTED_EXTENSIONS, CSVFileCheck, ExcelFileCheck, SQLiteFileCheck, get_reader
from sustentable.gui.controls import panda_grid
from sustentable.gui.controls.error_dialog import ErrorDialog
from sustentable.gui.controls.loading_spinner import LoadingSpinner
from sustentable.gui.controls.panda_grid import PandaGrid
from sustentable.gui.dataset_window import OPEN_ERROR_TITLE, DatasetWindow


@dataclass
class _SpinnerActivity:
    """Observe entry and completion while leaving the real animation unchanged."""

    started: Event = field(default_factory=Event)
    completed: Event = field(default_factory=Event)
    runs: int = 0


@pytest.fixture
def spinner_activity(monkeypatch: pytest.MonkeyPatch) -> _SpinnerActivity:
    """Observe the UI-owned animation without replacing its timing or phase updates."""
    activity = _SpinnerActivity()

    class _ObservedSpinner(LoadingSpinner):
        """Report lifecycle events around the actual spinner coroutine."""

        async def animate(self) -> None:
            """Delegate animation and report when its coroutine finishes on the UI owner."""
            activity.runs += 1
            activity.completed.clear()
            activity.started.set()
            try:
                await super().animate()
            finally:
                activity.completed.set()

    monkeypatch.setattr("sustentable.gui.dataset_window.LoadingSpinner", _ObservedSpinner)
    return activity


async def _wait_for_spinner_advance(spinner: LoadingSpinner) -> None:
    """Wait for an observable phase change with a bounded condition check."""
    initial_phase = spinner.phase
    async with asyncio.timeout(5):
        while spinner.phase == initial_phase:
            await asyncio.sleep(0.01)


def _window() -> DatasetWindow:
    """Return a window whose controls exist, without opening it."""
    window = DatasetWindow()
    window.build()
    return window


@pytest.fixture
def show_error_dialog() -> Iterator[Mock]:
    """Capture the window's requests to its reusable error control."""
    with patch.object(ErrorDialog, "show_error", autospec=True) as show:
        yield show


def test_the_window_hides_the_keyboard_focus_ring() -> None:
    """The window's theme has a fully transparent focus color, so no keyboard ring is drawn.

    Case: a theme assigned before ``build`` brings back the focus ring.
    Affects: gui.dataset_window.DatasetWindow.build, gui.dataset_window._without_focus_ring
    How: the ``modern_dark`` theme is set and the window is built.
    """
    window = DatasetWindow()
    window.theme = get_theme("modern_dark")
    window.build()
    assert window.theme.tokens.focus == "#00000000"


def test_dialog_extensions_follow_the_import_module() -> None:
    """The file dialog offers every extension the readers accept, including .csv, .xlsx, .xls, .sqlite and .db.

    Case: a new reader extension is not offered by the dialog, or a required one is missing.
    Affects: core.io.readers.SUPPORTED_EXTENSIONS
    How: the dialog extensions are compared with those of the three file checks and the required list.
    """
    assert SUPPORTED_EXTENSIONS == (
        *CSVFileCheck.extensions,
        *ExcelFileCheck.extensions,
        *SQLiteFileCheck.extensions,
    )
    for extension in (".csv", ".xlsx", ".xls", ".sqlite", ".db"):
        assert extension in SUPPORTED_EXTENSIONS


@pytest.mark.parametrize("fixture_name", ["example_csv", "example_xlsx", "example_sqlite"])
def test_show_dataset_displays_the_file(request: pytest.FixtureRequest, tmp_path: Path, fixture_name: str, show_error_dialog: Mock) -> None:
    """A valid file shows its absolute path and every cell, with numbers right-aligned.

    Case: a format is shown with the wrong cells, the path is relative, or ages are shown as text.
    Affects: gui.dataset_window.DatasetWindow.show_dataset, gui.controls.panda_grid.PandaGrid
    How: the example CSV, xlsx and SQLite copied to ``carpeta con espacios/cañón.<ext>``.
    """
    source = request.getfixturevalue(fixture_name)
    path = tmp_path / "carpeta con espacios" / f"cañón{source.suffix}"
    path.parent.mkdir()
    path.write_bytes(source.read_bytes())

    window = _window()
    asyncio.run(window.show_dataset(path))

    assert isinstance(window.dataset_grid, PandaGrid)
    assert window.dataset is not None
    assert window.dataset.equals(get_reader(path).read())
    assert window.dataset_step.path_text.text == str(path.resolve())
    assert "cañón" in window.dataset_step.path_text.text
    show_error_dialog.assert_not_called()
    assert [(column.title, column.kind, column.align) for column in window.dataset_grid.columns] == [
        ("name", "text", "left"),
        ("age", "number", "right"),
    ]
    assert [row.cells for row in window.dataset_grid.rows] == [("José", 19), ("Begoña", 21)]


def test_columns_are_listed_in_the_dataset_step_once_a_file_loads(example_csv: Path, show_error_dialog: Mock) -> None:
    """Loading a file lists its columns in the dataset step, and the split stays locked until they are confirmed.

    Case: the column picker is not filled, or the split can be opened before the columns are confirmed.
    Affects: gui.dataset_window.DatasetWindow.show_dataset, gui.steps.columns_step
    How: the example CSV loaded in a fresh window.
    """
    window = _window()
    assert not window.wizard.can_select(1)
    assert not window.advance.enabled

    asyncio.run(window.show_dataset(example_csv))

    assert window.wizard.selected_step is window.dataset_step
    assert not window.wizard.can_select(1)
    assert [check.text for check in window.columns_step._inputs] == ["name", "age"]


def test_failed_first_load_keeps_later_steps_locked(tmp_path: Path, show_error_dialog: Mock) -> None:
    """A failed first load shows an error and keeps the window on an empty dataset step.

    Case: a failed load unlocks the next steps without data.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: a missing CSV loaded in a fresh window.
    """
    window = _window()

    asyncio.run(window.show_dataset(tmp_path / "missing.csv"))

    show_error_dialog.assert_called_once()
    assert window.wizard.selected_step is window.dataset_step
    assert not window.wizard.can_select(1)
    assert not window.advance.enabled


def test_failed_load_keeps_the_previous_dataset(example_csv: Path, tmp_path: Path, show_error_dialog: Mock) -> None:
    """A damaged file shows the reader's message and keeps the previous path, table and dataset.

    Case: the failed load clears the loaded data, or shows a generic message instead of the reader's.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: the example CSV is loaded, then a PNG renamed to .csv.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_path = window.dataset_step.path_text.text
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows

    # A different name from example_csv: both fixtures would otherwise share tmp_path / "example.csv".
    damaged = tmp_path / "damaged.csv"
    damaged.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe" * 20)
    with pytest.raises(CorruptedFileError) as caught:
        get_reader(damaged).read()
    asyncio.run(window.show_dataset(damaged))

    show_error_dialog.assert_called_once_with(window.error_dialog, str(caught.value), title=OPEN_ERROR_TITLE)
    assert window.dataset_step.path_text.text == previous_path
    assert window.dataset is previous
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows


def test_show_dataset_accepts_a_relative_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, example_csv: Path, show_error_dialog: Mock
) -> None:
    """A relative path is read from the working directory and shown as absolute.

    Case: the path is shown as given, so the user cannot tell which file was loaded.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: ``ejemplo.csv`` loaded after changing the working directory to ``tmp_path``.
    """
    monkeypatch.chdir(tmp_path)
    path = Path("ejemplo.csv")
    path.write_bytes(example_csv.read_bytes())

    window = _window()
    asyncio.run(window.show_dataset(path))

    assert window.dataset_step.path_text.text == str(path.resolve())
    assert Path(window.dataset_step.path_text.text).is_absolute()
    show_error_dialog.assert_not_called()


def test_new_dataset_replaces_the_table_after_an_error(example_csv: Path, tmp_path: Path, show_error_dialog: Mock) -> None:
    """After a failed load, a valid file replaces the schema, path and dataset.

    Case: the failed load leaves an error state that blocks or corrupts the next load.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: the example CSV, then a missing file, then a one-column CSV.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    missing = tmp_path / "missing.csv"
    with pytest.raises(MissingFileError) as caught:
        get_reader(missing).read()
    asyncio.run(window.show_dataset(missing))
    show_error_dialog.assert_called_once_with(window.error_dialog, str(caught.value), title=OPEN_ERROR_TITLE)
    show_error_dialog.reset_mock()
    replacement = tmp_path / "replacement.csv"
    replacement.write_text("score\n1.5\n", encoding="utf-8")

    asyncio.run(window.show_dataset(replacement))

    assert window.dataset.equals(get_reader(replacement).read())
    assert window.dataset_step.path_text.text == str(replacement.resolve())
    show_error_dialog.assert_not_called()
    assert [column.title for column in window.dataset_grid.columns] == ["score"]
    assert [row.cells for row in window.dataset_grid.rows] == [(1.5,)]


def test_grid_validation_error_preserves_the_previous_dataset(example_csv: Path, tmp_path: Path, show_error_dialog: Mock) -> None:
    """A readable file the grid cannot show is reported and keeps the previous data.

    Case: the dataset is replaced before the grid accepts it, so the table and the data disagree.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: the example CSV, then a CSV with a cell of 4097 characters.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_path = window.dataset_step.path_text.text
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    oversized = tmp_path / "oversized.csv"
    oversized.write_text("text\n" + "x" * 4097 + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        PandaGrid(get_reader(oversized).read())

    asyncio.run(window.show_dataset(oversized))

    show_error_dialog.assert_called_once_with(window.error_dialog, str(caught.value), title=OPEN_ERROR_TITLE)
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == previous_path
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows


def test_filesystem_error_is_reported_without_losing_data(example_csv: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock) -> None:
    """An I/O error while reading is reported and keeps the previous data.

    Case: an ``OSError`` escapes the handler or clears the table.
    Affects: gui.dataset_window.DatasetWindow.show_dataset
    How: the example CSV is loaded, then the reader is simulated to raise ``OSError``.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    reader = Mock()
    reader.read.side_effect = OSError("The file became unavailable.")
    monkeypatch.setattr("sustentable.gui.dataset_window.get_reader", Mock(return_value=reader))

    asyncio.run(window.show_dataset(example_csv))

    show_error_dialog.assert_called_once_with(window.error_dialog, "The file became unavailable.", title=OPEN_ERROR_TITLE)
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows


def test_cancelled_dialog_preserves_the_entire_state(example_csv: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock) -> None:
    """Cancelling the file dialog reads nothing, shows no error and keeps the data.

    Case: a cancelled dialog is treated as an empty path and reported as an error.
    Affects: gui.dataset_window.DatasetWindow.dataset_step_on_browse
    How: the example CSV is loaded and the dialog is simulated to return nothing.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    dialog = AsyncMock(return_value=None)
    reader = Mock()
    monkeypatch.setattr(DatasetWindow, "choose_path", dialog)
    monkeypatch.setattr("sustentable.gui.dataset_window.get_reader", reader)

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    dialog.assert_awaited_once_with(title="Open dataset", extensions=SUPPORTED_EXTENSIONS)
    reader.assert_not_called()
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows
    show_error_dialog.assert_not_called()


def test_dialog_selection_loads_the_chosen_file(example_csv: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock) -> None:
    """The browse button loads the file chosen in the dialog.

    Case: the chosen path is not passed to the loader.
    Affects: gui.dataset_window.DatasetWindow.dataset_step_on_browse
    How: the dialog is simulated to return the example CSV.
    """
    window = _window()
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(return_value=example_csv))

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    assert window.dataset.equals(get_reader(example_csv).read())
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert [row.cells for row in window.dataset_grid.rows] == [("José", 19), ("Begoña", 21)]
    show_error_dialog.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        CapabilityError("File dialog unavailable."),
        OSError("The file chooser could not access the selected folder."),
        ValueError("Choose a file ending in " + ", ".join(SUPPORTED_EXTENSIONS)),
    ],
)
def test_dialog_error_preserves_data_and_allows_another_browse(
    example_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock, error: Exception
) -> None:
    """A file dialog error is reported without reading, and a later browse loads normally.

    Case: the dialog error escapes the handler, or leaves the browse button unusable.
    Affects: gui.dataset_window.DatasetWindow.dataset_step_on_browse
    How: the dialog is simulated to raise ``CapabilityError``, ``OSError`` or ``ValueError``, then to return a valid CSV.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    replacement = tmp_path / "replacement.csv"
    replacement.write_text("score\n1.5\n", encoding="utf-8")
    dialog = AsyncMock(side_effect=[error, replacement])
    reader = Mock(wraps=get_reader)
    monkeypatch.setattr(DatasetWindow, "choose_path", dialog)
    monkeypatch.setattr("sustentable.gui.dataset_window.get_reader", reader)

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    dialog.assert_awaited_once_with(title="Open dataset", extensions=SUPPORTED_EXTENSIONS)
    reader.assert_not_called()
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows
    show_error_dialog.assert_called_once_with(window.error_dialog, str(error), title=OPEN_ERROR_TITLE)
    show_error_dialog.reset_mock()

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    assert dialog.await_count == 2
    reader.assert_called_once_with(replacement)
    show_error_dialog.assert_not_called()
    assert window.dataset.equals(get_reader(replacement).read())
    assert window.dataset_step.path_text.text == str(replacement.resolve())
    assert [column.title for column in window.dataset_grid.columns] == ["score"]
    assert [row.cells for row in window.dataset_grid.rows] == [(1.5,)]


def test_unsupported_path_returned_by_dialog_is_reported(
    example_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock
) -> None:
    """A file with an unsupported extension returned by the dialog is rejected with the reader's message.

    Case: the window trusts the dialog filter and tries to read a Markdown file as data.
    Affects: gui.dataset_window.DatasetWindow.dataset_step_on_browse, gui.dataset_window.DatasetWindow.show_dataset
    How: the dialog is simulated to return ``notes.md``.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    unsupported = tmp_path / "notes.md"
    unsupported.write_text("# Not a dataset\n", encoding="utf-8")
    with pytest.raises(UnsupportedExtensionError) as caught:
        get_reader(unsupported).read()
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(return_value=unsupported))

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    show_error_dialog.assert_called_once_with(window.error_dialog, str(caught.value), title=OPEN_ERROR_TITLE)
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows


def test_closed_window_during_dialog_preserves_data_without_an_error(
    example_csv: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock
) -> None:
    """A dialog interrupted by closing the window reads nothing and shows no error.

    Case: a ``LifecycleError`` during teardown opens an error dialog on a closing window.
    Affects: gui.dataset_window.DatasetWindow.dataset_step_on_browse
    How: the dialog is simulated to raise ``LifecycleError``.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    reader = Mock()
    monkeypatch.setattr(DatasetWindow, "choose_path", AsyncMock(side_effect=LifecycleError("The owner was closed.")))
    monkeypatch.setattr("sustentable.gui.dataset_window.get_reader", reader)

    asyncio.run(window.dataset_step_on_browse(UiEvent(source=window.dataset_step)))

    reader.assert_not_called()
    show_error_dialog.assert_not_called()
    assert window.dataset is previous
    assert window.dataset_step.path_text.text == str(example_csv.resolve())
    assert window.dataset_grid.columns == previous_columns
    assert window.dataset_grid.rows == previous_rows


@pytest.mark.parametrize("read_error", [None, OSError("The dataset became unavailable.")])
def test_pending_load_keeps_controls_responsive_and_ignores_overlaps(
    example_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_error_dialog: Mock,
    read_error: OSError | None,
    spinner_activity: _SpinnerActivity,
) -> None:
    """During a load the window stays responsive, shows the spinner, ignores a second load, and recovers on success or failure.

    Case: the read blocks the UI, a second load starts in parallel, or the controls stay disabled after an error.
    Affects: gui.dataset_window.DatasetWindow.show_dataset, gui.dataset_window.DatasetWindow._busy
    How: the read is held by an event while the UI is changed and another load is requested; then it succeeds or raises ``OSError``.
    """
    window = _window()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    replacement = tmp_path / "replacement.csv"
    frame = DataFrame({"score": [1.5]})
    started, release, finished = Event(), Event(), Event()
    requested_paths: list[str | Path] = []

    def blocked_read(path: str | Path) -> tuple[str, DataFrame]:
        requested_paths.append(path)
        started.set()
        try:
            assert release.wait(5), "The test did not release the dataset reader."
            if read_error is not None:
                raise read_error
            return str(Path(path).resolve()), frame
        finally:
            finished.set()

    monkeypatch.setattr("sustentable.gui.dataset_window._read_dataset", blocked_read)

    async def exercise() -> None:
        pending = asyncio.create_task(window.show_dataset(replacement))
        try:
            assert await asyncio.to_thread(started.wait, 5), "The dataset reader did not start."
            assert window.loading_row.visible
            assert not window.dataset_step.open_dataset.enabled
            assert not window.wizard.enabled
            assert not window.advance.enabled and not window.back.enabled
            assert window.dataset is previous
            assert window.dataset_step.path_text.text == str(example_csv.resolve())
            assert window.dataset_grid.rows == previous_rows
            # This public mutation must reach Pysual's UI owner while the worker is still blocked.
            window.dataset_step.path_label.text = "The UI remains responsive"
            assert window.dataset_step.path_label.text == "The UI remains responsive"
            assert not finished.is_set()
            await _wait_for_spinner_advance(window.loading_spinner)

            await asyncio.wait_for(window.show_dataset(tmp_path / "ignored.csv"), 5)
            assert requested_paths == [replacement]
            assert window.loading_row.visible
            assert not window.dataset_step.open_dataset.enabled
            release.set()
            await asyncio.wait_for(pending, 5)
        finally:
            release.set()
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            if started.is_set():
                assert await asyncio.to_thread(finished.wait, 5)

    asyncio.run(exercise())

    assert not window.loading_row.visible
    assert window.dataset_step.open_dataset.enabled
    assert window.wizard.enabled
    assert spinner_activity.completed.is_set()
    if read_error is None:
        show_error_dialog.assert_not_called()
        assert window.dataset is frame
        assert window.dataset_step.path_text.text == str(replacement.resolve())
        assert [row.cells for row in window.dataset_grid.rows] == [(1.5,)]
    else:
        show_error_dialog.assert_called_once_with(window.error_dialog, str(read_error), title=OPEN_ERROR_TITLE)
        assert window.dataset is previous
        assert window.dataset_step.path_text.text == str(example_csv.resolve())
        assert window.dataset_grid.columns == previous_columns
        assert window.dataset_grid.rows == previous_rows


def test_cancelled_load_restores_controls_and_cannot_commit_late_results(
    example_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_error_dialog: Mock,
    spinner_activity: _SpinnerActivity,
) -> None:
    """Cancelling a load restores the controls, and its late result never replaces a newer dataset.

    Case: the cancelled worker's result is committed after a newer load, or the spinner keeps running.
    Affects: gui.dataset_window.DatasetWindow.show_dataset, gui.dataset_window.DatasetWindow._busy
    How: a held read is cancelled, another file is loaded, and the held read is released.
    """
    cancelled_path = tmp_path / "cancelled.csv"
    replacement_path = tmp_path / "replacement.csv"
    cancelled_complete = Event()

    class _ObservedWindow(DatasetWindow):
        """Signal completion on the UI owner, after the real loader has cleaned up."""

        async def show_dataset(self, path: str | Path | None = None) -> None:
            """Delegate loading and expose when the cancelled UI invocation actually finishes."""
            try:
                await super().show_dataset(path)
            finally:
                if path == cancelled_path:
                    cancelled_complete.set()

    window = _ObservedWindow()
    window.build()
    asyncio.run(window.show_dataset(example_csv))
    previous = window.dataset
    previous_columns, previous_rows = window.dataset_grid.columns, window.dataset_grid.rows
    cancelled_frame = DataFrame({"stale": [99]})
    replacement_frame = DataFrame({"current": [42]})
    started, release, finished = Event(), Event(), Event()

    def controlled_read(path: str | Path) -> tuple[str, DataFrame]:
        if path != cancelled_path:
            return str(Path(path).resolve()), replacement_frame
        started.set()
        try:
            assert release.wait(5), "The test did not release the cancelled reader."
            return str(cancelled_path.resolve()), cancelled_frame
        finally:
            finished.set()

    monkeypatch.setattr("sustentable.gui.dataset_window._read_dataset", controlled_read)

    async def exercise() -> None:
        pending = asyncio.create_task(window.show_dataset(cancelled_path))
        try:
            assert await asyncio.to_thread(started.wait, 5), "The dataset reader did not start."
            await _wait_for_spinner_advance(window.loading_spinner)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            # Pysual forwards caller cancellation to its UI loop asynchronously.
            assert await asyncio.to_thread(cancelled_complete.wait, 5), "The cancelled UI load did not finish."
            assert not window.loading_row.visible
            assert window.dataset_step.open_dataset.enabled
            assert spinner_activity.completed.is_set()
            assert window.dataset is previous
            assert window.dataset_step.path_text.text == str(example_csv.resolve())
            assert window.dataset_grid.columns == previous_columns
            assert window.dataset_grid.rows == previous_rows

            await asyncio.wait_for(window.show_dataset(replacement_path), 5)
            assert window.dataset is replacement_frame
            release.set()
            assert await asyncio.to_thread(finished.wait, 5), "The cancelled worker did not finish."
        finally:
            release.set()
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            if started.is_set():
                assert await asyncio.to_thread(finished.wait, 5)

    asyncio.run(exercise())

    show_error_dialog.assert_not_called()
    assert window.dataset is replacement_frame
    assert window.dataset_step.path_text.text == str(replacement_path.resolve())
    assert [row.cells for row in window.dataset_grid.rows] == [(42,)]
    assert not window.loading_row.visible
    assert window.dataset_step.open_dataset.enabled
    assert spinner_activity.completed.is_set()


def test_spinner_advances_during_reading_and_conversion_and_restarts_for_next_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, show_error_dialog: Mock, spinner_activity: _SpinnerActivity
) -> None:
    """The spinner moves during both the read and the grid conversion, and stops after each load.

    Case: the spinner freezes during the conversion, or keeps running after the load ends.
    Affects: gui.dataset_window.DatasetWindow._busy, gui.controls.loading_spinner.LoadingSpinner
    How: two loads in a row, each with the read and the conversion held by events.
    """
    window = _window()
    frame = DataFrame({"score": [1.5]})
    read_started, release_read, read_finished = Event(), Event(), Event()
    conversion_started, release_conversion, conversion_finished = Event(), Event(), Event()
    convert = panda_grid._grid_records

    def blocked_read(path: str | Path) -> tuple[str, DataFrame]:
        read_started.set()
        try:
            assert release_read.wait(5), "The test did not release the dataset reader."
            return str(Path(path).resolve()), frame
        finally:
            read_finished.set()

    def blocked_conversion(value: DataFrame) -> tuple[tuple[GridColumn, ...], tuple[GridRow, ...]]:
        conversion_started.set()
        try:
            assert release_conversion.wait(5), "The test did not release grid conversion."
            return convert(value)
        finally:
            conversion_finished.set()

    monkeypatch.setattr("sustentable.gui.dataset_window._read_dataset", blocked_read)
    monkeypatch.setattr(panda_grid, "_grid_records", blocked_conversion)

    async def exercise() -> None:
        for run in (1, 2):
            for event in (read_started, release_read, read_finished, conversion_started, release_conversion, conversion_finished):
                event.clear()
            spinner_activity.started.clear()
            pending = asyncio.create_task(window.show_dataset(tmp_path / f"dataset-{run}.csv"))
            try:
                assert await asyncio.to_thread(read_started.wait, 5), "The dataset reader did not start."
                assert await asyncio.to_thread(spinner_activity.started.wait, 5), "The spinner did not start."
                assert spinner_activity.runs == run
                assert window.loading_row.visible
                assert not window.dataset_step.open_dataset.enabled
                assert not spinner_activity.completed.is_set()
                await _wait_for_spinner_advance(window.loading_spinner)

                release_read.set()
                assert await asyncio.to_thread(conversion_started.wait, 5), "Grid conversion did not start."
                assert window.loading_row.visible
                await _wait_for_spinner_advance(window.loading_spinner)
                assert not conversion_finished.is_set()
                assert not spinner_activity.completed.is_set()
                release_conversion.set()
                await asyncio.wait_for(pending, 5)

                assert spinner_activity.completed.is_set()
                assert not window.loading_row.visible
                assert window.dataset_step.open_dataset.enabled
                assert window.dataset_step.path_text.text == str((tmp_path / f"dataset-{run}.csv").resolve())
                assert [row.cells for row in window.dataset_grid.rows] == [(1.5,)]
            finally:
                release_read.set()
                release_conversion.set()
                if not pending.done():
                    pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                if read_started.is_set():
                    assert await asyncio.to_thread(read_finished.wait, 5)
                if conversion_started.is_set():
                    assert await asyncio.to_thread(conversion_finished.wait, 5)
                if spinner_activity.started.is_set():
                    assert await asyncio.to_thread(spinner_activity.completed.wait, 5), "The spinner task did not stop."

    asyncio.run(exercise())
    show_error_dialog.assert_not_called()
