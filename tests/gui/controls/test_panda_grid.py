"""Tests for converting dataframes into a reusable, atomic grid snapshot."""

import asyncio
from datetime import datetime
from threading import Event

import numpy as np
import pytest
from pandas import NA, DataFrame, NaT, Series
from pandas.testing import assert_frame_equal
from pysual import DataGrid, GridColumn, GridRow

from sustentable.gui.controls import panda_grid
from sustentable.gui.controls.panda_grid import PandaGrid


class _BrokenText:
    """Represent a value whose display conversion fails."""

    def __str__(self) -> str:
        raise ValueError("Cannot render this value.")


def test_constructor_loads_a_frame_and_forwards_control_properties() -> None:
    """A grid built from a dataframe shows its rows and keeps the layout properties it is given.

    Case: the constructor swallows ``flex`` or ``min_height``, or does not load the frame.
    Affects: gui.controls.panda_grid.PandaGrid.__init__
    How: a one-column frame of two ages with ``flex=1`` and ``min_height=240``.
    """
    grid = PandaGrid(DataFrame({"age": [19, 21]}), flex=1, min_height=240)

    assert isinstance(grid, DataGrid)
    assert grid.flex == 1
    assert grid.min_height == 240
    assert [row.cells for row in grid.rows] == [(19,), (21,)]


def test_constructor_without_a_frame_accepts_native_grid_records() -> None:
    """Without a dataframe the grid accepts columns and rows like a plain ``DataGrid``.

    Case: the dataframe argument becomes required, breaking code that builds the grid empty.
    Affects: gui.controls.panda_grid.PandaGrid.__init__
    How: one ``GridColumn`` and one ``GridRow`` passed directly.
    """
    column = GridColumn("name", "Name")
    row = GridRow("person", ("Ana",))

    grid = PandaGrid(columns=(column,), rows=(row,))

    assert grid.columns == (column,)
    assert grid.rows == (row,)


@pytest.mark.parametrize("property_name", ["columns", "rows"])
def test_constructor_rejects_records_alongside_a_frame(property_name: str) -> None:
    """Passing a dataframe together with columns or rows raises ``TypeError``.

    Case: one of the two sources silently wins, so the grid shows something other than expected.
    Affects: gui.controls.panda_grid.PandaGrid.__init__
    How: a dataframe with ``columns=()``, and with ``rows=()``.
    """
    with pytest.raises(TypeError, match="either a dataframe"):
        PandaGrid(DataFrame({"age": [19]}), **{property_name: ()})


def test_real_numbers_use_numeric_columns_and_native_scalar_values() -> None:
    """Real-number columns are numeric and right-aligned; booleans, dates and mixed columns are text.

    Case: booleans are sorted as numbers, NumPy scalars reach the native grid, or non-finite numbers are shown.
    Affects: gui.controls.panda_grid._grid_records
    How: one row with a value of each common type and one with their missing or extreme counterparts.
    """
    frame = DataFrame(
        {
            "name": ["Ana", None],
            "age": [19, 21],
            "price": [1.5, float("nan")],
            "limit": [float("inf"), float("-inf")],
            "ok": [True, False],
            "when": [datetime(2020, 1, 2), None],
            "mixed": [3, "x"],
        }
    )
    frame["count"] = Series([4, NA], dtype="Int64")
    frame["raw"] = Series([np.int64(7), np.float32(1.25)], dtype=object)

    grid = PandaGrid(frame)

    assert [(column.title, column.kind, column.align) for column in grid.columns] == [
        ("name", "text", "left"),
        ("age", "number", "right"),
        ("price", "number", "right"),
        ("limit", "number", "right"),
        ("ok", "text", "left"),
        ("when", "text", "left"),
        ("mixed", "text", "left"),
        ("count", "number", "right"),
        ("raw", "number", "right"),
    ]
    first, second = grid.rows
    assert first.cells[:5] == ("Ana", 19, 1.5, None, "True")
    assert second.cells[:5] == (None, 21, None, None, "False")
    assert isinstance(first.cells[5], str) and "2020-01-02" in first.cells[5]
    assert second.cells[5] is None
    assert first.cells[6:] == ("3", 4, 7)
    assert second.cells[6:] == ("x", None, 1.25)
    assert type(first.cells[7]) is int
    assert type(first.cells[8]) is int
    assert type(second.cells[8]) is float


def test_missing_scalar_values_become_empty_cells() -> None:
    """Every pandas and NumPy missing value becomes an empty cell.

    Case: a missing value is shown as ``nan``, ``<NA>`` or ``NaT``.
    Affects: gui.controls.panda_grid._grid_records
    How: an ``object`` column with ``None``, ``pd.NA``, ``NaT``, ``float32`` NaN and ``datetime64`` NaT.
    """
    frame = DataFrame({"value": Series([None, NA, NaT, np.float32("nan"), np.datetime64("NaT", "ns")], dtype=object)})

    grid = PandaGrid(frame)

    assert [row.cells for row in grid.rows] == [(None,)] * len(frame)


def test_nonfinite_numpy_numbers_in_a_mixed_column_become_empty_cells() -> None:
    """Non-finite NumPy numbers in a text column become empty cells.

    Case: they are shown as ``inf`` or ``nan`` because the column is treated as text.
    Affects: gui.controls.panda_grid._grid_records
    How: an ``object`` column with infinite and NaN NumPy floats and the text ``x``.
    """
    frame = DataFrame({"value": Series([np.float32("inf"), "x", np.float64("-inf"), np.float32("nan")], dtype=object)})

    grid = PandaGrid(frame)

    assert grid.columns[0].kind == "text"
    assert [row.cells for row in grid.rows] == [(None,), ("x",), (None,), (None,)]


def test_duplicate_headers_and_indexes_keep_distinct_positions() -> None:
    """Duplicate column labels and index values give distinct column and row keys.

    Case: duplicate labels merge two columns or produce repeated keys the native grid rejects.
    Affects: gui.controls.panda_grid._grid_records
    How: two columns named ``value`` and two rows with index ``person``.
    """
    frame = DataFrame([["Ana", 19], ["Bo", 21]], columns=["value", "value"], index=["person", "person"])

    grid = PandaGrid(frame)

    assert [(column.key, column.title, column.kind) for column in grid.columns] == [
        ("c0", "value", "text"),
        ("c1", "value", "number"),
    ]
    assert [(row.key, row.cells) for row in grid.rows] == [("0", ("Ana", 19)), ("1", ("Bo", 21))]


def test_headers_are_normalized_to_one_line() -> None:
    """Header whitespace is collapsed into one line and non-text labels are shown as text.

    Case: a header with line breaks or tabs breaks the header row, or a numeric label fails.
    Affects: gui.controls.panda_grid._grid_records
    How: labels with surrounding spaces, a tab and a line break, a blank label and the number 42.
    """
    grid = PandaGrid(DataFrame([[1, 2, 3]], columns=["  first\n\tlast  ", " \t\n", 42]))

    assert [column.title for column in grid.columns] == ["first last", "", "42"]


def test_loading_a_new_frame_replaces_all_previous_records() -> None:
    """Loading a new frame replaces every previous column and row.

    Case: old columns or rows remain after loading a frame with a different schema.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: a two-column frame replaced by a one-column, one-row frame.
    """
    grid = PandaGrid(DataFrame({"name": ["Ana", "Bo"], "age": [19, 21]}))

    grid.load_dataframe(DataFrame({"score": [1.5]}))

    assert [(column.key, column.title, column.kind) for column in grid.columns] == [("c0", "score", "number")]
    assert [(row.key, row.cells) for row in grid.rows] == [("0", (1.5,))]


@pytest.mark.parametrize(
    ("frame", "titles", "cells"),
    [
        (DataFrame(), [], []),
        (DataFrame({"age": Series([], dtype="Int64")}), ["age"], []),
        (DataFrame(index=["first", "second"]), [], [(), ()]),
    ],
)
def test_empty_frames_replace_previous_data(frame: DataFrame, titles: list[str], cells: list[tuple[object, ...]]) -> None:
    """Frames without rows or columns are loaded and clear the old data.

    Case: an empty frame raises an error or leaves the previous table visible.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: a frame without anything, one with a column but no rows, and one with rows but no columns.
    """
    grid = PandaGrid(DataFrame({"old": [1]}))

    grid.load_dataframe(frame)

    assert [column.title for column in grid.columns] == titles
    assert [row.cells for row in grid.rows] == cells
    assert [row.key for row in grid.rows] == [str(index) for index in range(len(cells))]


@pytest.mark.parametrize("invalid_frame", [None, {"age": [19]}, [[19]], Series([19])])
def test_loading_invalid_input_keeps_previous_records(invalid_frame: object) -> None:
    """Loading something that is not a dataframe raises ``TypeError`` and keeps the table.

    Case: a dict or a Series is half-converted and replaces the table.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: ``None``, a dict, a nested list and a Series.
    """
    grid = PandaGrid(DataFrame({"age": [19]}))
    previous_columns, previous_rows = grid.columns, grid.rows

    with pytest.raises(TypeError, match="DataFrame"):
        grid.load_dataframe(invalid_frame)

    assert grid.columns == previous_columns
    assert grid.rows == previous_rows


def test_snapshot_does_not_mutate_or_retain_live_frame_values() -> None:
    """Loading leaves the frame intact, and later changes to the frame do not change the grid.

    Case: the grid keeps references to the frame, so editing it later changes the cells shown.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: a frame is loaded, then a cell and the column names are changed.
    """
    frame = DataFrame({"name": ["Ana"], "age": [19]})
    original = frame.copy(deep=True)

    grid = PandaGrid(frame)

    assert_frame_equal(frame, original)
    frame.iloc[0, 0] = "Bo"
    frame.iloc[0, 1] = 21
    frame.columns = ["changed", "other"]
    assert [column.title for column in grid.columns] == ["name", "age"]
    assert grid.rows[0].cells == ("Ana", 19)


def test_conversion_failure_keeps_records_selection_and_sorting() -> None:
    """A cell that fails to convert leaves the previous table, selection and sorting unchanged.

    Case: a partially converted table is shown, or the selection and sorting are reset.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: a grid with a selection and descending sort loads a frame whose second cell raises in ``__str__``.
    """
    grid = PandaGrid(DataFrame({"age": [19, 21]}))
    grid.update(selected_key="1", selected_column=0, sort_key="c0", sort_descending=True)
    previous_columns, previous_rows = grid.columns, grid.rows

    with pytest.raises(ValueError, match="Cannot render this value"):
        grid.load_dataframe(DataFrame({"different": ["valid", _BrokenText()]}))

    assert grid.columns == previous_columns
    assert grid.rows == previous_rows
    assert grid.selected_key == "1"
    assert grid.selected_column == 0
    assert grid.sort_key == "c0"
    assert grid.sort_descending is True


@pytest.mark.parametrize("invalid_frame", [DataFrame({"text": ["x" * 4097]}), DataFrame([range(641)])])
def test_native_grid_validation_failure_keeps_the_previous_table(invalid_frame: DataFrame) -> None:
    """A frame beyond the native grid limits is rejected without changing the table or selection.

    Case: the native validation fails after the new columns were set, leaving a broken table.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe
    How: a text cell of 4097 characters, and a frame of 641 columns.
    """
    grid = PandaGrid(DataFrame({"age": [19, 21]}))
    grid.update(selected_key="1", selected_column=0)
    previous_columns, previous_rows = grid.columns, grid.rows

    with pytest.raises(ValueError):
        grid.load_dataframe(invalid_frame)

    assert grid.columns == previous_columns
    assert grid.rows == previous_rows
    assert grid.selected_key == "1"
    assert grid.selected_column == 0


def test_text_at_the_native_length_limit_is_preserved() -> None:
    """Text exactly at the native length limit is shown whole.

    Case: an off-by-one limit truncates or rejects valid text.
    Affects: gui.controls.panda_grid._grid_records
    How: a cell of 4096 ``ñ`` characters.
    """
    text = "ñ" * 4096

    grid = PandaGrid(DataFrame({"text": [text]}))

    assert grid.rows[0].cells == (text,)


def test_async_conversion_leaves_grid_controls_responsive(monkeypatch: pytest.MonkeyPatch) -> None:
    """While a frame is converted in a worker, the grid stays usable and keeps showing the old table.

    Case: the conversion runs on the UI thread, or the table is cleared before the new one is ready.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe_async
    How: the conversion is held by an event while the selection is changed; then it is released.
    """
    grid = PandaGrid(DataFrame({"age": [19, 21]}))
    previous_columns, previous_rows = grid.columns, grid.rows
    replacement = DataFrame({"score": [1.5]})
    started, release, finished = Event(), Event(), Event()
    convert = panda_grid._grid_records

    def blocked_conversion(frame: DataFrame) -> tuple[tuple[GridColumn, ...], tuple[GridRow, ...]]:
        started.set()
        try:
            assert release.wait(5), "The test did not release grid conversion."
            return convert(frame)
        finally:
            finished.set()

    monkeypatch.setattr(panda_grid, "_grid_records", blocked_conversion)

    async def exercise() -> None:
        pending = asyncio.create_task(grid.load_dataframe_async(replacement))
        try:
            assert await asyncio.to_thread(started.wait, 5), "Grid conversion did not start."
            # Changing selection must reach Pysual's UI owner before conversion can finish.
            grid.selected_key = "1"
            assert grid.selected_key == "1"
            assert not finished.is_set()
            assert grid.columns == previous_columns
            assert grid.rows == previous_rows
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

    assert [column.title for column in grid.columns] == ["score"]
    assert [row.cells for row in grid.rows] == [(1.5,)]


@pytest.mark.parametrize("invalid_frame", [DataFrame({"text": ["x" * 4097]}), DataFrame({"value": ["valid", _BrokenText()]})])
def test_async_conversion_or_validation_failure_keeps_previous_data(invalid_frame: DataFrame) -> None:
    """A failure in the worker conversion or in the native validation keeps the previous table, selection and sorting.

    Case: an async failure replaces the table or resets the selection.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe_async
    How: an oversized text cell, and a cell that raises in ``__str__``.
    """
    grid = PandaGrid(DataFrame({"age": [19, 21]}))
    grid.update(selected_key="1", selected_column=0, sort_key="c0", sort_descending=True)
    previous_columns, previous_rows = grid.columns, grid.rows

    with pytest.raises(ValueError):
        asyncio.run(grid.load_dataframe_async(invalid_frame))

    assert grid.columns == previous_columns
    assert grid.rows == previous_rows
    assert grid.selected_key == "1"
    assert grid.sort_key == "c0"
    assert grid.sort_descending


def test_cancelled_async_conversion_cannot_overwrite_a_newer_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled conversion that finishes late never replaces a newer table.

    Case: the late result of the cancelled worker is committed over the table loaded after it.
    Affects: gui.controls.panda_grid.PandaGrid.load_dataframe_async
    How: a conversion is held and cancelled, another frame is loaded, and then the held conversion is released.
    """
    cancelled_frame = DataFrame({"stale": [99]})
    replacement_frame = DataFrame({"current": [42]})
    cancelled_complete = Event()

    class _ObservedGrid(PandaGrid):
        """Signal when cancellation has actually finished on Pysual's UI owner."""

        async def load_dataframe_async(self, frame: DataFrame) -> None:
            """Observe completion after the real async grid loader has returned."""
            try:
                await super().load_dataframe_async(frame)
            finally:
                if frame is cancelled_frame:
                    cancelled_complete.set()

    grid = _ObservedGrid(DataFrame({"old": [1]}))
    started, release, finished = Event(), Event(), Event()
    convert = panda_grid._grid_records

    def controlled_conversion(frame: DataFrame) -> tuple[tuple[GridColumn, ...], tuple[GridRow, ...]]:
        if frame is not cancelled_frame:
            return convert(frame)
        started.set()
        try:
            assert release.wait(5), "The test did not release the cancelled conversion."
            return convert(frame)
        finally:
            finished.set()

    monkeypatch.setattr(panda_grid, "_grid_records", controlled_conversion)

    async def exercise() -> None:
        pending = asyncio.create_task(grid.load_dataframe_async(cancelled_frame))
        try:
            assert await asyncio.to_thread(started.wait, 5), "Grid conversion did not start."
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert await asyncio.to_thread(cancelled_complete.wait, 5), "The cancelled UI conversion did not finish."
            assert [row.cells for row in grid.rows] == [(1,)]
            grid.load_dataframe(replacement_frame)
            release.set()
            assert await asyncio.to_thread(finished.wait, 5), "The cancelled conversion did not finish."
        finally:
            release.set()
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            if started.is_set():
                assert await asyncio.to_thread(finished.wait, 5)

    asyncio.run(exercise())

    assert [column.title for column in grid.columns] == ["current"]
    assert [row.cells for row in grid.rows] == [(42,)]
