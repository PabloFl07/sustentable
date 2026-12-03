"""Unit tests for the data import module, reading small example files created in ``tmp_path``.

What is covered, in the order of the file:

- ``read()`` on valid files: CSV, xlsx, xls and SQLite return their data, with any path format, and reading never
  modifies or locks the file. Edge cases of each format (short CSV rows, quoted fields, two worksheets...) are here too.
- ``read()`` on invalid files: each problem raises its own ``DataImportError`` subclass, and ``validate()`` only
  catches the ones that need no parsing.
- ``get_reader()`` picks the reader from the extension, and ``Reader.file_path`` is always a ``Path``.
- The exception hierarchy.

The example files are fixtures defined in ``conftest.py``. Fixtures cannot be passed to ``parametrize`` directly,
so the tests receive their names and get the file with ``request.getfixturevalue()``.
"""

import os
import sqlite3
from pathlib import Path

import pytest
from pandas import DataFrame, isna
from pandas.api.types import is_integer_dtype

from sustentable.core.io.exceptions import (
    CorruptedFileError,
    DataImportError,
    EmptyFileError,
    MissingFileError,
    MultipleTablesError,
    NotAFileError,
    UnreadableFileError,
    UnsupportedExtensionError,
)
from sustentable.core.io.readers import _READERS, CSVReader, ExcelReader, SQLiteReader, get_reader


def _assert_people(data: DataFrame) -> None:
    """Check that ``data`` holds the two rows of the valid example files, with ``age`` as integers."""
    assert isinstance(data, DataFrame)
    assert list(data.columns) == ["name", "age"]
    assert data.values.tolist() == [["José", 19], ["Begoña", 21]]
    # The xlsx stores age as a number and the CSV as text, so both must end up as integers.
    assert is_integer_dtype(data["age"])


# ----------------------------------------------------------------------------
# read(): a valid file returns its data
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name",
    [
        "example_csv",
        "example_uppercase_csv",
        "example_bom_csv",
        "example_blank_lines_between_rows_csv",
        pytest.param(
            "example_semicolon_csv",
            marks=pytest.mark.xfail(strict=True, reason="CSVReader does not detect the separator, so it reads a single 'name;age' column"),
        ),
        "example_xlsx",
        "example_xls",
        "example_sqlite",
        "example_quoted_name_sqlite",
    ],
)
def test_read_returns_file_content(request, fixture_name):
    """``read()`` returns the columns and rows of a valid file, with its accents and ñ, and integer ages.

    Case: a format loses rows, decodes the text wrongly (BOM, accents), keeps blank lines, or reads ages as text or float.
    Affects: core.io.readers.CSVReader.read, core.io.readers.ExcelReader.read, core.io.readers.SQLiteReader.read
    How: the two-row example file in each format and variant (uppercase extension, BOM, blank lines, ';' separator, quoted table name).
    """
    path = request.getfixturevalue(fixture_name)
    _assert_people(get_reader(path).read())


@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "relative"])
@pytest.mark.parametrize("fixture_name", ["example_csv", "example_xlsx", "example_xls", "example_sqlite"])
def test_read_with_path_formats(request, monkeypatch, tmp_path, fixture_name, absolute):
    """``get_reader()`` and ``read()`` accept absolute and relative paths with spaces, accents and ñ.

    Case: a relative path is resolved against the wrong folder, or non-ASCII characters in the path break the reader.
    Affects: core.io.readers.get_reader, core.io.readers.Reader.file_path, core.io.readers.Reader.read
    How: each format copied to ``carpeta con espacios/canción del año.<ext>`` in ``tmp_path`` and read by absolute and relative path.
    """
    source = request.getfixturevalue(fixture_name)
    relative = Path("carpeta con espacios") / f"canción del año{source.suffix}"
    (tmp_path / relative).parent.mkdir()
    (tmp_path / relative).write_bytes(source.read_bytes())

    # A relative path is resolved against the working directory, so it is moved to tmp_path.
    monkeypatch.chdir(tmp_path)
    file_path = str(tmp_path / relative) if absolute else str(relative)

    reader = get_reader(file_path)
    assert reader.file_path == Path(file_path)
    _assert_people(reader.read())


def test_read_follows_symlink(tmp_path, example_csv):
    """A symbolic link to a valid file is read like the file itself.

    Case: the file checks reject links because they are not regular files.
    Affects: core.io.readers.CSVReader.read
    How: a link to the example CSV in ``tmp_path``; skipped where links cannot be created.
    """
    link = tmp_path / "link.csv"
    # Windows only lets administrators or Developer Mode create symlinks; anywhere else this raises OSError.
    try:
        link.symlink_to(example_csv)
    except OSError as error:
        pytest.skip(f"Symbolic links cannot be created here: {error}")
    _assert_people(CSVReader(link).read())


def test_read_csv_short_row_filled_with_nan(example_short_row_csv):
    """A CSV row with fewer fields than the header is kept, and its missing fields are NaN.

    Case: the short row is rejected as corrupted or dropped.
    Affects: core.io.readers.CSVReader.read
    How: a CSV whose second row has a name but no age.
    """
    data = CSVReader(example_short_row_csv).read()
    assert list(data.columns) == ["name", "age"]
    assert data["name"].tolist() == ["José", "Begoña"]
    assert data.loc[0, "age"] == 19
    assert isna(data.loc[1, "age"])


@pytest.mark.parametrize("fixture_name", ["example_two_sheets_xlsx", "example_two_sheets_xls"])
def test_read_excel_only_first_sheet(request, fixture_name):
    """A workbook with two worksheets returns only the first one.

    Case: the worksheets are merged, or the last one is read instead of the first.
    Affects: core.io.readers.ExcelReader.read
    How: .xlsx and .xls files with a people sheet and a cities sheet.
    """
    data = ExcelReader(request.getfixturevalue(fixture_name)).read()
    assert list(data.columns) == ["name", "age"]
    assert data.values.tolist() == [["José", 19]]


@pytest.mark.parametrize("fixture_name", ["example_quoted_fields_csv", "example_crlf_quoted_fields_csv"], ids=["lf", "crlf"])
def test_read_csv_quoted_fields(request, fixture_name):
    """A comma or a line break inside a quoted CSV field is part of the value, and the line break is always ``\\n``.

    Case: the quoted comma splits the field, or Windows line endings leave ``\\r`` in the values.
    Affects: core.io.readers.CSVReader.read
    How: quoted fields with a comma and a line break, saved with Unix and with Windows line endings.
    """
    data = CSVReader(request.getfixturevalue(fixture_name)).read()
    assert data.values.tolist() == [["Pérez, José", 19], ["Begoña\nMaría", 21]]


def test_read_csv_duplicate_columns_renamed(example_duplicate_columns_csv):
    """Two CSV columns with the same name are both kept, the second renamed to ``name.1``.

    Case: one of the duplicate columns is lost.
    Affects: core.io.readers.CSVReader.read
    How: a CSV with header ``name,name`` and one row.
    """
    data = CSVReader(example_duplicate_columns_csv).read()
    assert list(data.columns) == ["name", "name.1"]
    assert data.values.tolist() == [["José", "Begoña"]]


@pytest.mark.parametrize("fixture_name", ["example_csv", "example_xlsx", "example_xls", "example_sqlite"])
def test_read_does_not_modify_file(request, fixture_name):
    """``read()`` leaves the file byte for byte as it was and creates no other file.

    Case: opening a SQLite database in write mode changes it or leaves a journal file next to it.
    Affects: core.io.readers.CSVReader.read, core.io.readers.ExcelReader.read, core.io.readers.SQLiteReader.read
    How: each format is read; content, modification time and the folder listing are compared with those taken before.
    """
    path = request.getfixturevalue(fixture_name)
    content_before = path.read_bytes()
    mtime_before = path.stat().st_mtime_ns
    files_before = set(path.parent.iterdir())

    get_reader(path).read()

    assert path.read_bytes() == content_before
    assert path.stat().st_mtime_ns == mtime_before
    assert set(path.parent.iterdir()) == files_before


def test_read_sqlite_does_not_lock_file(example_sqlite):
    """After ``read()`` another connection can take an exclusive lock and write to the database.

    Case: the reader leaves its connection open, so the database stays locked.
    Affects: core.io.readers.SQLiteReader.read
    How: the example database is read and then written with ``BEGIN EXCLUSIVE`` and ``timeout=0``.
    """
    SQLiteReader(example_sqlite).read()

    # An exclusive lock can only be taken if read() closed its connection. timeout=0 fails at once instead of waiting.
    connection = sqlite3.connect(example_sqlite, timeout=0)
    try:
        connection.execute("BEGIN EXCLUSIVE")
        connection.execute("INSERT INTO people VALUES ('Xoán', 30)")
        connection.commit()
    finally:
        connection.close()


def test_read_sqlite_ignores_internal_tables_views_and_indexes(example_autoincrement_sqlite):
    """``sqlite_sequence``, a view and an index do not count as extra tables.

    Case: internal objects are counted as tables, so a database with one table is rejected as having several.
    Affects: core.io.readers.SQLiteReader.read
    How: a database with an AUTOINCREMENT table, a view and an index.
    """
    assert len(SQLiteReader(example_autoincrement_sqlite).read()) == 2


# ----------------------------------------------------------------------------
# read(): each invalid file raises its own exception
# ----------------------------------------------------------------------------

_NO_PERMISSIONS = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="Needs POSIX permissions and a user other than root"
)


@pytest.mark.parametrize(
    ("reader_class", "fixture_name", "error"),
    [
        # The path does not lead to a regular file.
        (CSVReader, "example_missing_csv", MissingFileError),
        (CSVReader, "example_directory_csv", NotAFileError),
        # The file exists but the user cannot read it. Skipped where chmod(0) does not stop reading: root or Windows.
        pytest.param(CSVReader, "example_unreadable_csv", UnreadableFileError, marks=_NO_PERMISSIONS),
        pytest.param(ExcelReader, "example_unreadable_xlsx", UnreadableFileError, marks=_NO_PERMISSIONS),
        pytest.param(SQLiteReader, "example_unreadable_sqlite", UnreadableFileError, marks=_NO_PERMISSIONS),
        # The extension is unknown, missing, or belongs to another reader.
        (CSVReader, "example_txt", UnsupportedExtensionError),
        (CSVReader, "example_no_extension", UnsupportedExtensionError),
        (CSVReader, "example_xlsx", UnsupportedExtensionError),
        (ExcelReader, "example_csv", UnsupportedExtensionError),
        (SQLiteReader, "example_xlsx", UnsupportedExtensionError),
        # The file can be read but has no data rows.
        (CSVReader, "example_empty_csv", EmptyFileError),
        (CSVReader, "example_header_only_csv", EmptyFileError),
        (CSVReader, "example_blank_lines_csv", EmptyFileError),
        (ExcelReader, "example_empty_xlsx", EmptyFileError),
        (ExcelReader, "example_header_only_xlsx", EmptyFileError),
        (ExcelReader, "example_no_rows_xlsx", EmptyFileError),
        (SQLiteReader, "example_empty_sqlite", EmptyFileError),
        (SQLiteReader, "example_no_tables_sqlite", EmptyFileError),
        (SQLiteReader, "example_empty_table_sqlite", EmptyFileError),
        # The file cannot be parsed.
        (CSVReader, "example_binary_csv", CorruptedFileError),
        (CSVReader, "example_latin1_csv", CorruptedFileError),
        (CSVReader, "example_ragged_csv", CorruptedFileError),
        (CSVReader, "example_unclosed_quote_csv", CorruptedFileError),
        (ExcelReader, "example_text_xlsx", CorruptedFileError),
        (ExcelReader, "example_truncated_xlsx", CorruptedFileError),
        (ExcelReader, "example_broken_xml_xlsx", CorruptedFileError),
        (SQLiteReader, "example_text_sqlite", CorruptedFileError),
        (SQLiteReader, "example_truncated_sqlite", CorruptedFileError),
        # There is more than one table, so there is no way to know which one to load.
        (SQLiteReader, "example_two_tables_sqlite", MultipleTablesError),
    ],
)
def test_read_raises_specific_error(request, reader_class, fixture_name, error):
    """``read()`` raises the exception of each problem, not a library exception or the one of another problem.

    Case: a problem raises a pandas, openpyxl or sqlite3 exception, or is reported as a different problem.
    Affects: core.io.readers.CSVReader.read, core.io.readers.ExcelReader.read, core.io.readers.SQLiteReader.read, core.io.exceptions
    How: one file per problem: missing, folder, unreadable, wrong extension, empty, header only, corrupted, two tables.
    """
    path = request.getfixturevalue(fixture_name)
    with pytest.raises(error):
        reader_class(path).read()


@pytest.mark.parametrize(
    ("reader_class", "fixture_name", "error"),
    [
        (CSVReader, "example_latin1_csv", CorruptedFileError),
        (CSVReader, "example_header_only_csv", EmptyFileError),
        (ExcelReader, "example_text_xlsx", CorruptedFileError),
        (ExcelReader, "example_header_only_xlsx", EmptyFileError),
        (SQLiteReader, "example_text_sqlite", CorruptedFileError),
        (SQLiteReader, "example_two_tables_sqlite", MultipleTablesError),
    ],
)
def test_validate_does_not_parse_content(request, reader_class, fixture_name, error):
    """``validate()`` only checks the file system, so a file with bad content passes it and ``read()`` fails.

    Case: ``validate()`` starts parsing, so its checks become slow on large files and duplicate those of ``read()``.
    Affects: core.io.readers.Reader.validate, core.io.readers.Reader.read
    How: files that exist and have a supported extension but bad content, in each format.
    """
    reader = reader_class(request.getfixturevalue(fixture_name))
    reader.validate()
    with pytest.raises(error):
        reader.read()


# ----------------------------------------------------------------------------
# get_reader(): picks the reader from the extension
# ----------------------------------------------------------------------------


def test_get_reader_covers_every_registered_extension():
    """Every registered extension leads ``get_reader()`` to its reader, in lowercase and uppercase.

    Case: an extension is registered but not handled, or matching is case-sensitive.
    Affects: core.io.readers.get_reader, core.io.readers._READERS
    How: ``data<ext>`` as text and ``DATA<EXT>`` as ``Path`` for every extension of the registry.
    """
    # Reads the registry instead of a fixed list, so new formats are covered without editing this test.
    for extensions, reader_class in _READERS:
        for ext in extensions:
            assert isinstance(get_reader(f"data{ext}"), reader_class)
            assert isinstance(get_reader(Path(f"DATA{ext.upper()}")), reader_class)


@pytest.mark.parametrize("file_path", ["data.txt", "data.json", "data"])
def test_get_reader_unsupported_extension(file_path):
    """``get_reader()`` rejects an unknown or missing extension.

    Case: an unknown extension falls back to the CSV reader.
    Affects: core.io.readers.get_reader
    How: the paths ``data.txt``, ``data.json`` and ``data``.
    """
    with pytest.raises(UnsupportedExtensionError):
        get_reader(file_path)


# ----------------------------------------------------------------------------
# Reader.file_path: always a Path, and the checks follow it
# ----------------------------------------------------------------------------


def test_file_check_follows_file_path_changes():
    """Assigning a ``str`` to ``file_path`` stores a ``Path`` and the file check follows the new path.

    Case: the file check keeps the old path, so ``validate()`` checks a file that will not be read.
    Affects: core.io.readers.Reader.file_path, core.io.readers.Reader.file_check
    How: a reader created for ``first.csv`` whose path is changed to ``second.csv``.
    """
    reader = CSVReader("first.csv")
    reader.file_path = "second.csv"
    assert reader.file_path == Path("second.csv")
    assert isinstance(reader.file_path, Path)
    assert reader.file_check.file_path == Path("second.csv")


@pytest.mark.parametrize("file_path", [None, 123, ["data.csv"]])
def test_file_path_invalid_type(file_path):
    """A path that is neither a ``str`` nor a ``Path`` raises ``TypeError``.

    Case: ``None`` or a number is stored and fails later with an unrelated error.
    Affects: core.io.readers.Reader.file_path
    How: the values ``None``, ``123`` and ``["data.csv"]``.
    """
    with pytest.raises(TypeError):
        CSVReader(file_path)


# ----------------------------------------------------------------------------
# Exceptions: one base class for the interface, builtin parents for old callers
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_class", "builtin_class"),
    [
        (MissingFileError, FileNotFoundError),
        (NotAFileError, ValueError),
        (UnreadableFileError, PermissionError),
        (UnsupportedExtensionError, ValueError),
        (CorruptedFileError, ValueError),
        (EmptyFileError, ValueError),
        (MultipleTablesError, ValueError),
    ],
)
def test_exception_hierarchy(error_class, builtin_class):
    """Every import error derives from ``DataImportError`` and from the builtin exception the module raised before.

    Case: an error loses its builtin parent, so code that catches ``ValueError`` or ``OSError`` stops catching it.
    Affects: core.io.exceptions
    How: each import error class with its expected builtin parent.
    """
    assert issubclass(error_class, DataImportError)
    assert issubclass(error_class, builtin_class)
