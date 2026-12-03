"""Create in ``data/`` the files that the error cases of the functional test plan (``docs/test_plan.md``) need.

The files are not kept in the repository. Run this script once before executing the plan:

    uv run python scripts/create_test_data.py

It needs ``data/housing.csv`` and ``data/housing.db``. Running it again overwrites the files it created.
"""

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import onnx
import pandas as pd

from sustentable.core.io.export_model import export_model
from sustentable.core.model.regression import create_model
from sustentable.core.processing.data_split import split_dataset

DATA = Path(__file__).resolve().parent.parent / "data"
REQUIRED = ("housing.csv", "housing.db")
LARGE_COPIES = 20


def main() -> int:
    """Create every file of the test plan in ``data/`` and return the exit code."""
    missing = [name for name in REQUIRED if not (DATA / name).is_file()]
    if missing:
        print(f"Missing in {DATA}: {', '.join(missing)}. Copy the example datasets there first.", file=sys.stderr)
        return 1

    created = [
        *_text_files(),
        *_spoofed_files(),
        *_sqlite_files(),
        _large_csv(),
        _special_path_copy(),
        *_model_files(),
    ]
    read_only = _read_only_folder()
    if read_only is not None:
        created.append(read_only)

    for path in created:
        print(f"Created {path.relative_to(DATA.parent)}")
    if read_only is None:
        print("Skipped data/read_only/: read-only folders need Linux or macOS (CP-44).")
    return 0


def _write(name: str, text: str) -> Path:
    """Write ``text`` to ``data/<name>`` and return its path."""
    path = DATA / name
    path.write_text(text, encoding="utf-8")
    return path


def _text_files() -> list[Path]:
    """Files whose content is plain text: CP-04, CP-06, CP-07, CP-24 and CP-32."""
    empty_column_rows = "".join(f"{i},{2 * i},\n" for i in range(1, 11))
    return [
        _write("notes.txt", "hello"),
        _write("empty.csv", ""),
        _write("header_only.csv", "x,y\n"),
        _write("four_rows.csv", "x,y\n1,2\n2,4\n3,6\n4,8\n"),
        _write("empty_column.csv", "x,y,z\n" + empty_column_rows),
    ]


def _spoofed_files() -> list[Path]:
    """Files whose content does not match their extension: CP-08 and CP-49."""
    pairs = (("housing.db", "fake.csv"), ("housing.csv", "fake.xlsx"), ("housing.csv", "fake.onnx"))
    return [Path(shutil.copyfile(DATA / source, DATA / target)) for source, target in pairs]


def _sqlite_files() -> list[Path]:
    """A database without tables and one with two tables: CP-09 and CP-10."""
    no_tables = _fresh(DATA / "no_tables.db")
    with sqlite3.connect(no_tables) as connection:
        # Writing the header makes a valid database file that holds no table.
        connection.execute("PRAGMA user_version = 1")
    two_tables = _fresh(DATA / "two_tables.db")
    with sqlite3.connect(two_tables) as connection:
        connection.execute("CREATE TABLE a (x)")
        connection.execute("CREATE TABLE b (x)")
    return [no_tables, two_tables]


def _large_csv() -> Path:
    """``housing.csv`` repeated ``LARGE_COPIES`` times, slow enough to see the loading indicator: CP-12."""
    path = DATA / "large.csv"
    housing = pd.read_csv(DATA / "housing.csv")
    pd.concat([housing] * LARGE_COPIES).to_csv(path, index=False)
    return path


def _special_path_copy() -> Path:
    """A copy of ``housing.csv`` in a folder with spaces, accents and ñ: CP-05 and CP-43."""
    folder = DATA / "tests ñandú"
    folder.mkdir(exist_ok=True)
    return Path(shutil.copyfile(DATA / "housing.csv", folder / "housing año.csv"))


def _model_files() -> list[Path]:
    """An empty model file and a model saved without its metrics: CP-49."""
    empty = _write("empty.onnx", "")
    housing = pd.read_csv(DATA / "housing.csv")
    train, test = split_dataset(housing, 0.2, 42)
    model = create_model(train, test, ["median_income"], "median_house_value")
    incomplete = DATA / "incomplete.onnx"
    with tempfile.TemporaryDirectory() as folder:
        complete = Path(folder) / "complete.onnx"
        export_model(model, complete)
        graph = onnx.load(complete)
    kept = [prop for prop in graph.metadata_props if prop.key != "metrics"]
    del graph.metadata_props[:]
    graph.metadata_props.extend(kept)
    onnx.save(graph, incomplete)
    return [empty, incomplete]


def _read_only_folder() -> Path | None:
    """A folder where nothing can be saved, or ``None`` on Windows, where ``chmod`` cannot do it: CP-44."""
    if os.name == "nt":
        return None
    folder = DATA / "read_only"
    if folder.exists():
        folder.chmod(0o755)
    folder.mkdir(exist_ok=True)
    folder.chmod(0o555)
    return folder


def _fresh(path: Path) -> Path:
    """Delete ``path`` if it exists, so SQLite creates a new database instead of opening the old one."""
    path.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    sys.exit(main())
