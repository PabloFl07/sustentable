"""Unit tests for loading a regression model saved as an ONNX file, using models trained in each test."""

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import pytest
from pandas import DataFrame

from sustentable.core.io import import_model as import_module
from sustentable.core.io.export_model import export_model
from sustentable.core.io.import_model import ModelImportError, SavedModel, import_model
from sustentable.core.model.regression import RegressionModel, create_model

TRAIN = DataFrame(
    {
        "temperatura": [11.125, 13.375, 17.625, 19.875, 23.125, 29.375],
        "humedad": [41.5, 47.25, 52.75, 49.5, 63.25, 58.75],
        "consumo": [101.0625, 117.4375, 139.8125, 142.1875, 171.5625, 189.9375],
    }
)
TEST = DataFrame({"temperatura": [15.625, 21.875], "humedad": [44.75, 61.25], "consumo": [126.3125, 163.6875]})
NEW_ROWS = DataFrame({"temperatura": [-5.0, 0.0, 18.5, 45.25], "humedad": [0.0, 12.5, 50.0, 99.75]})
# Marks a metadata entry that ``_rewrite`` removes from the file.
REMOVE = object()


@pytest.fixture
def model() -> RegressionModel:
    """A multiple regression trained on the small dataset above."""
    return create_model(TRAIN, TEST, ["temperatura", "humedad"], "consumo")


@pytest.fixture
def saved(tmp_path: Path, model: RegressionModel) -> Path:
    """The model above saved with a description."""
    return export_model(model, tmp_path / "modelo.onnx", "Predice el consumo.").model


def _metadata(path: Path) -> dict[str, object]:
    """Every metadata entry of the saved file, decoded."""
    return {prop.key: json.loads(prop.value) for prop in onnx.load(path).metadata_props}


def _rewrite(path: Path, **entries: object) -> Path:
    """Replace metadata entries of the saved file, written as JSON unless given as ``bytes``, or remove them."""
    onnx_model = onnx.load(path)
    props = {prop.key: prop.value for prop in onnx_model.metadata_props}
    for key, value in entries.items():
        if value is REMOVE:
            props.pop(key, None)
        else:
            props[key] = value.decode() if isinstance(value, bytes) else json.dumps(value)
    del onnx_model.metadata_props[:]
    onnx.helper.set_model_props(onnx_model, props)
    onnx.save(onnx_model, path)
    return path


def _assert_same_model(loaded: RegressionModel, original: RegressionModel) -> None:
    """Columns, parameters, metrics and predictions are exactly the original ones."""
    assert (loaded.inputs, loaded.output) == (original.inputs, original.output)
    assert (loaded.coefficients, loaded.intercept) == (original.coefficients, original.intercept)
    assert (loaded.train_metrics, loaded.test_metrics) == (original.train_metrics, original.test_metrics)
    assert loaded.formula == original.formula
    np.testing.assert_array_equal(loaded.predict(NEW_ROWS[list(original.inputs)]), original.predict(NEW_ROWS[list(original.inputs)]))


# ----------------------------------------------------------------------------
# Loading what was saved
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("description", ["Predice el consumo según la temperatura y la humedad.", ""])
def test_saved_model_is_loaded_with_all_its_information(tmp_path: Path, model: RegressionModel, description: str) -> None:
    """A saved model is loaded with the same columns, parameters, metrics, predictions and description, even an empty one.

    Case: a field is lost or altered between saving and loading, so the loaded model shows or predicts something else.
    Affects: core.io.import_model.import_model, core.io.export_model.export_model
    How: a model of two inputs saved with a description and with an empty one, then loaded and compared with the original.
    """
    path = export_model(model, tmp_path / "modelo.onnx", description).model

    loaded = import_model(path)

    assert isinstance(loaded, SavedModel)
    assert loaded.description == description
    assert loaded.path == path.resolve()
    _assert_same_model(loaded.model, model)


def test_simple_model_with_an_undefined_metric_is_loaded(tmp_path: Path) -> None:
    """A test R² saved as ``null`` is loaded back as NaN, and the rest of the model is kept.

    Case: ``null`` is rejected as an invalid metric, so models tested on one row cannot be loaded.
    Affects: core.io.import_model.import_model
    How: a simple model tested on a single row, saved and loaded.
    """
    model = create_model(TRAIN, TEST.head(1), ["temperatura"], "consumo")
    loaded = import_model(export_model(model, tmp_path / "simple.onnx").model).model

    assert loaded.is_simple and math.isnan(loaded.test_metrics.r2)
    assert loaded.test_metrics.mse == model.test_metrics.mse and loaded.test_metrics.rows == 1
    assert loaded.train_metrics == model.train_metrics
    np.testing.assert_array_equal(loaded.predict(NEW_ROWS), model.predict(NEW_ROWS))


def test_numeric_column_labels_are_loaded_as_they_were_saved(tmp_path: Path) -> None:
    """Column labels that are numbers are loaded as numbers.

    Case: labels come back as text, so the loaded model does not find its columns in a frame.
    Affects: core.io.import_model.import_model
    How: a model with input columns labelled 0 and 1, saved, loaded, and used to predict new rows.
    """
    rename = {"temperatura": 0, "humedad": 1}
    model = create_model(TRAIN.rename(columns=rename), TEST.rename(columns=rename), [0, 1], "consumo")
    loaded = import_model(export_model(model, tmp_path / "numeric.onnx").model).model

    assert loaded.inputs == (0, 1)
    np.testing.assert_array_equal(loaded.predict(NEW_ROWS.rename(columns=rename)), model.predict(NEW_ROWS.rename(columns=rename)))


def test_model_saved_again_with_a_new_description_keeps_everything_else(saved: Path, model: RegressionModel) -> None:
    """Loading a model and saving it with a new description only changes the description.

    Case: re-exporting a loaded model changes its metrics, columns or parameters, or drops metadata.
    Affects: core.io.import_model.import_model, core.io.export_model.export_model
    How: the saved fixture is loaded, saved again over itself with a new description, and both metadata are compared.
    """
    before = _metadata(saved)
    loaded = import_model(saved)

    export_model(loaded.model, saved, "Nueva descripción del modelo.")
    reloaded = import_model(saved)

    assert reloaded.description == "Nueva descripción del modelo."
    _assert_same_model(reloaded.model, model)
    after = _metadata(saved)
    assert after["description"] == "Nueva descripción del modelo."
    assert {key: value for key, value in after.items() if key != "description"} == {
        key: value for key, value in before.items() if key != "description"
    }


def test_folder_with_spaces_accents_and_enye(tmp_path: Path, model: RegressionModel) -> None:
    """Models are loaded from folders and names with spaces, accents and ñ.

    Case: a non-ASCII path cannot be opened, or the reported path is encoded wrongly.
    Affects: core.io.import_model.import_model
    How: a model saved as ``Mis modelos de energía/Año 2026 – diseño/predicción del consumo.onnx`` and loaded.
    """
    folder = tmp_path / "Mis modelos de energía" / "Año 2026 – diseño"
    folder.mkdir(parents=True)
    path = export_model(model, folder / "predicción del consumo.onnx", "Descripción con ñ.").model

    loaded = import_model(path)

    assert loaded.path == path.resolve() and loaded.description == "Descripción con ñ."
    _assert_same_model(loaded.model, model)


def test_relative_path_is_loaded_and_reported_as_absolute(tmp_path: Path, model: RegressionModel, monkeypatch: pytest.MonkeyPatch) -> None:
    """A path relative to the working directory is accepted, and the loaded model keeps the absolute path.

    Case: the relative path is stored as given, so saving again later writes to a different folder.
    Affects: core.io.import_model.import_model
    How: ``modelo.onnx`` loaded after changing the working directory to ``tmp_path``.
    """
    export_model(model, tmp_path / "modelo.onnx")
    monkeypatch.chdir(tmp_path)

    loaded = import_model("modelo.onnx")

    assert loaded.path.is_absolute() and loaded.path == (tmp_path / "modelo.onnx").resolve()


# ----------------------------------------------------------------------------
# Files that cannot be loaded
# ----------------------------------------------------------------------------


def _load_error(path: Path) -> str:
    """Load ``path``, which must fail with a controlled error that names the file; return its message."""
    with pytest.raises(ModelImportError) as caught:
        import_model(path)
    message = str(caught.value)
    assert str(path.resolve()) in message
    return message


def _missing(tmp_path: Path, saved: Path) -> Path:
    """A path where there is nothing."""
    return tmp_path / "missing.onnx"


def _folder(tmp_path: Path, saved: Path) -> Path:
    """A folder named like a model."""
    folder = tmp_path / "folder.onnx"
    folder.mkdir()
    return folder


def _empty(tmp_path: Path, saved: Path) -> Path:
    """A model file of zero bytes."""
    saved.write_bytes(b"")
    return saved


def _text(tmp_path: Path, saved: Path) -> Path:
    """A CSV dataset with the model extension."""
    saved.write_text("temperatura,humedad,consumo\n11.1,41.5,101.0\n", encoding="utf-8")
    return saved


def _binary(tmp_path: Path, saved: Path) -> Path:
    """The start of a PNG image with the model extension."""
    saved.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe" * 20)
    return saved


def _truncated(tmp_path: Path, saved: Path) -> Path:
    """A model cut in half, as an interrupted copy leaves it."""
    saved.write_bytes(saved.read_bytes()[: saved.stat().st_size // 2])
    return saved


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_missing, "does not exist"),
        (_folder, "is not a file"),
        (_empty, "is empty"),
        (_text, "is not a valid ONNX model"),
        (_binary, "is not a valid ONNX model"),
        (_truncated, ""),
    ],
    ids=["missing", "folder", "empty", "text", "binary", "truncated"],
)
def test_unreadable_or_damaged_files_are_reported(tmp_path: Path, saved: Path, damage: Callable[[Path, Path], Path], message: str) -> None:
    """A file that is not an ONNX model gives a ``ModelImportError`` that names the file.

    Case: a protobuf, onnx or OS exception reaches the interface instead of a clear message.
    Affects: core.io.import_model.import_model
    How: a missing path, a folder, an empty file, CSV text, PNG bytes and a model cut in half.
    """
    assert message in _load_error(damage(tmp_path, saved))


def _without_metadata(saved: Path) -> Path:
    """A valid ONNX model without any metadata."""
    onnx_model = onnx.load(saved)
    del onnx_model.metadata_props[:]
    onnx.save(onnx_model, saved)
    return saved


def _other_model_type(saved: Path) -> Path:
    """A model whose metadata names a model type this application does not save."""
    return _rewrite(saved, format="ONNX", model_type="RandomForest")


@pytest.mark.parametrize("change", [_without_metadata, _other_model_type], ids=["no-metadata", "other-model-type"])
def test_onnx_model_not_saved_by_the_application_is_reported(saved: Path, change: Callable[[Path], Path]) -> None:
    """A valid ONNX model without this application's metadata is refused.

    Case: an unrelated ONNX model is loaded with empty fields, or fails with a ``KeyError``.
    Affects: core.io.import_model.import_model
    How: the saved fixture without metadata, and with a model type other than linear regression.
    """
    assert "not saved by Sustentable" in _load_error(change(saved))


def test_newer_format_version_is_reported(saved: Path) -> None:
    """A file written with a newer major version of the format is refused, naming the version.

    Case: a file with an incompatible layout is misread instead of refused.
    Affects: core.io.import_model.import_model
    How: the saved fixture with version ``2.0``.
    """
    assert "version 2.0" in _load_error(_rewrite(saved, version="2.0"))


def test_older_minor_format_version_is_loaded(saved: Path) -> None:
    """A file with another minor version of the same major format version is loaded.

    Case: the version check compares the whole version, so compatible files are refused.
    Affects: core.io.import_model.import_model
    How: the saved fixture with version ``1.7``.
    """
    assert import_model(_rewrite(saved, version="1.7")).description == "Predice el consumo."


@pytest.mark.parametrize(
    ("entries", "what"),
    [
        ({"input_columns": REMOVE}, "input columns"),
        ({"output_columns": REMOVE}, "output column"),
        ({"parameters": REMOVE}, "coefficients"),
        ({"parameters": {"coefficients": [1.0, 2.0]}}, "intercept"),
        ({"metrics": REMOVE}, "training R²"),
        ({"metrics": {"train": {"r2": 1.0, "mse": 0.0}}}, "test R²"),
        ({"training": REMOVE}, "number of training rows"),
        ({"description": REMOVE}, "description"),
        ({"version": REMOVE}, "format version"),
    ],
)
def test_missing_information_is_reported(saved: Path, entries: dict[str, object], what: str) -> None:
    """Each piece of information the interface needs is required, and its absence is named.

    Case: a missing key raises ``KeyError``, or the model is loaded with a default value.
    Affects: core.io.import_model.import_model
    How: the saved fixture without each required entry or sub-entry.
    """
    assert f"incomplete: it does not contain the {what}" in _load_error(_rewrite(saved, **entries))


@pytest.mark.parametrize(
    ("entries", "what"),
    [
        ({"input_columns": []}, "input columns"),
        ({"input_columns": "temperatura"}, "input columns"),
        ({"input_columns": [["temperatura"], "humedad"]}, "input columns"),
        ({"output_columns": ["consumo", "otro"]}, "output column"),
        ({"parameters": {"coefficients": [1.0], "intercept": 2.0}}, "coefficients"),
        ({"parameters": {"coefficients": [1.0, "2"], "intercept": 2.0}}, "coefficients"),
        ({"parameters": {"coefficients": [1.0, True], "intercept": 2.0}}, "coefficients"),
        ({"parameters": {"coefficients": [1.0, 2.0], "intercept": None}}, "intercept"),
        ({"parameters": b'{"coefficients": [1.0, NaN], "intercept": 2.0}'}, "coefficients"),
        ({"parameters": b'{"coefficients": [1.0, 2.0], "intercept": 1' + b"0" * 400 + b"}"}, "intercept"),
        ({"metrics": {"train": {"r2": "high", "mse": 0.0}, "test": {"r2": 1.0, "mse": 0.0}}}, "training R²"),
        ({"training": {"train_rows": 0, "test_rows": 2}}, "number of training rows"),
        ({"training": {"train_rows": 6, "test_rows": 2.5}}, "number of test rows"),
        ({"description": 5}, "description"),
        ({"description": b"{not json"}, "description"),
        ({"input_columns": ["temperatura", "temperatura"]}, "input and output columns"),
        ({"output_columns": ["humedad"]}, "input and output columns"),
    ],
)
def test_invalid_information_is_reported(saved: Path, entries: dict[str, object], what: str) -> None:
    """Values of the wrong type, or that no trained model could have, are refused and named.

    Case: a damaged value is loaded and shown, or fails later while predicting.
    Affects: core.io.import_model.import_model
    How: the saved fixture with wrong types, wrong lengths, NaN, overflowing numbers, broken JSON and overlapping columns.
    """
    assert f"damaged: it has an invalid value for the {what}" in _load_error(_rewrite(saved, **entries))


def test_changed_coefficients_that_do_not_match_the_graph_are_reported(saved: Path) -> None:
    """Metadata coefficients that differ from those of the ONNX graph are refused.

    Case: the interface shows a formula that is not the one the model uses to predict.
    Affects: core.io.import_model.import_model
    How: the saved fixture with every coefficient of the metadata doubled.
    """
    parameters = _metadata(saved)["parameters"]
    doubled = {"coefficients": [2 * value for value in parameters["coefficients"]], "intercept": parameters["intercept"]}

    assert "does not match" in _load_error(_rewrite(saved, parameters=doubled))


def test_metadata_of_a_model_with_other_inputs_is_reported(saved: Path, tmp_path: Path) -> None:
    """Metadata of a model with other inputs than the graph is refused.

    Case: a graph with one input is loaded with the metadata of a model with two, and fails when predicting.
    Affects: core.io.import_model.import_model
    How: a simple model whose metadata is replaced with that of the two-input fixture.
    """
    simple = export_model(create_model(TRAIN, TEST, ["temperatura"], "consumo"), tmp_path / "simple.onnx").model

    assert "does not match" in _load_error(_rewrite(simple, **_metadata(saved)))


def test_file_too_large_to_be_a_model_is_reported(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file larger than the model size limit is refused before reading it whole.

    Case: a large file is read into memory, freezing the application.
    Affects: core.io.import_model.import_model
    How: the size limit is set one byte below the size of the saved fixture.
    """
    monkeypatch.setattr(import_module, "MAX_MODEL_BYTES", saved.stat().st_size - 1)

    assert "too large" in _load_error(saved)


def test_file_without_read_permission_is_reported(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that cannot be opened for lack of permission is reported.

    Case: the ``PermissionError`` reaches the interface instead of a clear message.
    Affects: core.io.import_model.import_model
    How: ``Path.open`` is simulated to raise ``PermissionError`` for the saved fixture.
    """

    def denied(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "open", denied)

    assert "permission denied" in _load_error(saved)
