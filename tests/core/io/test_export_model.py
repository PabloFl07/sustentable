"""Unit tests for saving a regression model as a single ONNX file with its metadata, without the dataset or the charts."""

import json
import math
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import numpy_helper
from pandas import DataFrame

from sustentable.core.io import export_model as export_module
from sustentable.core.io.export_model import ModelExportError, build_metadata, export_model, model_files
from sustentable.core.model.regression import RegressionModel, create_model

# Values that only appear in the dataset, so finding them in a saved file would mean the data leaked into it.
TRAIN = DataFrame(
    {
        "temperatura": [11.125, 13.375, 17.625, 19.875, 23.125, 29.375],
        "humedad": [41.5, 47.25, 52.75, 49.5, 63.25, 58.75],
        "consumo": [101.0625, 117.4375, 139.8125, 142.1875, 171.5625, 189.9375],
    }
)
TEST = DataFrame({"temperatura": [15.625, 21.875], "humedad": [44.75, 61.25], "consumo": [126.3125, 163.6875]})
EXPECTED_KEYS = {
    "name",
    "format",
    "version",
    "model_type",
    "model_file",
    "formula",
    "input_columns",
    "output_columns",
    "parameters",
    "metrics",
    "description",
    "training",
    "dependencies",
}


@pytest.fixture
def model() -> RegressionModel:
    """A multiple regression trained on the small dataset above."""
    return create_model(TRAIN, TEST, ["temperatura", "humedad"], "consumo")


def _load(path: Path) -> dict[str, object]:
    """Every metadata entry of the saved file, decoded."""
    return {prop.key: json.loads(prop.value) for prop in onnx.load(path).metadata_props}


def _dataset_values() -> set[float]:
    """Every number of the training and test subsets."""
    return {float(value) for frame in (TRAIN, TEST) for value in frame.to_numpy().ravel()}


# ----------------------------------------------------------------------------
# File names
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chosen", "model_name"),
    [
        ("energía", "energía.onnx"),
        ("energía.onnx", "energía.onnx"),
        ("modelo.ONNX", "modelo.ONNX"),
        ("modelo.v2", "modelo.v2.onnx"),
    ],
)
def test_extension_is_added_when_missing(tmp_path: Path, chosen: str, model_name: str) -> None:
    """The ONNX extension is added when the chosen name does not end in it, in any case.

    Case: a name with another dot is taken as having an extension, or ``.ONNX`` gets a second extension.
    Affects: core.io.export_model.model_files
    How: the names ``energía``, ``energía.onnx``, ``modelo.ONNX`` and ``modelo.v2``.
    """
    files = model_files(tmp_path / chosen)
    assert files.model == tmp_path / model_name


# ----------------------------------------------------------------------------
# Saved information
# ----------------------------------------------------------------------------


def test_metadata_contains_everything_needed_to_show_the_model(tmp_path: Path, model: RegressionModel) -> None:
    """The saved metadata has the formula, columns, parameters, metrics on both subsets, description and row counts.

    Case: a field the interface needs to show a loaded model is missing or holds the wrong value.
    Affects: core.io.export_model.export_model, core.io.export_model.build_metadata
    How: a model of two inputs trained on 6 rows and tested on 2, saved with a description; every metadata key is checked.
    """
    files = export_model(model, tmp_path / "modelo", "Predice el consumo según la temperatura y la humedad.")
    metadata = _load(files.model)

    assert set(metadata) == EXPECTED_KEYS
    assert metadata["format"] == "ONNX" and metadata["model_type"] == "LinearRegression"
    assert metadata["model_file"] == "modelo.onnx"
    assert metadata["formula"] == model.formula
    assert metadata["formula"].startswith("consumo = ") and "temperatura" in metadata["formula"] and "humedad" in metadata["formula"]
    assert metadata["input_columns"] == ["temperatura", "humedad"]
    assert metadata["output_columns"] == ["consumo"]
    assert metadata["parameters"]["coefficients"] == pytest.approx(list(model.coefficients))
    assert metadata["parameters"]["intercept"] == pytest.approx(model.intercept)
    assert metadata["metrics"] == {
        "train": {"r2": pytest.approx(model.train_metrics.r2), "mse": pytest.approx(model.train_metrics.mse)},
        "test": {"r2": pytest.approx(model.test_metrics.r2), "mse": pytest.approx(model.test_metrics.mse)},
    }
    assert metadata["description"] == "Predice el consumo según la temperatura y la humedad."
    assert metadata["training"] == {"train_rows": 6, "test_rows": 2}


def test_empty_description_is_saved(tmp_path: Path, model: RegressionModel) -> None:
    """A model saved without a description stores an empty one.

    Case: the description key is left out, so loading the model reports it as incomplete.
    Affects: core.io.export_model.export_model, core.io.export_model.build_metadata
    How: the fixture model saved without passing a description.
    """
    files = export_model(model, tmp_path / "modelo.onnx")
    assert _load(files.model)["description"] == ""


def test_undefined_metric_is_saved_as_null(tmp_path: Path) -> None:
    """An undefined R² is stored as JSON ``null`` instead of a non-standard ``NaN``.

    Case: ``json.dumps`` writes ``NaN``, which strict JSON readers reject.
    Affects: core.io.export_model.export_model, core.io.export_model.build_metadata
    How: a simple model tested on a single row, whose test R² is NaN.
    """
    model = create_model(TRAIN, TEST.head(1), ["temperatura"], "consumo")
    assert math.isnan(model.test_metrics.r2)
    files = export_model(model, tmp_path / "modelo.onnx")
    assert _load(files.model)["metrics"]["test"]["r2"] is None


def test_onnx_model_predicts_without_the_dataset(tmp_path: Path, model: RegressionModel) -> None:
    """The saved ONNX graph gives the same predictions as the trained model.

    Case: the converted graph has the wrong coefficients or input order.
    Affects: core.io.export_model.export_model
    How: the saved file is run with onnxruntime on two new rows and compared with ``model.predict``.
    """
    files = export_model(model, tmp_path / "modelo.onnx")
    session = onnxruntime.InferenceSession(files.model.read_bytes(), providers=["CPUExecutionProvider"])
    rows = DataFrame({"temperatura": [5.0, 40.0], "humedad": [30.0, 90.0]})
    predicted = session.run(None, {session.get_inputs()[0].name: rows.to_numpy(dtype=np.float32)})[0].reshape(-1)
    np.testing.assert_allclose(predicted, model.predict(rows), rtol=1e-4)


# ----------------------------------------------------------------------------
# Information that is not saved
# ----------------------------------------------------------------------------


def test_metadata_does_not_contain_the_dataset(tmp_path: Path, model: RegressionModel) -> None:
    """No dataset value, chart or extra file is saved with the model.

    Case: the training rows or the chart are written to the metadata or next to the model, leaking the data.
    Affects: core.io.export_model.export_model, core.io.export_model.build_metadata
    How: every number of the metadata is compared with the dataset values, and the folder listing with the model file alone.
    """
    files = export_model(model, tmp_path / "modelo.onnx")
    metadata = _load(files.model)

    def numbers(value: object) -> list[float]:
        if isinstance(value, dict):
            return [number for item in value.values() for number in numbers(item)]
        if isinstance(value, list):
            return [number for item in value for number in numbers(item)]
        return [float(value)] if isinstance(value, int | float) and not isinstance(value, bool) else []

    assert not _dataset_values() & set(numbers(metadata))
    for forbidden in ("dataset", "points", "chart", "plot", "image", "png"):
        assert forbidden not in metadata.keys()
    assert {path.name for path in tmp_path.iterdir()} == {"modelo.onnx"}


def test_onnx_file_only_stores_the_parameters(tmp_path: Path, model: RegressionModel) -> None:
    """The ONNX graph keeps only the coefficients and the intercept, not the rows used to train it.

    Case: the converter embeds training data in the graph, leaking it in the model file.
    Affects: core.io.export_model.export_model
    How: every number stored in the graph tensors and attributes is compared with the model parameters and the dataset values.
    """
    files = export_model(model, tmp_path / "modelo.onnx")
    graph = onnx.load_from_string(files.model.read_bytes()).graph
    tensors = [*graph.initializer, *(attribute.t for node in graph.node for attribute in node.attribute if attribute.HasField("t"))]
    numbers = [numpy_helper.to_array(tensor).astype(float).ravel() for tensor in tensors]
    numbers += [np.asarray(attribute.floats, dtype=float) for node in graph.node for attribute in node.attribute]
    numbers += [np.asarray([attribute.f]) for node in graph.node for attribute in node.attribute if attribute.HasField("f")]
    stored = np.concatenate(numbers)
    expected = np.array([*model.coefficients, model.intercept])
    assert stored.size == expected.size
    np.testing.assert_allclose(np.sort(stored), np.sort(expected), rtol=1e-5)
    assert not _dataset_values() & {round(float(value), 6) for value in stored}


# ----------------------------------------------------------------------------
# Destinations and errors
# ----------------------------------------------------------------------------


def test_folder_with_spaces_accents_and_enye(tmp_path: Path, model: RegressionModel) -> None:
    """Models are saved in folders and with names that have spaces, accents and ñ.

    Case: a non-ASCII path fails to save, or the stored file name is encoded wrongly.
    Affects: core.io.export_model.export_model, core.io.export_model.model_files
    How: the model saved as ``Mis modelos de energía/Año 2026 – diseño/predicción del consumo``.
    """
    folder = tmp_path / "Mis modelos de energía" / "Año 2026 – diseño"
    folder.mkdir(parents=True)
    files = export_model(model, folder / "predicción del consumo")
    assert files.model == folder / "predicción del consumo.onnx"
    assert _load(files.model)["model_file"] == "predicción del consumo.onnx"


def test_existing_files_are_replaced(tmp_path: Path, model: RegressionModel) -> None:
    """Saving over an existing file replaces it with the new model.

    Case: the old file is kept, or saving fails because the file exists.
    Affects: core.io.export_model.export_model
    How: a file with the bytes ``old`` is overwritten with the fixture model and a new description.
    """
    files = model_files(tmp_path / "modelo.onnx")
    files.model.write_bytes(b"old")
    export_model(model, files.model, "Nueva versión")
    assert files.model.read_bytes() != b"old"
    assert _load(files.model)["description"] == "Nueva versión"


def test_missing_folder_raises_a_clear_error(tmp_path: Path, model: RegressionModel) -> None:
    """Saving into a folder that does not exist raises ``ModelExportError`` and writes nothing.

    Case: the folder is created silently, or a raw ``FileNotFoundError`` reaches the interface.
    Affects: core.io.export_model.export_model
    How: the fixture model saved to ``missing/modelo.onnx`` inside ``tmp_path``.
    """
    with pytest.raises(ModelExportError, match="does not exist"):
        export_model(model, tmp_path / "missing" / "modelo.onnx")
    assert not any(tmp_path.iterdir())


def test_permission_error_keeps_existing_files_and_leaves_no_temporary_files(
    tmp_path: Path, model: RegressionModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A permission error is reported clearly, the previous file is untouched and no temporary file is left behind.

    Case: a failed save truncates the existing model or leaves a temporary file in the folder.
    Affects: core.io.export_model.export_model
    How: an existing file with the bytes ``old``; ``os.replace`` is simulated to raise ``PermissionError``.
    """
    files = model_files(tmp_path / "modelo.onnx")
    files.model.write_bytes(b"old")

    def denied(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(export_module.os, "replace", denied)
    with pytest.raises(ModelExportError, match="no permission"):
        export_model(model, files.model)
    assert files.model.read_bytes() == b"old"
    assert {path.name for path in tmp_path.iterdir()} == {"modelo.onnx"}


def test_build_metadata_keeps_non_text_column_labels(model: RegressionModel) -> None:
    """Column labels that JSON can represent, such as numbers, are kept as they are.

    Case: numeric labels are converted to text, so the loaded model no longer finds its columns.
    Affects: core.io.export_model.build_metadata
    How: a model whose input columns are labelled 0 and 1; the metadata is serialized as strict JSON.
    """
    numeric = create_model(TRAIN.set_axis([0, 1, "consumo"], axis=1), TEST.set_axis([0, 1, "consumo"], axis=1), [0, 1], "consumo")
    metadata = build_metadata(numeric)
    assert metadata["input_columns"] == [0, 1]
    json.dumps(metadata, allow_nan=False)
