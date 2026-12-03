"""Check that the split step's seed editor accepts only whole numbers."""

import pytest

from sustentable.gui.steps.split_step import SplitStep, _SeedEditor


@pytest.mark.parametrize("text", ["3.5", "7.0", "1e3", "abc", ""])
def test_seed_editor_rejects_non_integers(text: str) -> None:
    """A seed with decimals or any non-integer text is refused with a clear message."""
    editor = _SeedEditor(42.0, decimals=0)
    editor.entry.text = text

    with pytest.raises(ValueError) as error:
        editor.read()

    assert editor.error_message(error.value, SplitStep().seed_input) == "Enter a whole number."


@pytest.mark.parametrize(("text", "expected"), [("7", 7.0), (" 0 ", 0.0), ("4294967295", 4294967295.0)])
def test_seed_editor_accepts_integers(text: str, expected: float) -> None:
    """Whole numbers are read as the seed value."""
    editor = _SeedEditor(42.0, decimals=0)
    editor.entry.text = text

    assert editor.read() == expected
