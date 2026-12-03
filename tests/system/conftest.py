"""Fixtures for the system tests, which run the cases of ``docs/test_plan.md`` end to end with Playwright.

Each test starts the real application in a new process, as ``uv run sustentable`` does, but on Pysual's web backend,
so Chromium can show and drive it. Nothing of the project is simulated. Only the operating system's file browser is
replaced: Playwright cannot reach a native dialog, so a fake ``zenity`` answers it with the path the test chooses,
as a user would type it.

Requirements, or the tests are skipped:

- Linux, where Pysual opens files with ``zenity``.
- The example dataset ``data/housing.csv`` (section 2.1 of the test plan), for the cases that use it.

Chromium for Playwright is installed once with ``uv run playwright install chromium``.
Run the tests with ``uv run pytest tests/system``; add ``--headed --slowmo 300`` to watch them.
"""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page

ROOT = Path(__file__).resolve().parents[2]
HOUSING_CSV = ROOT / "data" / "housing.csv"
# The reference screen of the test plan (CP-60). The browser viewport is the size of the application window.
SCREEN = {"width": 1366, "height": 768}
START_TIMEOUT_S = 30
# Loading the 20,640 rows of housing.csv and training a model take a few seconds on a slow machine.
TIMEOUT_MS = 20_000
# A click that must change nothing gives no signal to wait for, so the test waits this long before checking.
SETTLE_MS = 500
# Interval between two readings of a control's position while waiting for the layout to settle.
STABLE_MS = 150
# Messages the footer shows while the application is busy and ignores the controls.
BUSY = re.compile(
    r"^(Loading dataset|Splitting dataset|Preprocessing data|Creating model|Restoring dataset preview|Saving model|Loading model)…$"
)
SPLIT_SHARE = re.compile(r"^Train: .* \| Test: ")
# Offsets of the controls that show no text, measured from the left edge of the label beside them.
SLIDER_OFFSET = 236 + 40
SEED_OFFSET = 236 + 90
DROPDOWN_OFFSET = 124 + 60

_FAKE_ZENITY = """#!{python}
\"\"\"Stand-in for zenity's file browser: answer with the next path queued by the test.\"\"\"
import json, os, sys

with open(os.environ["FAKE_DIALOG_LOG"], "a", encoding="utf-8") as file:
    file.write(json.dumps(sys.argv[1:]) + "\\n")
queue = os.environ["FAKE_DIALOG_QUEUE"]
with open(queue, encoding="utf-8") as file:
    answers = json.load(file)
if answers:
    answer = answers.pop(0)
    with open(queue, "w", encoding="utf-8") as file:
        json.dump(answers, file)
else:
    # Nothing queued: accept the file the browser proposes, as a user pressing "Save" would, or cancel.
    proposals = [arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--filename=")]
    if not proposals:
        sys.exit(int(os.environ["ZENITY_CANCEL"]))
    answer = proposals[0]
print(answer)
"""


class FileBrowser:
    """The fake file browser: queues the paths the user chooses and records each time the browser is opened."""

    def __init__(self, folder: Path) -> None:
        """Install the fake ``zenity`` in ``folder``."""
        self.folder = folder
        self.queue = folder / "queue.json"
        self.log = folder / "dialogs.log"
        self.queue.write_text("[]", encoding="utf-8")
        self.log.touch()
        script = folder / "zenity"
        script.write_text(_FAKE_ZENITY.format(python=sys.executable), encoding="utf-8")
        script.chmod(0o755)

    def choose(self, *paths: Path) -> None:
        """Answer the next openings of the browser with ``paths``, in order."""
        answers = json.loads(self.queue.read_text(encoding="utf-8"))
        self.queue.write_text(json.dumps([*answers, *map(str, paths)]), encoding="utf-8")

    def environment(self) -> dict[str, str]:
        """Environment that makes the application find this browser instead of the real one."""
        return {
            "PATH": f"{self.folder}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_DIALOG_QUEUE": str(self.queue),
            "FAKE_DIALOG_LOG": str(self.log),
            # Pysual only offers file dialogs inside a desktop session.
            "DISPLAY": os.environ.get("DISPLAY") or ":0",
        }


class SustentableApp:
    """The application seen from the user's side: its texts, its clicks and its keys.

    Pysual draws the window as one SVG, so controls are found by the text drawn on them and clicked like a user would.
    Messages that wrap are drawn as one ``<text>`` per line, so the window's text is read as one string.
    Controls without text (slider, seed field, drop-down) are clicked at a fixed offset from the label beside them.
    """

    def __init__(self, page: Page, files: FileBrowser) -> None:
        """Drive the application shown in ``page``, whose file browser is ``files``."""
        self.page = page
        self.files = files

    # Reading the window -------------------------------------------------------------------------------------------

    def text(self) -> str:
        """All the text the window shows, with single spaces between lines."""
        return _normalize(" ".join(self.page.locator("svg text").all_text_contents()))

    def expect_text(self, text: str) -> None:
        """Wait until the window shows ``text``, which may span several lines."""
        try:
            self.page.wait_for_function(
                """needle => [...document.querySelectorAll('svg text')]
                    .map(node => node.textContent).join(' ').replace(/\\s+/g, ' ').includes(needle)""",
                arg=_normalize(text),
                timeout=TIMEOUT_MS,
            )
        except Exception as error:
            raise AssertionError(f"The window does not show {text!r}. It shows: {self.text()!r}") from error

    def expect_no_text(self, text: str) -> None:
        """Check that the window does not show ``text`` once pending work has finished and been drawn."""
        self.page.wait_for_timeout(SETTLE_MS)
        self.wait_idle()
        assert _normalize(text) not in self.text(), f"The window shows {text!r}. It shows: {self.text()!r}"

    def get(self, text: str | re.Pattern[str], index: int = 0) -> Locator:
        """The ``index``-th piece of text that reads exactly ``text``, in drawing order."""
        return self.page.get_by_text(text, exact=True).nth(index)

    def expect_whole(self, *texts: str, index: int = 0) -> None:
        """Check that each of ``texts`` is drawn complete, inside the window and not hidden by the box that holds it.

        ``index`` picks which match of each text is checked, in drawing order. A shortened text ends with "…" and is not
        found; a clipped one extends beyond the clip of its container.
        """
        for text in texts:
            locator = self.get(text, index)
            try:
                locator.wait_for(timeout=SETTLE_MS * 4)
            except Exception as error:
                raise AssertionError(f"{text!r} is not drawn complete. The window shows: {self.text()!r}") from error
            self.stable_box(locator)
            problem = locator.evaluate(
                _CLIPPING_SCRIPT, {"width": self.page.viewport_size["width"], "height": self.page.viewport_size["height"]}
            )
            assert not problem, f"{text!r} is cut off: {problem}"

    def expect_apart(self, *texts: str) -> None:
        """Check that no two of ``texts`` are drawn over each other."""
        boxes = {text: self.stable_box(self.get(text)) for text in texts}
        for first, a in boxes.items():
            for second, b in boxes.items():
                if first < second:
                    overlap = (
                        a["x"] < b["x"] + b["width"]
                        and b["x"] < a["x"] + a["width"]
                        and a["y"] < b["y"] + b["height"]
                        and b["y"] < a["y"] + a["height"]
                    )
                    assert not overlap, f"{first!r} {a} and {second!r} {b} overlap"

    def shown_test_percent(self) -> float:
        """The test percentage the split step shows."""
        shown = self.page.get_by_text(SPLIT_SHARE).text_content() or ""
        return float(re.search(r"Test: ([\d.]+)%", shown).group(1))

    def stable_box(self, locator: Locator) -> dict[str, float]:
        """Where ``locator`` is drawn, after two readings in a row agree.

        The application sends each new layout as a separate frame, so a control can still move after it appears.
        """
        locator.wait_for(timeout=TIMEOUT_MS)
        previous = None
        for _ in range(TIMEOUT_MS // STABLE_MS):
            box = locator.bounding_box()
            if box is not None and box == previous:
                return box
            previous = box
            self.page.wait_for_timeout(STABLE_MS)
        raise AssertionError(f"{locator} never stopped moving")

    def wait_idle(self) -> None:
        """Wait until the footer no longer reports a task in progress, such as "Loading dataset…".

        While one runs, the application ignores the controls, and a user waits for it to finish.
        """
        self.page.wait_for_function(
            "pattern => ![...document.querySelectorAll('svg text')].some(node => new RegExp(pattern).test(node.textContent))",
            arg=BUSY.pattern,
            timeout=TIMEOUT_MS,
        )

    # Acting on the window -----------------------------------------------------------------------------------------

    def click(self, text: str | re.Pattern[str], index: int = 0) -> None:
        """Click the control that shows ``text``, once the application is idle and the layout has stopped moving it."""
        locator = self.get(text, index)
        self.stable_box(locator)
        self.wait_idle()
        self.click_at(self.stable_box(locator), 0)

    def click_at(self, box: dict[str, float], offset: float) -> None:
        """Click ``offset`` px to the right of the left edge of ``box``, at its middle height; ``0`` clicks its center."""
        x = box["x"] + offset if offset else box["x"] + box["width"] / 2
        self.page.mouse.click(x, box["y"] + box["height"] / 2)

    def click_text_field(self, box: dict[str, float], offset: float) -> None:
        """Click the text field ``offset`` px right of ``box`` and wait until it takes the typing.

        The page types into a hidden text area, which only takes the focus once the application asks for text.
        """
        self.wait_idle()
        self.click_at(box, offset)
        self.page.wait_for_function("() => document.activeElement?.id === 'editor'", timeout=TIMEOUT_MS)

    def tab(self, name: str) -> None:
        """Click the step bar tab called ``name``; the step bar is drawn first, so it is the first match.

        A narrow window shortens the tab names, such as "Data…" for "Dataset".
        """
        shortened = [re.escape(name[:length]) + "…" for length in range(1, len(name))]
        self.click(re.compile("^(" + "|".join([re.escape(name), *shortened]) + ")$"))

    def expect_tab_unavailable(self, name: str, content: str) -> None:
        """Click the tab ``name`` and check that its step, recognized by ``content``, does not open."""
        self.tab(name)
        self.expect_no_text(content)

    def load_dataset(self, path: Path) -> None:
        """Start dialog: click "Load dataset", choose ``path`` in the file browser and wait for the table."""
        self.files.choose(path)
        self.click("Load dataset")
        self.expect_text(f"{path.name} · ")

    def check_input(self, *columns: str) -> None:
        """Check ``columns`` in the "INPUTS (X)" list, which is drawn before the "OUTPUT (Y)" list."""
        for column in columns:
            self.click(column, 0)

    def choose_output(self, column: str) -> None:
        """Choose ``column`` in the "OUTPUT (Y)" list, the second list that shows it."""
        self.click(column, 1)

    def select_columns(self, inputs: tuple[str, ...], output: str) -> None:
        """Check the inputs, choose the output and click "Confirm columns"; wait for the split step."""
        self.check_input(*inputs)
        self.choose_output(output)
        self.click("Confirm columns")
        self.expect_text("Random seed")

    def confirm_split(self) -> None:
        """Click "Confirm split" and wait for the preprocessing step."""
        self.click("Confirm split")
        self.expect_text("Apply preprocessing")

    def apply_preprocessing(self, strategy: str) -> None:
        """Choose ``strategy`` in the "Strategy" drop-down and click "Apply preprocessing"."""
        self.click_at(self.stable_box(self.get("Strategy")), DROPDOWN_OFFSET)
        # The open list is drawn last, over the window.
        self.click(strategy, -1)
        self.click("Apply preprocessing")
        self.expect_text("Preprocessing applied.")

    def create_model(self) -> None:
        """Click "Create model", wait for the "Model created" message and close it with "OK"."""
        self.click("Create model")
        self.expect_text("Model created successfully.")
        self.click("OK")
        self.expect_no_text("Model created successfully.")

    def prepare_model(self, inputs: tuple[str, ...], output: str, strategy: str | None = None) -> None:
        """Confirm the columns and the default split, preprocess with ``strategy`` if given, continue and create the model."""
        self.select_columns(inputs, output)
        self.confirm_split()
        if strategy is not None:
            self.apply_preprocessing(strategy)
        self.click("Continue")
        self.create_model()

    def click_slider(self) -> None:
        """Click on the test percentage slider."""
        self.click_at(self.stable_box(self.page.get_by_text(SPLIT_SHARE)), SLIDER_OFFSET)

    def press_until_test_percent(self, target: float) -> None:
        """Press the arrow keys on the focused slider until the test percentage is ``target``."""
        for _ in range(101):
            current = self.shown_test_percent()
            if current == target:
                return
            self.page.keyboard.press("ArrowRight" if current < target else "ArrowLeft")
            self.expect_no_text(f"Test: {current:.1f}%")
        raise AssertionError(f"The slider never reached {target} %")

    def type_seed(self, seed: str) -> None:
        """Click the "Random seed" field, delete its value, type ``seed`` and press Enter."""
        self.click_text_field(self.stable_box(self.get("Random seed")), SEED_OFFSET)
        self.page.keyboard.press("ControlOrMeta+A")
        self.page.keyboard.press("Backspace")
        self.page.keyboard.type(seed)
        self.page.keyboard.press("Enter")
        self.wait_idle()

    def type_description(self, text: str) -> None:
        """Click the "DESCRIPTION" area of the model step and type ``text``."""
        box = self.stable_box(self.get("DESCRIPTION"))
        self.click_text_field({**box, "y": box["y"] + 60}, 100)
        self.page.keyboard.type(text)

    def type_input(self, column: str, value: str) -> None:
        """Type ``value`` in the field of ``column`` in the "INPUTS" area of the prediction step."""
        # The field is 152 px right of the left edge of its label: a 140 px label and 12 px of spacing.
        self.click_text_field(self.stable_box(self.get(column)), 152 + 100)
        self.page.keyboard.type(value)


# Returns why the text node is cut off, or "" when it is not: outside the window, or beyond a clip of its containers.
_CLIPPING_SCRIPT = """(node, window) => {
    const box = node.getBBox(), margin = 1;
    const inside = (outer) => box.x >= outer.x - margin && box.y >= outer.y - margin
        && box.x + box.width <= outer.x + outer.width + margin && box.y + box.height <= outer.y + outer.height + margin;
    if (!inside({x: 0, y: 0, width: window.width, height: window.height})) return "outside the window";
    for (let element = node; element && element.tagName !== "svg"; element = element.parentElement) {
        const reference = element.getAttribute("clip-path");
        const clip = reference && document.getElementById(reference.slice(5, -1));
        if (clip && clip.firstElementChild && !inside(clip.firstElementChild.getBBox())) return "hidden by its container";
    }
    return "";
}"""


def _normalize(text: str) -> str:
    """Collapse runs of white space, so wrapped lines read as one sentence."""
    return re.sub(r"\s+", " ", text).strip()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip tests using the Linux file dialog before Playwright starts its session-scoped browser."""
    if not sys.platform.startswith("linux") and isinstance(item, pytest.Function) and "files" in item.fixturenames:
        pytest.skip("the fake file browser replaces zenity, which Pysual only uses on Linux")


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict) -> dict:
    """Open every page with the reference screen size of the test plan."""
    return {**browser_context_args, "viewport": SCREEN}


@pytest.fixture
def housing_csv() -> Path:
    """The example dataset ``data/housing.csv`` (section 2.1 of the test plan)."""
    if not HOUSING_CSV.is_file():
        pytest.skip(f"{HOUSING_CSV.relative_to(ROOT)} is missing; copy the example datasets to data/")
    return HOUSING_CSV


@pytest.fixture
def files(tmp_path: Path) -> FileBrowser:
    """The fake file browser, installed in a folder of its own."""
    folder = tmp_path / "file_browser"
    folder.mkdir()
    return FileBrowser(folder)


@pytest.fixture
def open_app(files: FileBrowser, page: Page, tmp_path: Path) -> Iterator[Callable[[], SustentableApp]]:
    """Open the application as ``uv run sustentable`` does, closing the one opened before; close the last one at the end."""
    processes: list[subprocess.Popen] = []

    def open_() -> SustentableApp:
        for process in processes:
            _close(process)
        log = tmp_path / f"application_{len(processes)}.log"
        environment = {
            **os.environ,
            **files.environment(),
            "PYSUAL_BACKEND": "web",
            # Pysual opens the page in the default browser; Playwright opens it instead.
            "BROWSER": "true",
        }
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(
                [sys.executable, "-c", "from sustentable import main; main()"],
                cwd=ROOT,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        processes.append(process)
        page.goto(_wait_for_url(process, log))
        page.get_by_text("Load dataset", exact=True).wait_for(timeout=TIMEOUT_MS)
        return SustentableApp(page, files)

    yield open_
    for process in processes:
        _close(process)


@pytest.fixture
def app(open_app: Callable[[], SustentableApp]) -> SustentableApp:
    """The application freshly opened, with the "How do you want to start?" dialog on top."""
    return open_app()


def _wait_for_url(process: subprocess.Popen, log: Path) -> str:
    """Read the address Pysual prints when the window opens; fail with the application's output if it never does."""
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if match := re.search(r"Pysual web: (http://\S+)", log.read_text(encoding="utf-8")):
            return match.group(1)
        if process.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError("The application did not open its window:\n" + log.read_text(encoding="utf-8"))


def _close(process: subprocess.Popen) -> None:
    """Close the application, as closing its window does."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
