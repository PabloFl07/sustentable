"""Start screen and guided dataset workflow with modular forms and one persistent data preview."""

import asyncio
import re
from collections.abc import AsyncIterator, Hashable
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path

from pandas import DataFrame, concat
from pysual import (
    App,
    Button,
    CapabilityError,
    ChangeEvent,
    ClickEvent,
    ClosingEvent,
    Container,
    Label,
    Stepper,
    Theme,
    UiEvent,
    autoconfig,  # noqa: F401 (importing it applies pysual's environment defaults)
    get_theme,
)
from pysual.errors import LifecycleError

from sustentable.core.io.exceptions import DataImportError
from sustentable.core.io.export_model import MODEL_EXTENSION, ModelExportError, export_model, model_files
from sustentable.core.io.import_model import ModelImportError, import_model
from sustentable.core.io.readers import SUPPORTED_EXTENSIONS, get_reader
from sustentable.core.model.regression import FitPlot, FitPlot3D, RegressionModel, create_model, fit_plot
from sustentable.core.processing.data_processing import process_nan_values
from sustentable.gui.controls.action_tile import with_action_tile
from sustentable.gui.controls.confirm_dialog import ConfirmDialog
from sustentable.gui.controls.error_dialog import ErrorDialog
from sustentable.gui.controls.loading_spinner import LoadingSpinner
from sustentable.gui.controls.panda_grid import PandaGrid
from sustentable.gui.controls.scatter_chart import LineSeries, PlaneSeries, PointSeries, PointSeries3D, ScatterChart
from sustentable.gui.controls.sidebar_button import SidebarButton, with_sidebar_button
from sustentable.gui.start_screen import StartScreen
from sustentable.gui.steps.columns_step import ColumnsStep
from sustentable.gui.steps.dataset_step import DatasetStep
from sustentable.gui.steps.model_step import ModelStep
from sustentable.gui.steps.predict_step import PredictStep
from sustentable.gui.steps.preprocess_step import PreprocessStep
from sustentable.gui.steps.split_step import SplitStep

OPEN_ERROR_TITLE = "Unable to open dataset"
MODEL_ERROR_TITLE = "Unable to create model"
CREATED_TITLE = "Model created"
LOAD_ERROR_TITLE = "Unable to load model"
SAVE_ERROR_TITLE = "Unable to save model"
SAVED_TITLE = "Model saved"
# Below this window width the preprocess and model steps stack their parts, which do not fit side by side.
COMPACT_WIDTH = 1000
NO_DATA_NOTE = (
    "This model was loaded from a file, which holds no data, so there is no data table or fit chart. "
    "Its columns, formula and metrics are in the Model step, where its description can be edited and saved again. "
    "Open a dataset in the Dataset step to create a new model."
)
# Characters that cannot appear in a file name on Windows, macOS or Linux.
_UNSAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
# Fixed colors keep both subsets recognizable in any theme; translucent markers show where points overlap.
TRAIN_COLOR = "#60a5facc"
TEST_COLOR = "#fb923ccc"
LINE_COLOR = "#34d399"
# Pysual draws no keyboard ring when the focus color's alpha is zero.
_HIDDEN_FOCUS = "#00000000"


class DatasetWindow(App):
    """Load data, confirm regression columns and retain the confirmed train/test subsets and model.

    The window opens the workflow with a start dialog over it. The dialog offers to load a saved model or a dataset.
    Loading one discards the other, and a model with unsaved changes is only discarded after the user confirms it.

    ``dataset`` is the last successfully loaded frame. ``selection``, ``train_data`` and ``test_data``
    hold confirmed results, or ``None`` when a prerequisite has changed. ``preprocessed_data`` holds the
    (train, test) subsets without missing values in the selected columns, ready for the model.
    After preprocessing is applied the shared table shows those subsets; it shows the loaded dataset again
    once the result is discarded. On the dataset step the column lists sit beside that table.
    ``model`` is the model created from ``preprocessed_data`` or loaded from a file,
    kept for saving and predictions; while the model step is selected, its fit chart takes the place of the table.
    A loaded model has no dataset: the steps that work with data are disabled and skipped, and a note takes the place
    of the table and the chart.
    A model with two inputs draws that fit as a plane that can be rotated, panned and zoomed; the other models draw a flat chart.
    """

    dataset: DataFrame | None
    selection: tuple[list[Hashable], Hashable] | None
    train_data: DataFrame | None
    test_data: DataFrame | None
    preprocessed_data: tuple[DataFrame, DataFrame] | None
    model: RegressionModel | None

    def build(self) -> None:
        """Place the steps above the shared table, the column lists beside it, and navigation on one footer row."""
        self.title, self.width, self.height = "Sustentable", 1280, 720
        self.layout, self.padding, self.spacing = "stack", 16, 12
        self.theme = _without_focus_ring(with_action_tile(with_sidebar_button(self.theme)))
        self.dataset = self.selection = self.train_data = self.test_data = self.preprocessed_data = self.model = None
        self._busy_message = ""
        self._dataset_name = ""
        self._dataset_caption = "Dataset preview"
        self._showing_processed = False
        self._start_dismissed = False
        self.wizard = Stepper(parent=self, orientation="horizontal", linear=True, header_height=48)
        self.dataset_step = DatasetStep(parent=self.wizard)
        self.split_step = SplitStep(parent=self.wizard)
        self.preprocess_step = PreprocessStep(parent=self.wizard)
        self.model_step = ModelStep(parent=self.wizard, tokens=self.theme.tokens)
        self.load_model_button = self.model_step.load_button
        self.predict_step = PredictStep(parent=self.wizard, tokens=self.theme.tokens)
        self.loading_row = Container(parent=self, layout="stack", direction="horizontal", spacing=8, height=24, visible=False)
        self.loading_spinner = LoadingSpinner(parent=self.loading_row, width=24, height=24)
        self.loading_label = Label(parent=self.loading_row, flex=1)
        # The lists use the table's height. They stay narrow instead of stretching across the window.
        self.workspace = Container(parent=self, layout="stack", direction="horizontal", flex=1, spacing=12)
        self.column_rail = Container(parent=self.workspace, layout="stack", width=460, visible=False)
        self.columns_step = ColumnsStep(parent=self.column_rail, tokens=self.theme.tokens)
        stage = Container(parent=self.workspace, layout="stack", flex=1)
        self.preview = Container(parent=stage, layout="stack", flex=1, spacing=8)
        self.dataset_grid = PandaGrid(parent=self.preview, flex=1)
        self.preview_label = Label(parent=self.preview, text="Dataset preview", height=24)
        self.fit_panel = Container(parent=stage, layout="stack", flex=1, spacing=8, visible=False)
        self.fit_label = Label(parent=self.fit_panel, height=24)
        self.fit_chart = ScatterChart(parent=self.fit_panel, flex=1)
        self.no_data_panel = Container(parent=stage, layout="stack", flex=1, spacing=8, visible=False)
        Label(parent=self.no_data_panel, text="No data", height=24)
        Label(parent=self.no_data_panel, text=NO_DATA_NOTE, word_wrap=True, foreground=self.theme.tokens.muted)
        self.footer = Container(parent=self, layout="dock", height=36, spacing=8)
        self.advance = Button(parent=self.footer, text="Continue", dock="right", width=176)
        self.back = SidebarButton(parent=self.footer, text="Back", dock="right", width=80)
        self.feedback = Label(parent=self.footer, dock="fill")
        self.start_screen = StartScreen(tokens=self.theme.tokens)
        self.error_dialog = ErrorDialog(title=OPEN_ERROR_TITLE)
        self.notice_dialog = ErrorDialog(title=SAVED_TITLE, width=560, height=190)
        self.confirm_dialog = ConfirmDialog(width=560, height=170)
        self._place_start_screen()
        self.loaded.connect(self._present_start_screen)
        self.loaded.connect(self._fit_steps)
        self.viewport_changed.connect(self._fit_steps)
        self._refresh()

    async def columns_step_on_edited(self, event: UiEvent) -> None:
        """Invalidate dependent workflow results after the columns step changes."""
        if self._busy_message:
            return
        if self.selection != self.columns_step.selection:
            self._clear_selection()
        self._refresh()
        await self._show_raw_preview()

    async def split_step_on_edited(self, event: UiEvent) -> None:
        """Discard confirmed subsets when their allocation changes."""
        if not self._busy_message:
            self._clear_split()
            self._refresh()
            await self._show_raw_preview()

    async def preprocess_step_on_edited(self, event: UiEvent) -> None:
        """Discard an applied treatment when its options change and missing values must be treated again."""
        if not self._busy_message and self.preprocess_step.has_missing_values:
            self.preprocessed_data = None
            self._clear_model()
            self._refresh()
            await self._show_raw_preview()

    async def preprocess_step_on_apply(self, event: UiEvent) -> None:
        """Treat the missing values of both subsets off the UI thread; keep the previous state if it fails."""
        if self._busy_message or self.train_data is None or self.selection is None:
            return
        train, test, columns = self.train_data, self.test_data, self._selected_columns()
        try:
            strategy, constant = self.preprocess_step.selected_strategy, self.preprocess_step.constant_value
            async with self._busy("Preprocessing data…"):
                result = await asyncio.to_thread(process_nan_values, train, test, columns, strategy, constant)
                preview = await asyncio.to_thread(concat, [result.train, result.test], ignore_index=True)
                self._showing_processed = True
                await self.dataset_grid.load_dataframe_async(preview)
        except (TypeError, ValueError, MemoryError) as error:
            self.preprocessed_data = None
            self._clear_model()
            self.preprocess_step.clear_result()
            self._show_error(str(error) or "Not enough memory to preprocess the dataset.", title="Unable to preprocess data")
            self._refresh()
            await self._show_raw_preview()
            return
        self.preprocessed_data = result.train, result.test
        self._clear_model()
        self.preprocess_step.show_result(result)
        self.preview_label.text = f"{self._dataset_name} · preprocessed · training {len(result.train):,} + test {len(result.test):,} rows"
        self._refresh()

    async def model_step_on_create_model(self, event: UiEvent) -> None:
        """Train the model and prepare its chart off the UI thread; a failure keeps the previous model."""
        if self._busy_message or self.preprocessed_data is None or self.selection is None:
            return
        (train, test), (inputs, output) = self.preprocessed_data, self.selection
        try:
            async with self._busy("Creating model…"):
                model, plot = await asyncio.to_thread(_train_model, train, test, inputs, output)
                self._show_fit(plot)
        except (TypeError, ValueError, MemoryError) as error:
            self._show_error(str(error) or "Not enough memory to create the model.", title=MODEL_ERROR_TITLE)
            return
        self.model = model
        self.model_step.show_model(model)
        self.predict_step.show_model(model)
        kind = "simple" if model.is_simple else "multiple"
        view = "plane" if self.fit_chart.plane is not None else "fit"
        self.fit_label.text = f"{self._dataset_name} · {kind} regression {view} · training {len(train):,} + test {len(test):,} rows"
        self._show_notice(
            f"Model created successfully. {kind.capitalize()} regression trained on {model.train_metrics.rows:,} rows "
            f"and tested on {model.test_metrics.rows:,} rows.",
            CREATED_TITLE,
        )
        self._refresh()

    async def model_step_on_save_model(self, event: UiEvent) -> None:
        """Save the model created from the dataset."""
        await self._save_model(self.model_step)

    def model_step_on_edited(self, event: UiEvent) -> None:
        """Keep the footer guidance in sync with the model status, which tells whether the description is saved."""
        self._refresh()

    async def _save_model(self, panel: ModelStep) -> None:
        """Ask where to save the model shown in ``panel`` and save it off the UI thread; any failure keeps the app usable.

        The dialog proposes the file the model was last saved to or loaded from, or a name based on its output column.
        """
        model = panel.model
        if self._busy_message or model is None:
            return
        description = panel.description_text
        if not description and not await self.confirm_dialog.ask(
            "The model has no description. A short description helps to recognize the model when it is loaded later.",
            title="Empty description",
            confirm_text="Save without description",
            cancel_text="Add description",
        ):
            with suppress(LifecycleError):
                panel.description.focus()
            return
        previous = panel.saved_path
        if previous is None:
            proposal: dict[str, str] = {"suggested_name": _suggested_name(model)}
        else:
            proposal = {"suggested_name": previous.name, "initial_directory": str(previous.parent)}
        try:
            chosen = await self.choose_path(save=True, title="Save model", extensions=(MODEL_EXTENSION,), **proposal)
        except (CapabilityError, OSError, ValueError) as error:
            self._show_error(str(error), title=SAVE_ERROR_TITLE)
            return
        except LifecycleError:
            return
        if chosen is None:
            return
        try:
            files = model_files(chosen)
        except ValueError as error:
            self._show_error(str(error), title=SAVE_ERROR_TITLE)
            return
        # The save dialog already asked about the file it returned; ask about any other file that would be replaced.
        replaced = [path for path in files.paths if path != Path(chosen) and path.exists()]
        if replaced and not await self.confirm_dialog.ask(
            "These files already exist and will be replaced:\n" + "\n".join(str(path) for path in replaced),
            title="Replace existing files?",
            confirm_text="Replace",
        ):
            return
        try:
            async with self._busy("Saving model…"):
                await asyncio.to_thread(export_model, model, files.model, description)
        except (ModelExportError, OSError, ValueError) as error:
            self._show_error(str(error), title=SAVE_ERROR_TITLE)
            return
        if panel.model is model:
            panel.show_saved(files.model, description)
            self._refresh()
        self.notice_dialog.show_error(f"Model saved to:\n{files.model}", title=SAVED_TITLE)

    def _show_fit(self, plot: FitPlot | FitPlot3D) -> None:
        """Draw both subsets and the model, keeping the previous chart if the data cannot be drawn.

        Two inputs use the rotatable plane. Every other model uses the flat chart.
        """
        if isinstance(plot, FitPlot3D):
            self.fit_chart.set_volume(
                (
                    PointSeries3D("Training", plot.train_points, TRAIN_COLOR, "circle"),
                    PointSeries3D("Test", plot.test_points, TEST_COLOR, "square"),
                ),
                PlaneSeries(plot.plane_label, plot.plane, LINE_COLOR),
            )
            self.fit_chart.update(x_label=plot.x_label, y_label=plot.y_label, z_label=plot.z_label)
            return
        self.fit_chart.set_data(
            (PointSeries("Training", plot.train_points, TRAIN_COLOR, "circle"), PointSeries("Test", plot.test_points, TEST_COLOR, "square")),
            (LineSeries(plot.line_label, *plot.line, LINE_COLOR),),
        )
        self.fit_chart.update(x_label=plot.x_label, y_label=plot.y_label, z_label="")

    async def _show_raw_preview(self) -> None:
        """Reload the loaded dataset into the table when it still shows a discarded preprocessing result."""
        if not self._showing_processed or self.dataset is None:
            return
        self._showing_processed = False
        async with self._busy("Restoring dataset preview…"):
            await self.dataset_grid.load_dataframe_async(self.dataset)
        self.preview_label.text = self._dataset_caption

    def wizard_on_changed(self, event: ChangeEvent[int]) -> None:
        """Keep guidance and navigation in sync with header and keyboard navigation."""
        self._refresh()

    def back_on_click(self, event: ClickEvent) -> None:
        """Return to an earlier step without discarding its choices."""
        self.wizard.previous()

    async def advance_on_click(self, event: ClickEvent) -> None:
        """Confirm the current form before making its dependent steps reachable."""
        if not self.advance.enabled:
            return
        step = self.wizard.selected_step
        if step is self.dataset_step and self.dataset is not None and self.selection is None:
            self.selection = self.columns_step.selection
            self.split_step.reset(self.dataset)
        elif step is self.split_step and self.train_data is None:
            try:
                async with self._busy("Splitting dataset…"):
                    self.train_data, self.test_data = await self.split_step.split()
            except (TypeError, ValueError, MemoryError) as error:
                self._show_error(str(error) or "Not enough memory to split the dataset.", title="Unable to split dataset")
                return
            self.preprocess_step.load(self.train_data, self.test_data, self._selected_columns())
            # Without missing values the split is already usable and preprocessing can be skipped.
            if not self.preprocess_step.has_missing_values:
                self.preprocessed_data = self.train_data, self.test_data
        self._refresh()
        self.wizard.next()

    def _refresh(self) -> None:
        idle = not self._busy_message
        loaded = self.dataset is None and self.model is not None
        self.wizard.enabled = self.dataset_step.open_dataset.enabled = self.load_model_button.enabled = self.start_screen.enabled = idle
        # A loaded model has no data, so the steps that prepare data cannot be completed: they are skipped, not required.
        self.wizard.linear = not loaded
        for data_step in (self.columns_step, self.split_step, self.preprocess_step):
            data_step.enabled = not loaded
        self.back.enabled = not self._busy_message and self.wizard.selected_index > 0
        self.advance.text = "Continue"
        self.feedback.text = ""
        problem = ""
        open_dataset = "Open a dataset to create a new model." if loaded else "Open a dataset to begin."
        dataset_issue = open_dataset if self.dataset is None else self.columns_step.problem
        dataset_confirmed = self.dataset is not None and self.selection is not None
        for step, issue, confirmed in (
            (self.dataset_step, dataset_issue, dataset_confirmed),
            (self.split_step, self.split_step.problem, self.train_data is not None),
            (self.preprocess_step, self._preprocess_problem(), self.preprocessed_data is not None),
            (self.model_step, "" if self.model is not None else "Create the model to continue.", self.model is not None),
            (self.predict_step, "" if self.predict_step.model is not None else "Create the model before making predictions.", True),
        ):
            confirmation = f"Confirm {step.title.lower()}"
            hint = issue or ("" if confirmed else f"{confirmation} to continue.")
            # Native header/keyboard navigation uses the same current prerequisites as the footer.
            step.set_validation(hint, show_error=False)
            if step is self.wizard.selected_step:
                problem = issue
                if step is self.split_step:
                    done = f"Split confirmed with seed {self.split_step.seed}. {self.split_step.counts.text}"
                elif step is self.preprocess_step:
                    done = self.preprocess_step.status.text or self.preprocess_step.summary.text
                elif step is self.model_step:
                    done = self.model_step.status.text or "Ready to continue."
                elif step is self.predict_step:
                    done = "Enter the input values and make a prediction with the model."
                else:
                    done = "Ready to continue."
                self.feedback.text = hint or done
                if step is self.dataset_step and self.dataset is not None and self.selection is None:
                    self.advance.text = "Confirm columns"
                elif not confirmed and step is not self.model_step:
                    self.advance.text = confirmation
        if self._busy_message:
            self.feedback.text = self._busy_message
        self.advance.enabled = not self._busy_message and not problem and self.wizard.selected_index < len(self.wizard.steps) - 1
        self.model_step.set_prerequisite(self._model_prerequisite())
        if self.dataset is not None or self.model is not None:
            self._dismiss_start_screen()
        self.load_model_button.visible = self.wizard.selected_step is self.model_step
        self.column_rail.visible = self.dataset is not None and self.wizard.selected_step is self.dataset_step
        showing_fit = self.dataset is not None and self.model is not None and self.wizard.selected_step is self.model_step
        self.preview.visible = self.dataset is not None and not showing_fit
        self.fit_panel.visible, self.no_data_panel.visible = showing_fit, loaded

    def _place_start_screen(self) -> None:
        """Center the start dialog in the window."""
        area = self.content_bounds(self.bounds)
        width = self.start_screen.width if self.start_screen.width is not None else self.start_screen.bounds.width
        height = self.start_screen.height if self.start_screen.height is not None else self.start_screen.bounds.height
        self.start_screen.update(left=max(0, (area.width - width) / 2), top=max(0, (area.height - height) / 2))

    def _present_start_screen(self, event: UiEvent) -> None:
        """Open the start dialog modally once the window is running."""
        if self._start_dismissed or self.dataset is not None or self.model is not None:
            return
        self._place_start_screen()
        self.start_screen.show(modal=True, owner=self)

    def start_screen_on_closing(self, event: ClosingEvent) -> None:
        """Leave the dialog closed after the user dismisses it or a file loads."""
        self._start_dismissed = True

    def _dismiss_start_screen(self) -> None:
        """Close the start dialog after a dataset or a model is available."""
        if self._start_dismissed:
            return
        self._start_dismissed = True
        if self.start_screen.visible:
            self.start_screen.close()

    def _fit_steps(self, event: UiEvent) -> None:
        """Lay the steps out for the current window width."""
        compact = self.viewport.width < COMPACT_WIDTH
        self.preprocess_step.set_compact(compact)
        self.model_step.set_compact(compact)

    def _show_error(self, message: str, title: str) -> None:
        """Open the error dialog over the start dialog when it is open, since a new modal must belong to the active one."""
        if self.start_screen.visible:
            self.error_dialog.show_error(message, title=title, owner=self.start_screen)
        else:
            self.error_dialog.show_error(message, title=title)

    def _show_notice(self, message: str, title: str) -> None:
        """Show ``message`` when the window is running, and keep the text when it is not.

        Headless tests build the window without a runtime, which cannot present a subwindow.
        """
        if self._runtime is None:
            self.notice_dialog.title = title
            self.notice_dialog.message_text.text = message
            return
        self.notice_dialog.show_error(message, title=title)

    def _preprocess_problem(self) -> str:
        """Block the model while the selected columns still contain missing values."""
        if problem := self.preprocess_step.problem:
            return problem
        if self.preprocessed_data is None:
            return "Apply preprocessing to treat the missing values before creating the model."
        return ""

    def _model_prerequisite(self) -> str:
        """Explain what is still missing before the model can be created."""
        if self.selection is None:
            return "Confirm the input and output columns before creating the model."
        if self.train_data is None:
            return "Confirm the split into training and test subsets before creating the model."
        if self.preprocessed_data is None:
            return "Treat the missing values of the selected columns before creating the model."
        return ""

    def _selected_columns(self) -> list[Hashable]:
        """Confirmed input columns followed by the output column."""
        if self.selection is None:
            return []
        inputs, output = self.selection
        return [*inputs, output]

    def _clear_selection(self) -> None:
        """Discard the confirmed columns and the split that depends on them."""
        self.selection = None
        self._clear_split()
        self.split_step.reset(None)

    def _clear_split(self) -> None:
        """Discard the confirmed subsets and everything derived from them."""
        self.train_data = self.test_data = self.preprocessed_data = None
        self.preprocess_step.load(None, None, [])
        self._clear_model()

    def _clear_model(self) -> None:
        """Discard the model, which no longer matches the data prepared for it."""
        self.model = None
        self.model_step.clear_model()
        self.predict_step.clear_model()
        self.fit_chart.clear()

    async def start_screen_on_load_model(self, event: UiEvent) -> None:
        """Choose a saved model to start with; the start screen stays when the dialog is cancelled or the load fails."""
        await self.show_saved_model()

    async def model_step_on_load_model(self, event: UiEvent) -> None:
        """Choose a saved model to replace the current dataset or model."""
        await self.show_saved_model()

    async def show_saved_model(self, path: str | Path | None = None) -> None:
        """Load a saved model off the UI thread and open it in the model step; keep the previous state if it fails.

        Ask before replacing unsaved work. If no path is supplied, open the picker after confirmation.
        Only a successful load replaces the current dataset or model.
        """
        path = await self._replacement_path(path, title="Open model", extensions=(MODEL_EXTENSION,), error_title=LOAD_ERROR_TITLE)
        if path is None:
            return
        try:
            async with self._busy("Loading model…"):
                saved = await asyncio.to_thread(import_model, path)
        except ModelImportError as error:
            self._show_error(str(error), title=LOAD_ERROR_TITLE)
            return
        self._discard_dataset()
        self.model = saved.model
        self.model_step.show_loaded(saved.model, saved.description, saved.path)
        self.predict_step.show_model(saved.model)
        # Setting the index skips the linear checks, which would still require the steps that prepare data.
        self.wizard.selected_index = self.wizard.steps.index(self.model_step)
        self._refresh()

    async def _replacement_path(
        self, path: str | Path | None, *, title: str, extensions: tuple[str, ...], error_title: str
    ) -> str | Path | None:
        """Confirm before opening a picker or using a supplied path; neither confirmation nor selection discards anything."""
        if self._busy_message or not await self._may_discard_model():
            return None
        if path is None:
            try:
                path = await self.choose_path(title=title, extensions=extensions)
            except (CapabilityError, OSError, ValueError) as error:
                self._show_error(str(error), title=error_title)
                return None
            except LifecycleError:
                return None
        return None if self._busy_message else path

    async def _may_discard_model(self) -> bool:
        """Ask before discarding a model with unsaved changes; return whether the current model may be discarded."""
        if not self.model_step.has_unsaved_changes:
            return True
        if self.model_step.saved_path is None:
            reason = "The current model has not been saved, so it will be lost if you continue."
        else:
            reason = "The description of the current model has changes that have not been saved. They will be lost if you continue."
        return await self.confirm_dialog.ask(reason, title="Discard unsaved changes?", confirm_text="Discard changes", cancel_text="Keep model")

    def _discard_dataset(self) -> None:
        """Forget the dataset and everything prepared from it, which a loaded model replaces."""
        self.dataset = None
        self._clear_selection()
        self.columns_step.load_columns([])
        self.dataset_step.path_text.text = ""
        self._dataset_name, self._dataset_caption, self._showing_processed = "", "Dataset preview", False
        self.preview_label.text = self._dataset_caption
        self.dataset_grid.load_dataframe(DataFrame())
        self.wizard.reset()

    async def start_screen_on_load_dataset(self, event: UiEvent) -> None:
        """Choose a dataset to create a new model; the start screen stays when the dialog is cancelled or the load fails."""
        await self.show_dataset()

    async def dataset_step_on_browse(self, event: UiEvent) -> None:
        """Choose a file, preserving the workflow when the dialog is cancelled or fails."""
        await self.show_dataset()

    async def show_dataset(self, path: str | Path | None = None) -> None:
        """Read and convert off the UI thread; retain the previous workflow, model or start screen if either stage fails.

        Ask before replacing unsaved work. If no path is supplied, open the picker after confirmation.
        Only a successful load replaces the current dataset or model.
        """
        path = await self._replacement_path(path, title="Open dataset", extensions=SUPPORTED_EXTENSIONS, error_title=OPEN_ERROR_TITLE)
        if path is None:
            return
        failure = None
        async with self._busy("Loading dataset…"):
            try:
                absolute_path, frame = await asyncio.to_thread(_read_dataset, path)
                await self.dataset_grid.load_dataframe_async(frame)
                self.columns_step.load_columns(frame.columns)
                self.dataset = frame
                self._clear_selection()
                self.dataset_step.path_text.text = absolute_path
                self._showing_processed = False
                self._dataset_name = Path(absolute_path).name
                self._dataset_caption = f"{self._dataset_name} · {len(frame):,} rows · {len(frame.columns):,} columns"
                self.preview_label.text = self._dataset_caption
                self.wizard.reset()
            except (DataImportError, OSError, TypeError, ValueError) as error:
                failure = str(error)
        # Shown once the busy state ends, because the start dialog is disabled while busy and cannot own a dialog then.
        if failure is not None:
            self._show_error(failure, title=OPEN_ERROR_TITLE)

    @asynccontextmanager
    async def _busy(self, message: str) -> AsyncIterator[None]:
        """Share activity feedback and cancellation cleanup for imports and confirmed splits."""
        self._busy_message = message
        self.loading_label.text = message
        self.loading_row.visible = True
        self._refresh()
        animation = asyncio.create_task(self.loading_spinner.animate())
        try:
            yield
        finally:
            try:
                animation.cancel()
                with suppress(asyncio.CancelledError):
                    await animation
            finally:
                self._busy_message = ""
                try:
                    self.loading_row.visible = False
                    self._refresh()
                except LifecycleError:
                    # Teardown may already have disposed the controls while cancelling a pending load.
                    pass


def _without_focus_ring(theme: Theme) -> Theme:
    """Return a copy of ``theme`` that draws no keyboard focus ring."""
    return replace(theme, tokens=replace(theme.tokens, focus=_HIDDEN_FOCUS))


def _read_dataset(path: str | Path) -> tuple[str, DataFrame]:
    """Resolve and read a dataset in a worker without accessing UI controls."""
    return str(Path(path).resolve()), get_reader(path).read()


def _train_model(train: DataFrame, test: DataFrame, inputs: list[Hashable], output: Hashable) -> tuple[RegressionModel, FitPlot | FitPlot3D]:
    """Create the model and its chart data in a worker without accessing UI controls."""
    model = create_model(train, test, inputs, output)
    return model, fit_plot(model, train, test)


def _suggested_name(model: RegressionModel) -> str:
    """Propose a file name based on the output column, keeping only characters every file system accepts."""
    stem = _UNSAFE_NAME.sub("_", f"{model.output}_model").strip(" .") or "model"
    return stem + MODEL_EXTENSION


def main() -> None:
    """Open the dataset window and wait until it closes."""
    ui = DatasetWindow()
    ui.theme = get_theme("modern_dark")
    ui.run_blocking()
