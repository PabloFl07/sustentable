# Requirements for the functional test plan

Functional stories reviewed: #10, #11, #14, #16, #21, #22, #24, #26, #33, #37, #41.
Out of scope (research, training, CI or release): #12, #13, #20, #31, #32, #34, #35, #36, #64, #65, #66.

**Type** column:

- **GUI**: checked with a functional test case from the interface.
- **Unit**: checked with unit tests or by reviewing the code. Not part of the functional plan.
- **Doc**: documentation or process deliverable. Reviewed separately.

---

## #10 · Data import (module)

| ID | Requirement | Type |
|---|---|---|
| R10-01 | Imports CSV (`.csv`) | GUI |
| R10-02 | Imports Excel (`.xlsx`, `.xls`) | GUI |
| R10-03 | Imports SQLite (`.sqlite`, `.db`) | GUI |
| R10-04 | The format is determined by the extension | GUI |
| R10-05 | In CSV and Excel, the first row is the header | GUI |
| R10-06 | In SQLite, the only table is detected automatically | GUI |
| R10-07 | Numeric columns are imported as numbers, not as text | GUI (indirect: they can be chosen as input or output) |
| R10-08 | Works with absolute and relative paths, with spaces, accents and ñ | GUI (absolute paths) / Unit |
| R10-09 | Descriptive error if the file does not exist | Unit (a missing file cannot be chosen from the GUI) |
| R10-10 | Descriptive error if the extension is not supported | GUI |
| R10-11 | Descriptive error if the file is damaged or does not match its extension | GUI |
| R10-12 | Descriptive error if the file contains no data | GUI |
| R10-13 | Error if the SQLite database has no tables or more than one | GUI |
| R10-14 | The module shows no messages and does not print to the console; it does not import GUI libraries; it has docstrings | Unit |
| R10-15 | Unit tests per format and per error, with files in `tmp_path` | Unit |

## #14 · Reading datasets from the GUI

| ID | Requirement | Type |
|---|---|---|
| R14-01 | Visible button that opens a file browser | GUI |
| R14-02 | The file browser filters `.csv`, `.xlsx`, `.xls`, `.sqlite`, `.db` by default | GUI |
| R14-03 | Closing the file browser without choosing a file gives no error and keeps the state | GUI |
| R14-04 | After loading, the absolute path of the file is shown | GUI |
| R14-05 | The path is updated when another file is loaded | GUI |
| R14-06 | Works in any folder, with spaces, accents or ñ, regardless of the working directory | GUI |
| R14-07 | The table shows all the data, with the column names as header | GUI |
| R14-08 | The table scrolls horizontally and vertically | GUI |
| R14-09 | Loading another file replaces the data in the table | GUI |
| R14-10 | The loaded data is available to the following steps | GUI |
| R14-11 | Damaged, empty or unreadable file → clear error message | GUI |
| R14-12 | After a loading error, the application keeps working and keeps the previous data | GUI |
| R14-13 | The GUI uses the #10 module; separate code | Unit |

## #11 · Selecting input and output columns

| ID | Requirement | Type |
|---|---|---|
| R11-01 | After loading, there are two labelled selectors: inputs (multiple, the app performs multiple regression) and output (single) | GUI |
| R11-02 | The selectors show the dataset columns automatically | GUI |
| R11-03 | Loading another dataset updates the selectors and clears the previous selection | GUI |
| R11-04 | One or several inputs can be selected | GUI |
| R11-05 | Only one output can be selected | GUI |
| R11-06 | The output column cannot also be an input | GUI |
| R11-07 | The selection can be changed freely before confirming | GUI |
| R11-08 | Button to confirm the selection | GUI |
| R11-09 | On confirming, a success message with the inputs and the output | GUI |
| R11-10 | The confirmed selection is the one used in the following steps | GUI |
| R11-11 | Confirming without an input or without an output → error saying what is missing | GUI |
| R11-12 | Non-numeric column selected → error saying which columns cannot be used | GUI |
| R11-13 | Validation in an independent function with unit tests | Unit |

## #41 · Splitting into training and test

| ID | Requirement | Type |
|---|---|---|
| R41-01 | Split available after confirming the columns; 80 % / 20 % by default | GUI |
| R41-02 | The test percentage can be configured; the training percentage is computed as its complement | GUI |
| R41-03 | Seed with a default value, which can be changed | GUI |
| R41-04 | Same dataset, percentage and seed → same subsets | GUI (same rows and same metrics) |
| R41-05 | Button to split the data | GUI |
| R41-06 | The subsets are available for preprocessing and the model | GUI |
| R41-07 | The split is only available after confirming the columns | GUI |
| R41-08 | Preprocessing and model creation only after splitting | GUI |
| R41-09 | Repeating the split discards the previous preprocessing and model | GUI |
| R41-10 | Changing the columns or loading another dataset requires splitting again | GUI |
| R41-11 | After splitting, the number of rows of each subset is shown | GUI |
| R41-12 | After splitting, a confirmation message | GUI |
| R41-13 | Percentage outside 1–99 or not numeric → error, no split (limits: 0, 1, 99, 100) | GUI |
| R41-14 | Seed that is not an integer → error | GUI |
| R41-15 | Dataset with fewer than 5 rows, or an empty subset → explanatory error | GUI |
| R41-16 | Independent function with tests of sizes, disjoint rows and seed | Unit |

## #26 · Preprocessing missing values

| ID | Requirement | Type |
|---|---|---|
| R26-01 | After splitting, the missing values of the selected columns are detected | GUI |
| R26-02 | The number of missing values per column is reported, separately for training and test | GUI |
| R26-03 | Without missing values, the interface says so and the user can continue without preprocessing | GUI |
| R26-04 | Available strategies: delete rows, mean, median, constant value | GUI |
| R26-05 | The constant value field is only enabled with that option | GUI |
| R26-06 | The strategy is applied to training and test | GUI |
| R26-07 | Mean and median are computed with training only and used in both subsets | GUI (indirect) / Unit |
| R26-08 | Button to apply the preprocessing | GUI |
| R26-09 | Success message with the result per subset (rows deleted or values filled) | GUI |
| R26-10 | The original file on disk is not modified | GUI |
| R26-11 | Changing the columns or repeating the split requires preprocessing again | GUI |
| R26-12 | The model cannot be created while missing values remain | GUI |
| R26-13 | Non-numeric constant value → error, not applied | GUI |
| R26-14 | If deleting rows would leave a subset empty → warning, not applied | GUI (requires a file created in the case) |
| R26-15 | After an error, the options can be changed and applied again | GUI |
| R26-16 | Independent functions with tests per strategy | Unit |

## #16 · Model creation, chart, formula and metrics

| ID | Requirement | Type |
|---|---|---|
| R16-01 | Create model button enabled only with confirmed columns, a split done and no missing values | GUI |
| R16-02 | The model is fitted with training only | Unit |
| R16-03 | A new model replaces the previous one and updates the chart, formula and metrics | GUI |
| R16-04 | The model is available to save and to predict | GUI |
| R16-05 | Chart embedded in the window | GUI |
| R16-06 | One input: training points, test points and fitted line | GUI |
| R16-07 | Several inputs: actual against predicted, both subsets, with the line actual = predicted | GUI |
| R16-08 | Training and test are visually distinguishable; there is a legend | GUI |
| R16-09 | Labelled axes (column names, or "Actual value" / "Predicted value") | GUI |
| R16-10 | Formula `<output> = <coef_1> * <input_1> + ... + <intercept>` with column names | GUI |
| R16-11 | Coefficients rounded to a fixed number of decimals | GUI |
| R16-12 | Negative coefficients are shown as a subtraction (no `+ -`) | GUI |
| R16-13 | R² and MSE on training and test | GUI |
| R16-14 | It is clear which subset each metric belongs to | GUI |
| R16-15 | Success message when the model is created | GUI |
| R16-16 | Error when creating → explanatory message and the app keeps working | GUI (hard to cause; check whether there is a way) |
| R16-17 | Logic in an independent module with tests (including a negative coefficient) | Unit |

## #33 · Model description

| ID | Requirement | Type |
|---|---|---|
| R33-01 | Multi-line text area for the description | GUI |
| R33-02 | It is marked as optional | GUI |
| R33-03 | Available whenever there is a created or loaded model | GUI |
| R33-04 | Without a model, disabled or hidden | GUI |
| R33-05 | The description is part of the model information | GUI (saved and restored) / Unit |
| R33-06 | Every change to the text is reflected in the current model | GUI (indirect: save and load again) |
| R33-07 | Creating a new model clears the area | GUI |
| R33-08 | Unit tests of storage and of an empty description | Unit |

## #21 · Saving the model

| ID | Requirement | Type |
|---|---|---|
| R21-01 | Save button enabled only with a created or loaded model | GUI |
| R21-02 | Opens a dialog to choose the folder and name | GUI |
| R21-03 | The dialog proposes the extension and adds it if the user does not type it | GUI |
| R21-04 | If the file exists, asks for confirmation to overwrite it | GUI |
| R21-05 | Closing the dialog without choosing → nothing is saved, no error | GUI |
| R21-06 | Works in any folder, with spaces, accents or ñ | GUI |
| R21-07 | The file allows showing the model and predicting without the dataset (coefficients, formula, columns, metrics, description) | GUI (indirect: load it in a new session) |
| R21-08 | The file contains no data or charts | Unit |
| R21-09 | Empty description → warning before saving, without preventing it | GUI |
| R21-10 | After saving, a confirmation message with the path | GUI |
| R21-11 | Error when saving (e.g. folder without permissions) → clear message, can be retried | GUI |
| R21-12 | Independent function with unit tests | Unit |

## #24 · Loading a saved model

| ID | Requirement | Type |
|---|---|---|
| R24-01 | Load model option available from the start | GUI |
| R24-02 | The dialog filters by the model extension | GUI |
| R24-03 | Closing the dialog without choosing → no error, previous state | GUI |
| R24-04 | Works in any folder, with spaces, accents or ñ | GUI |
| R24-05 | If the current model has unsaved changes, asks for confirmation before replacing it | GUI |
| R24-06 | After loading, the formula, columns, metrics (training and test) and description are shown | GUI |
| R24-07 | If it was saved without a description, the area is empty | GUI |
| R24-08 | The table, column selection, split, preprocessing and chart are hidden | GUI |
| R24-09 | Still available: editing the description, saving and predicting | GUI |
| R24-10 | Loading a dataset shows the data sections again and discards the loaded model (confirming if there are changes) | GUI |
| R24-11 | Only the description can be edited; formula, columns and metrics are read-only | GUI |
| R24-12 | Editing the description marks the model as having unsaved changes | GUI |
| R24-13 | Saving keeps the rest of the information and the new description | GUI (save and load again) |
| R24-14 | When saving a loaded model, the dialog proposes its folder and name; keeping it asks for confirmation | GUI |
| R24-15 | After saving, it no longer has unsaved changes | GUI |
| R24-16 | Confirmation message after loading | GUI |
| R24-17 | Damaged, wrong-format or incomplete file → clear error and the state is kept | GUI |
| R24-18 | After an error, another file can be loaded | GUI |
| R24-19 | Independent function with tests (round trip, edited description, invalid file) | Unit |

## #22 · Predictions

| ID | Requirement | Type |
|---|---|---|
| R22-01 | Prediction is enabled with a created or loaded model | GUI |
| R22-02 | Without a model, disabled or hidden | GUI |
| R22-03 | One field per input, labelled with its name | GUI |
| R22-04 | With another model, the fields are regenerated and the previous result is cleared | GUI |
| R22-05 | Both decimal point and decimal comma are accepted (`3.5`, `3,5`) | GUI |
| R22-06 | Button to make the prediction | GUI |
| R22-07 | Same model and values → same result, whether created or loaded | GUI |
| R22-08 | Result in the format `<output> = <value>` | GUI |
| R22-09 | Rounded to the same decimals as the formula | GUI |
| R22-10 | Missing values → error saying which variables are missing | GUI |
| R22-11 | Non-numeric value → error saying which variable | GUI |
| R22-12 | After an error, the values can be corrected and the prediction retried | GUI |
| R22-13 | Independent function with a test against a hand calculation | Unit |

## #37 · Interface and user experience

| ID | Requirement | Type |
|---|---|---|
| R37-01 | The steps appear in order and with labels that identify them | GUI |
| R37-02 | Buttons of steps that are not available are disabled | GUI |
| R37-03 | The state is always shown: file loaded, model created or loaded, unsaved changes | GUI |
| R37-04 | At startup, the app says how to begin (load a dataset or load a model) | GUI |
| R37-05 | All messages are shown in the same way | GUI (cross-cutting) |
| R37-06 | Errors explain what failed and, if possible, how to fix it | GUI (cross-cutting) |
| R37-07 | Errors do not show Python tracebacks or technical messages | GUI (cross-cutting) |
| R37-08 | Indicator of an operation in progress when loading large files | GUI |
| R37-09 | The window responds during loading | GUI |
| R37-10 | During the operation, incompatible buttons are disabled | GUI |
| R37-11 | Smooth table with more than 20,000 rows (`housing`); access to every row | GUI |
| R37-12 | The technique used (pagination, virtual scrolling or progressive loading) is documented in `docs/` | Doc |
| R37-13 | The window can be resized without cut-off or overlapping elements | GUI |
| R37-14 | Everything visible and usable at 1366 x 768 | GUI |
| R37-15 | Usability test with someone outside the team following the `README.md`, documented in `docs/` | Doc |
