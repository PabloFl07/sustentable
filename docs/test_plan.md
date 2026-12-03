# Functional test plan

This plan checks, from the graphical interface and without looking at the code, that the application meets the acceptance criteria of its stories. The cases only check what those stories ask for. Internal failures of the implementation are detected with the conventional automated tests (unit and integration), not with this plan.

Related documents:

- `docs/test_plan_requirements.md`: requirements of each story, with their identifier (`R41-13`, for example).
- `docs/test_requirements.md`: quality rules for the automated tests.

## Contents

1. [Setup](#1-setup)
2. [Test data](#2-test-data)
3. [Parts of the window](#3-parts-of-the-window)
4. [Test cases](#4-test-cases)
5. [Requirements not covered by this plan](#5-requirements-not-covered-by-this-plan)
6. [Execution log](#6-execution-log)

---

## 1. Setup

1. Have `uv` installed and a copy of the repository on the `dev` branch.
2. Open a terminal in the root folder of the repository (the one that contains `pyproject.toml`).
3. Run `uv sync`.
4. Run `uv run pytest` and check that all tests pass. If any fails, the plan is not executed.
5. Run `uv run python scripts/create_test_data.py`. The script creates in `data/` the files that the error cases need (section 2.2) and prints one line for each file created. If it is run again, it creates them again.

The commands of the cases are typed in that terminal, from the root folder of the repository.

When the preconditions of a case say that the application is freshly opened, close it if it was already open and run `uv run sustentable` in the terminal. The application opens with the “How do you want to start?” dialog.

If a step cannot be followed without asking, the execution stops, this is noted in the log, and the case is rewritten before continuing.

---

## 2. Test data

### 2.1 Example datasets

These are the provided datasets, in their three formats. They are not kept in the repository.

| File | Format | Rows | Columns |
|---|---|---|---|
| `housing.csv` | CSV, comma-separated, UTF-8, with header | 20,640 | 10 |
| `housing.xlsx` | Excel, one sheet, with header | 20,640 | 10 |
| `housing.db` | SQLite, a single table | 20,640 | 10 |

The three files have the same columns, in this order:

| Column | Type | Missing values |
|---|---|---|
| `longitude` | numeric | 0 |
| `latitude` | numeric | 0 |
| `housing_median_age` | numeric | 0 |
| `total_rooms` | numeric | 0 |
| `total_bedrooms` | numeric | **207** |
| `population` | numeric | 0 |
| `households` | numeric | 0 |
| `median_income` | numeric | 0 |
| `median_house_value` | numeric | 0 |
| `ocean_proximity` | **text** | 0 |


### 2.2 Files for the error cases

They are not kept in the repository. The script `scripts/create_test_data.py` creates them (step 5 of the “Setup” section) from `housing.csv` and `housing.db`. They can be deleted once the plan is finished.

| File in `data/` | Content | Case |
|---|---|---|
| `notes.txt` | text `hello` | CP-04 |
| `tests ñandú/housing año.csv` | copy of `housing.csv` | CP-05, CP-43 |
| `empty.csv` | 0-byte file | CP-06 |
| `header_only.csv` | only the header `x,y` | CP-07 |
| `fake.csv` | copy of `housing.db` | CP-08 |
| `fake.xlsx` | copy of `housing.csv` | CP-08 |
| `no_tables.db` | SQLite database with no tables | CP-09 |
| `two_tables.db` | SQLite database with the empty tables `a` and `b` | CP-10 |
| `large.csv` | `housing.csv` repeated 20 times (412,800 rows) | CP-12 |
| `four_rows.csv` | columns `x` and `y`, 4 rows | CP-24 |
| `empty_column.csv` | 10 rows: `x` from 1 to 10, `y` twice `x`, `z` empty | CP-32 |
| `read_only/` | read-only folder (only on Linux and macOS) | CP-44 |
| `empty.onnx` | 0-byte file | CP-49 |
| `fake.onnx` | copy of `housing.csv` | CP-49 |
| `incomplete.onnx` | model saved without its metrics | CP-49 |

The cases use `median_income`, `housing_median_age`, `total_rooms`, `total_bedrooms` and `households` as input columns; `median_house_value` as the output column; and `ocean_proximity` as the non-numeric column.

---

## 3. Parts of the window

Running `uv run sustentable` opens the “Sustentable” window, with the “How do you want to start?” dialog on top. The dialog has two boxes: “Load model” and “Load dataset”.

The window has, from top to bottom:

- **Step bar:** five tabs: “Dataset”, “Split”, “Preprocess”, “Model” and “Predict”.
- **Step content:** the controls of the selected step.
  - **Dataset**: “Dataset path” field and “Browse” button.
  - **Split**: training and test percentages, test percentage slider, “Random seed” field and number of rows of each set.
  - **Preprocess**: on the left, the count of missing values. On the right, the “Strategy” drop-down, the “Constant value” field and the “Apply preprocessing” button.
  - **Model**: “Create model”, “Load model” and “Save model” buttons; “FORMULA” area; “METRICS” table with the rows “Determination (R²)” and “Mean squared error” and the columns “Training” and “Test”; “DESCRIPTION” text area.
  - **Predict**: “INPUTS” area with one field for each input, “Make prediction” button and “PREDICTION” area with the result.
- **Work area:** in the “Dataset” step, the lists “INPUTS (X)” (input columns) and “OUTPUT (Y)” (output column) on the left and the data table on the right. In the “Model” step, the fit chart takes the place of the table.
- **Window footer:** on the left, a text with the status or the hint for the next step. On the right, the “Back” button and the forward button, whose text changes with the step (“Confirm columns”, “Confirm split”, “Continue”…).

The file browsers are the operating system's own. Their buttons may be called “Open”, “Save” and “Cancel”, or their equivalents, depending on the system language.

---

## 4. Test cases

### 4.1 Data loading

#### CP-01. Load a CSV

**Story:** #14, #10
**Goal:** check that a CSV is loaded in full, with its path, its header and its columns in the selectors.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.

**Expected result:**

- The “Dataset path” field shows the absolute path of `housing.csv`, ending in `data/housing.csv` (or `data\housing.csv` on Windows).
- The table shows the 20,640 rows and the 10 columns.
- The table header shows the names of the 10 columns of section 2.1, in that order. The first row has `longitude` = `-122.23` and `latitude` = `37.88`.
- The “INPUTS (X)” and “OUTPUT (Y)” lists show the same 10 columns.

#### CP-02. Load an Excel file

**Story:** #14, #10
**Goal:** check that an `.xlsx` file is loaded with the same data as the CSV.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.xlsx` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.xlsx` and click “Open”.

**Expected result:** the table shows the 20,640 rows and the 10 columns. The header and the first row match those of CP-01.

#### CP-03. Load an SQLite database

**Story:** #14, #10
**Goal:** check that the only table of the database is detected and loaded without typing its name.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.db` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.db` and click “Open”.

**Expected result:** the table shows the 20,640 rows and the 10 columns, without the table name having been asked for. The header and the first row match those of CP-01.

#### CP-04. Browser filter and cancellation

**Story:** #14
**Goal:** check that the browser only shows the supported file types and that closing it without choosing a file changes nothing.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; file `notes.txt`, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. Click the “Browse” button.
4. In the file browser, go to the project's `data/` folder and observe which files appear.
5. Click “Cancel”.

**Expected result:**

- Step 4: `housing.csv`, `housing.xlsx` and `housing.db` appear, and `notes.txt` does not. The type filter accepts `.csv`, `.xlsx`, `.xls`, `.sqlite` and `.db`.
- Step 5: no message appears. The table still shows the data of `housing.csv` and the path does not change.

#### CP-05. Path with spaces, accents and ñ; load another file

**Story:** #14, #10
**Goal:** check that a file is loaded from a path with special characters and that a second file replaces the first one.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** copy of `housing.csv` named `housing año.csv`, in the folder `data/tests ñandú/`, created by the setup script (see section “Setup”); file `housing.db` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/tests ñandú/` folder, select `housing año.csv` and click “Open”.
3. Click the “Browse” button.
4. In the file browser, go to the project's `data/` folder, select `housing.db` and click “Open”.

**Expected result:**

- Step 2: the path shown ends in `tests ñandú/housing año.csv` and the table shows the 20,640 rows.
- Step 4: the path shown ends in `data/housing.db`, the table shows the data of `housing.db` and the column lists have no column selected.

#### CP-06. Empty file

**Story:** #14, #10
**Goal:** check that a 0-byte file gives a clear error and the previously loaded data is kept.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; 0-byte file `empty.csv`, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. Click the “Browse” button.
4. In the file browser, go to the project's `data/` folder, select `empty.csv` and click “Open”.
5. In the error message, click “OK”.

**Expected result:**

- Step 4: an error message appears saying that the file `empty.csv` contains no data, with no Python tracebacks.
- Step 5: the table still shows the data of `housing.csv` and the path still points to that file.

#### CP-07. CSV with only the header

**Story:** #14, #10
**Goal:** check that a CSV with a header and no rows gives an error.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `header_only.csv`, with the content `x,y`, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `header_only.csv` and click “Open”.

**Expected result:** an error message appears saying that the file contains no data. No dataset is loaded.

#### CP-08. File whose content does not match its extension

**Story:** #14, #10
**Goal:** check that a file whose content does not match its extension gives a clear error.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** `fake.csv` (copy of `housing.db`) and `fake.xlsx` (copy of `housing.csv`), created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `fake.csv` and click “Open”.
3. In the error message, click “OK”.
4. Click the “Browse” button.
5. In the file browser, go to the project's `data/` folder, select `fake.xlsx` and click “Open”.

**Expected result:**

- Step 2: a clear error message appears indicating that `fake.csv` is damaged or is not a valid CSV.
- Step 5: a clear error message appears indicating that `fake.xlsx` is damaged or is not a valid Excel file.
- In no case are Python tracebacks shown or a dataset loaded.

#### CP-09. SQLite database without tables

**Story:** #14, #10
**Goal:** check that a database without tables gives an error.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `no_tables.db`, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `no_tables.db` and click “Open”.

**Expected result:** an error message appears indicating that the file contains no table. No dataset is loaded.

#### CP-10. SQLite database with two tables

**Story:** #14, #10
**Goal:** check that a database with more than one table gives an error.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `two_tables.db`, with the empty tables `a` and `b`, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `two_tables.db` and click “Open”.

**Expected result:** an error message appears indicating that the file contains more than one table. No dataset is loaded.

#### CP-11. Scroll through the whole table

**Story:** #14, #37
**Goal:** check that the last row and the last column can be reached, and that scrolling is smooth with more than 20,000 rows.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. With the mouse over the table, turn the wheel down continuously for 5 seconds.
4. Drag the table's vertical scroll bar to the end.
5. Drag the table's horizontal scroll bar to the end.
6. While scrolling the table with the wheel, drag the window's title bar to move it.

**Expected result:**

- Step 3: the table scrolls without freezing.
- Step 4: the last row has `longitude` = `-121.24`, `latitude` = `39.37` and `ocean_proximity` = `INLAND`.
- Step 5: the `ocean_proximity` column is visible.
- Step 6: the window moves and the system does not mark it as “not responding”.

#### CP-12. Loading indicator with a large file

**Story:** #37
**Goal:** check that during a long load an indicator is visible, the window responds and no other operation can be started.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `large.csv`: `housing.csv` repeated 20 times (412,800 rows), created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `large.csv` and click “Open”.
3. Without waiting for the load to finish, observe the window.
4. Without waiting for the load to finish, try to click the “Browse” button.
5. Without waiting for the load to finish, drag the window's title bar to move it.

**Expected result:**

- Step 3: an indicator shows that the load is in progress.
- Step 4: the button is disabled and no browser opens.
- Step 5: the window moves and the system does not mark it as “not responding”.
- When finished, the table shows the 412,800 rows.

### 4.2 Column selection

#### CP-13. Input and output selectors

**Story:** #11
**Goal:** check that several inputs and only one output can be selected, and that the output cannot also be an input.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “INPUTS (X)” list, check `housing_median_age`.
5. In the “OUTPUT (Y)” list, check `median_house_value`.
6. In the “OUTPUT (Y)” list, check `median_income`.
7. In the “INPUTS (X)” list, try to check `median_income`.
8. In the “OUTPUT (Y)” list, check `median_house_value`.
9. In the “INPUTS (X)” list, uncheck `housing_median_age`.
10. In the “INPUTS (X)” list, check `median_income` and `latitude`.

**Expected result:**

- Step 4: both inputs are selected.
- Step 6: there is only one output selected, `median_income`.
- Step 7: `median_income` cannot be selected as an input while it is the output.
- Step 8: the output becomes `median_house_value`.
- Step 10: the selection changes without any error: inputs `median_income` and `latitude`, output `median_house_value`.

#### CP-14. Confirm without an input or without an output

**Story:** #11
**Goal:** check that an incomplete selection cannot be confirmed and that what is missing is indicated.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. Without selecting any column, try to click the “Confirm columns” button.
4. In the “INPUTS (X)” list, check `median_income`.
5. Try to click the “Confirm columns” button.
6. In the “INPUTS (X)” list, uncheck `median_income`.
7. In the “OUTPUT (Y)” list, check `median_house_value`.
8. Try to click the “Confirm columns” button.

**Expected result:**

- Step 3: the selection is not confirmed and a message appears indicating what is still to be chosen.
- Step 5: the selection is not confirmed and a message appears indicating that the output column is missing.
- Step 8: the selection is not confirmed and a message appears indicating that at least one input column is missing.

#### CP-15. Message when confirming the selection

**Story:** #11
**Goal:** check that confirming shows a success message with the chosen columns.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `median_income` and `housing_median_age`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income` and `housing_median_age`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.

**Expected result:** a success message appears naming the input columns `median_income` and `housing_median_age` and the output column `median_house_value`.

#### CP-16. Non-numeric column

**Story:** #11, #16 , #41
**Goal:** check that choosing a text column produces an error that names it, and that the application keeps working.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `ocean_proximity`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `ocean_proximity`.
5. Click the “Confirm columns” button.
6. If no error has appeared, click the “Confirm split” button.
7. If no error has appeared, click the “Continue” button.
8. If no error has appeared, click the “Create model” button.
9. Note in which step the error appeared.

**Expected result:** in step 5 an error message appears indicating that `ocean_proximity` is not numeric and cannot be used in a linear regression model. The message contains no Python tracebacks. The selection is not confirmed and can be changed.

### 4.3 Training and test split

#### CP-17. Default split

**Story:** #41
**Goal:** check that the split is only available after confirming the columns, its default values, the number of rows of each set and the confirmation message.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. Try to click the “Split” tab.
4. In the “INPUTS (X)” list, check `median_income`.
5. In the “OUTPUT (Y)” list, check `median_house_value`.
6. Click the “Confirm columns” button.
7. Observe the percentages and the “Random seed” field.
8. Click the “Confirm split” button.

**Expected result:**

- Step 3: the split cannot be performed.
- Step 7: the test percentage is 20 % and the training percentage 80 %. The seed has a default value (`42`).
- Step 8: a split confirmation message appears and the number of rows of each set is shown: 16,512 for training and 4,128 for test.

#### CP-18. Test percentage at the limits 0 and 100

**Story:** #41
**Goal:** check that the application rejects a test percentage of 0 or 100.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; test percentages `0` and `100`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click on the test percentage slider.
7. Press the “Home” key, to set the test to 0 %.
8. Try to click the “Confirm split” button.
9. Press the “End” key, to set the test to 100 %.
10. Try to click the “Confirm split” button.

**Expected result:**

- Step 8: an error message appears indicating that the percentage must be between 1 and 99. The split can not be performed.
- Step 10: the same error message appears. The split is not performed.

#### CP-19. Test percentage at the limits 1 and 99

**Story:** #41
**Goal:** check that the test percentages 1 and 99 are accepted and give the correct number of rows.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; test percentages `1` and `99`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click on the test percentage slider.
7. Press the “Home” key.
8. Press the right arrow once, to set the test to 1 %.
9. Click the “Confirm split” button.
10. Click the “Split” tab.
11. Click on the test percentage slider.
12. Press the “End” key.
13. Press the left arrow once, to set the test to 99 %.
14. Click the “Confirm split” button.

**Expected result:**

- Step 9: the split is performed, with 99 % training (20,433 rows) and 1 % test (207 rows).
- Step 14: the split is performed, with 1 % training (206 rows) and 99 % test (20,434 rows).

#### CP-20. Invalid seed

**Story:** #41
**Goal:** check that the application rejects a seed that is not an integer.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; seeds `1.5` and `abc`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. In the “Random seed” field, delete the current value and type `1.5`.
7. Press the “Enter” key.
8. Click the “Confirm split” button.
9. In the “Random seed” field, delete the current value and type `abc`.
10. Press the “Enter” key.
11. Click the “Confirm split” button.

**Expected result:** in steps 8 and 11 an error message appears indicating that the seed must be an integer, and the split is not performed.

#### CP-21. Reproducible split

**Story:** #41
**Goal:** check that the same dataset, percentage and seed always produce the same split, and that the percentage and the seed can be changed.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; test percentage `30`; seed `7`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click on the test percentage slider.
7. Press the right arrow until the test is 30 %.
8. In the “Random seed” field, delete the current value and type `7`.
9. Press the “Enter” key.
10. Click the “Confirm split” button.
11. Click the “Continue” button.
12. Click the “Create model” button.
13. In the “Model created” message, click “OK”.
14. Note the formula and the metrics.
15. Close the application window.
16. In the terminal, run `uv run sustentable`.
17. Repeat steps 1 to 14.

**Expected result:** both times, step 10 shows 14,448 training rows and 6,192 test rows, and step 14 shows the formula `median_house_value = 41992.9363 * median_income + 44112.0295` and the metrics R² `0.4747` in training and `0.4704` in test; MSE `6,984,089,065.3806` in training and `7,075,444,651.4935` in test.

#### CP-22. Repeating the split discards the preprocessing and the model

**Story:** #41, #26
**Goal:** check that repeating the split with another seed discards the previous preprocessing and model.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `0`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.
12. Click the “Split” tab.
13. In the “Random seed” field, delete the current value and type `0`.
14. Press the “Enter” key.
15. Click the “Confirm split” button.
16. Try to click the “Model” and “Predict” tabs.

**Expected result:**

- Step 15: the previous preprocessing has been discarded. The “Preprocess” step again reports missing values (158 in training and 49 in test) and asks to apply the preprocessing.
- Step 16: a model cannot be created nor predictions made until preprocessing again. The previous model is no longer shown.

#### CP-23. Changing the columns forces repeating the split

**Story:** #41, #26
**Goal:** check that changing the confirmed column selection discards the split.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `median_income` and, later, also `housing_median_age`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Dataset” tab.
11. In the “INPUTS (X)” list, also check `housing_median_age`.
12. Click the “Confirm columns” button.
13. Try to click the “Preprocess” and “Model” tabs.

**Expected result:**

- Step 12: the previous split has been discarded and the “Split” step asks to split again.
- Step 13: it is not possible to preprocess or create the model until splitting again. The previous model is no longer shown.

#### CP-24. Dataset with fewer than 5 rows

**Story:** #41
**Goal:** check that the application does not split a 4-row dataset.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `four_rows.csv`, with columns `x` and `y` and 4 rows, created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `four_rows.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `x`.
4. In the “OUTPUT (Y)” list, check `y`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.

**Expected result:** an error message appears explaining that the dataset has fewer than 5 rows. The split is not performed.

### 4.4 Preprocessing

#### CP-25. Columns without missing values

**Story:** #26
**Goal:** check that, without missing values, the application says so and it is possible to continue without preprocessing.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Observe the “Preprocess” step.
8. Click the “Continue” button.

**Expected result:**

- Step 7: the application indicates that there are no missing values in the selected columns.
- Step 8: the application moves to the “Model” step without any preprocessing having been applied.

#### CP-26. Count of missing values per column and set

**Story:** #26, #16
**Goal:** check the count of missing values per column and per set, and that the model cannot be created without handling them.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `0`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. In the “Random seed” field, delete the current value and type `0`.
7. Press the “Enter” key.
8. Click the “Confirm split” button.
9. Observe the “Preprocess” step.
10. Try to click the “Model” tab.

**Expected result:**

- Step 9: the number of missing values of each of the five selected columns is shown, split by set: `total_bedrooms` has 158 in training and 49 in test; the other four, 0 in both.
- Step 10: the model cannot be created.

#### CP-27. Delete rows with missing values

**Story:** #26
**Goal:** check that rows with missing values are deleted in both sets and that the result is reported.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `0`; strategy “Delete rows with missing values”.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. In the “Random seed” field, delete the current value and type `0`.
7. Press the “Enter” key.
8. Click the “Confirm split” button.
9. In the “Strategy” drop-down, choose “Delete rows with missing values”.
10. Click the “Apply preprocessing” button.
11. Click the “Continue” button.
12. Click the “Create model” button.
13. In the “Model created” message, click “OK”.

**Expected result:**

- Step 10: a success message appears indicating that 158 rows have been deleted in training and 49 in test.
- Step 13: the model is created. The formula is `median_house_value = -30.4307 * total_rooms + 134.1509 * total_bedrooms + 30.1817 * households + 49097.3297 * median_income + 10065.1101`, with R² `0.5129` in training and `0.4925` in test.

#### CP-28. Fill with the training mean

**Story:** #26
**Goal:** check that the gaps in test are filled with the mean computed only from the training set.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `42`; strategy “Fill with the column mean”.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Check that 0 missing values are reported in training and 207 in test.
8. In the “Strategy” drop-down, choose “Fill with the column mean”.
9. Click the “Apply preprocessing” button.
10. Click the “Continue” button.
11. Click the “Create model” button.
12. In the “Model created” message, click “OK”.

**Expected result:**

- Step 9: a success message appears indicating that 0 values have been filled in training and 207 in test.
- Step 12: in the “METRICS” table, the “Test” column shows R² `0.4837` and MSE `6,765,745,653.4400`. If it shows `6,765,736,338.3129`, the mean has been computed with the whole dataset and not only with the training set.

#### CP-29. Fill with the median

**Story:** #26
**Goal:** check that the median strategy fills the gaps with the training median.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `42`; strategy “Fill with the column median”.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Fill with the column median”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.

**Expected result:**

- Step 8: a success message appears indicating that 0 values have been filled in training and 207 in test.
- Step 11: in the “METRICS” table, the “Test” column shows R² `0.4830` and MSE `6,774,186,179.9901`.

#### CP-30. Fill with a constant value

**Story:** #26
**Goal:** check that the constant value field is only enabled with that strategy and that the typed value is used.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `42`; constant value `0`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Try to type in the “Constant value” field.
9. In the “Strategy” drop-down, choose “Fill with a constant value”.
10. In the “Constant value” field, type `0`.
11. Click the “Apply preprocessing” button.
12. Click the “Continue” button.
13. Click the “Create model” button.
14. In the “Model created” message, click “OK”.

**Expected result:**

- Step 8: the “Constant value” field is disabled.
- Step 9: the field becomes enabled.
- Step 11: a success message appears indicating that 0 values have been filled in training and 207 in test.
- Step 14: in the “METRICS” table, the “Test” column shows R² `0.4628` and MSE `7,039,232,477.6969`.

#### CP-31. Non-numeric constant value and retry

**Story:** #26
**Goal:** check that a non-numeric or empty constant value is rejected and that it can be corrected afterwards.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; seed `42`; constant values `abc`, empty and `2.5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Fill with a constant value”.
8. In the “Constant value” field, type `abc`.
9. Click the “Apply preprocessing” button.
10. Close the message that appears.
11. Clear the content of the “Constant value” field.
12. Click the “Apply preprocessing” button.
13. Close the message that appears.
14. In the “Constant value” field, type `2.5`.
15. Click the “Apply preprocessing” button.

**Expected result:**

- Step 9: an error message appears indicating that the constant value must be a number. The preprocessing is not applied: there are still 207 missing values in test.
- Step 12: an error message appears and the preprocessing is not applied.
- Step 15: a success message appears indicating that 0 values have been filled in training and 207 in test.

#### CP-32. Deleting rows would leave a set empty

**Story:** #26
**Goal:** check that rows are not deleted if the training or the test set would be left empty, and that another strategy can be chosen afterwards.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `empty_column.csv`, created by the setup script (see section “Setup”): 10 rows, column `x` with the values 1 to 10, column `y` with twice `x` and empty column `z`; constant value `0`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `empty_column.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `x` and `z`.
4. In the “OUTPUT (Y)” list, check `y`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Close the warning that appears.
10. In the “Strategy” drop-down, choose “Fill with a constant value”.
11. In the “Constant value” field, type `0`.
12. Click the “Apply preprocessing” button.

**Expected result:**

- Step 8: a warning appears indicating that deleting the rows would leave the training set empty. No row is deleted.
- Step 12: the preprocessing is applied and the message indicates that 8 values have been filled in training and 2 in test.

#### CP-33. The original file is not modified

**Story:** #26
**Goal:** check that the preprocessing does not change the data file on disk.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”.
**Steps:**

1. In the terminal, run `uv run python -c "import hashlib; print(hashlib.sha256(open('data/housing.csv','rb').read()).hexdigest())"` and note the result.
2. In the “How do you want to start?” dialog, click the “Load dataset” box.
3. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
4. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
5. In the “OUTPUT (Y)” list, check `median_house_value`.
6. Click the “Confirm columns” button.
7. Click the “Confirm split” button.
8. In the “Strategy” drop-down, choose “Delete rows with missing values”.
9. Click the “Apply preprocessing” button.
10. Close the application window.
11. Repeat the command of step 1.

**Expected result:** the commands of steps 1 and 11 show the same value.

### 4.5 Model creation

#### CP-34. Simple model: chart, formula and metrics

**Story:** #16
**Goal:** check the chart, the formula, the metrics and the success message when creating a model with a single input.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. Read the message that appears.
10. Click “OK”.
11. Observe the “Model” step and the chart.

**Expected result:**

- Step 9: a success message appears indicating that the model has been created.
- Step 11:
  - The formula is `median_house_value = 41933.8494 * median_income + 44459.7292`, with the column names and the values rounded to a fixed number of decimals.
  - The metrics clearly indicate which set each one belongs to: R² `0.4770` in training and `0.4589` in test; MSE `6,991,447,170.1828` in training and `7,091,157,771.7655` in test.
  - The chart is shown inside the window. It contains the training points and the test points, which are visually distinguishable, the fit line and a legend. The horizontal axis is named `median_income` and the vertical one `median_house_value`.

#### CP-35. Model with several inputs and a negative coefficient

**Story:** #16
**Goal:** check the actual versus predicted value chart and the format of negative coefficients.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.
12. Observe the “Model” step and the chart.

**Expected result:**

- The formula is `median_house_value = -31.3794 * total_rooms + 139.2164 * total_bedrooms + 30.9758 * households + 49239.4710 * median_income + 8557.7415`. `+ -` does not appear anywhere.
- The metrics are R² `0.5117` in training and `0.4971` in test; MSE `6,527,164,594.9129` in training and `6,609,145,225.3845` in test.
- The chart shows the actual value of the output against the predicted value, with the training and test points differentiated, the line where the actual and predicted values coincide and a legend. The axes indicate which is the actual value and which the predicted one.

#### CP-36. Model with two inputs

**Story:** #16
**Goal:** check the chart of a model with two inputs and the format of a negative intercept.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `median_income` and `housing_median_age`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income` and `housing_median_age`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Observe the “Model” step and the chart.

**Expected result:**

- The formula is `median_house_value = 43342.2840 * median_income + 1748.5735 * housing_median_age - 11029.7493`.
- The metrics are R² `0.5128` in training and `0.4941` in test; MSE `6,513,066,873.6164` in training and `6,629,874,283.0482` in test.
- The chart shows the actual value of the output against the predicted value, with the training and test points differentiated, the line where the actual and predicted values coincide and a legend. The axes indicate which is the actual value and which the predicted one.

#### CP-37. A new model replaces the previous one

**Story:** #16, #33, #22
**Goal:** check that creating another model updates the formula, the metrics, the chart and the prediction fields, and clears the description.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income` and, later, also `housing_median_age`; output column `median_house_value`; description `Previous model`; input value `3.5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. In the “DESCRIPTION” area, type `Previous model`.
11. Click the “Continue” button.
12. In the `median_income` field, type `3.5`.
13. Click the “Make prediction” button.
14. Click the “Dataset” tab.
15. In the “INPUTS (X)” list, also check `housing_median_age`.
16. Click the “Confirm columns” button.
17. Click the “Confirm split” button.
18. Click the “Continue” button.
19. Click the “Create model” button.
20. In the “Model created” message, click “OK”.
21. Click the “Continue” button.

**Expected result:**

- Step 20: the formula is `median_house_value = 43342.2840 * median_income + 1748.5735 * housing_median_age - 11029.7493` and the metrics are R² `0.5128` in training and `0.4941` in test; MSE `6,513,066,873.6164` in training and `6,629,874,283.0482` in test; the chart belongs to the new model.
- Step 21: there are two empty fields, labelled `median_income` and `housing_median_age`, and the result of the previous prediction is not shown.

#### CP-38. Order of the steps and “Create model” button

**Story:** #16, #37
**Goal:** check that the steps appear in order and that the model cannot be created without completing the previous ones.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`.
**Steps:**

1. Close the “How do you want to start?” dialog with its close button.
2. Click each tab of the step bar, from left to right.
3. Click the “Browse” button.
4. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
5. Click each tab of the step bar, from left to right.
6. In the “INPUTS (X)” list, check `median_income`.
7. In the “OUTPUT (Y)” list, check `median_house_value`.
8. Click the “Confirm columns” button.
9. Click each tab of the step bar, from left to right.

**Expected result:**

- Step 2: the steps appear in the order in which they must be done (“Dataset”, “Split”, “Preprocess”, “Model”, “Predict”), with labels that identify them. Only “Dataset” is available; the buttons of the other steps are disabled.
- Step 5: only “Dataset” is still available.
- Step 9: “Dataset” and “Split” are available; “Preprocess”, “Model” (including “Create model”) and “Predict” are still unavailable.

### 4.6 Description and saving

#### CP-39. Description area

**Story:** #21, #33
**Goal:** check that the description is optional, accepts several lines and is only available when there is a model.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; text `First line` and `Second line`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Before creating the model, try to type in the “DESCRIPTION” area.
9. Click the “Create model” button.
10. In the “Model created” message, click “OK”.
11. In the “DESCRIPTION” area, type `First line`.
12. Press the “Enter” key.
13. Type `Second line`.

**Expected result:**

- Step 8: the area is disabled or hidden.
- Step 10: the area can be used and indicates that the description is optional.
- Step 13: the area shows the text on two lines.

#### CP-40. Save with an empty description

**Story:** #21, #33
**Goal:** check the empty description warning, the extension that is added automatically and the message with the file path.
**Preconditions:** the application is freshly opened and no dataset is loaded. `data/no_description.onnx` does not exist.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; file name `no_description`, without extension.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Before creating the model, try to click the “Save model” button.
9. Click the “Create model” button.
10. In the “Model created” message, click “OK”.
11. Click the “Save model” button.
12. In the warning that appears, click “Save without description”.
13. In the file browser, observe the extension it proposes.
14. Go to the project's `data/` folder, type `no_description` as the file name and click “Save”.

**Expected result:**

- Step 8: the “Save model” button is disabled.
- Step 11: a warning appears saying that the description is empty, which allows saving anyway.
- Step 13: the browser proposes the `.onnx` extension.
- Step 14: a confirmation message appears with the full path of the file, ending in `data/no_description.onnx`. The file exists in `data/` with the extension added.

#### CP-41. Overwrite a saved model

**Story:** #21, #33
**Goal:** check that confirmation is asked before overwriting an existing file.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40. The application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; description `Overwritten`; file `no_description.onnx`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. In the “DESCRIPTION” area, type `Overwritten`.
11. Click the “Save model” button.
12. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Save”.
13. In the confirmation question, click “Cancel” or “No”.
14. Click the “Save model” button.
15. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Save”.
16. In the confirmation question, click “Replace” or “Yes”.
17. In the “Model saved” message, click “OK”.
18. Click the “Load model” button.
19. In the confirmation question, if it appears, click “Discard changes”.
20. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.

**Expected result:**

- Step 12: confirmation is asked before replacing the file.
- Step 13: the model is not saved and no confirmation message appears.
- Step 20: the description of the loaded model is `Overwritten`.

#### CP-42. Cancel saving

**Story:** #21, #33
**Goal:** check that closing the save browser without choosing a file saves nothing and shows no errors.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; description `Cancelled`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. In the “DESCRIPTION” area, type `Cancelled`.
11. Click the “Save model” button.
12. In the file browser, click “Cancel”.

**Expected result:** no message appears and no new file is created.

#### CP-43. Save to a path with spaces, accents and ñ

**Story:** #21
**Goal:** check that the model can be saved in a folder with special characters.
**Preconditions:** the folder `data/tests ñandú/` exists, created by the setup script. The application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; file name `model año`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Save model” button.
11. In the empty description warning, click “Save without description”.
12. In the file browser, go to the project's `data/tests ñandú/` folder, type `model año` as the file name and click “Save”.

**Expected result:** a confirmation message appears with a path ending in `tests ñandú/model año.onnx`, and the file exists with that name.

#### CP-44. Error when saving to a folder without permissions

**Story:** #21, #37
**Goal:** check that an error when saving gives a clear message, the application keeps working and saving can be retried.
**Preconditions:** Linux or macOS system. The folder `data/read_only/` is read-only: if this case has already been run, run `uv run python scripts/create_test_data.py` again. The application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; read-only folder `data/read_only/`, created by the setup script (see section “Setup”); file name `model`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Save model” button.
11. In the empty description warning, click “Save without description”.
12. In the file browser, go to the project's `data/read_only/` folder, type `model` as the file name and click “Save”.
13. In the error message, click “OK”.
14. Click the “Save model” button.
15. In the empty description warning, click “Save without description”.
16. In the file browser, go to the project's `data/` folder, type `model` as the file name and click “Save”.
17. In the terminal, run `chmod 755 data/read_only`.

**Expected result:**

- Step 12: a clear error message appears explaining that it was not possible to save in the `read_only` folder, with no Python tracebacks. The application keeps working.
- Step 16: the model is saved and the confirmation message appears.

### 4.7 Model loading

#### CP-45. Load a model at startup

**Story:** #24
**Goal:** check what the application shows after loading a model and which sections are hidden.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40 and not modified since. The application is freshly opened and no dataset or model is loaded.
**Test data:** file `no_description.onnx`, located in the project's `data/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load model” box.
2. In the file browser, go to the project's `data/` folder and observe which files appear.
3. Select `no_description.onnx` and click “Open”.
4. Observe the window.
5. Try to modify the formula and the metrics.

**Expected result:**

- Step 2: only `.onnx` files appear.
- Step 4:
  - A load confirmation message appears.
  - The input column `median_income` and the output column `median_house_value` are shown.
  - The formula is `median_house_value = 41933.8494 * median_income + 44459.7292`. The metrics appear differentiated by set: R² `0.4770` in training and `0.4589` in test; MSE `6,991,447,170.1828` in training and `7,091,157,771.7655` in test.
  - The description area is empty and can be edited.
  - The model can be saved (the “Save model” button is enabled) and predictions can be made (the “Predict” step is available).
  - The sections of the data table, the column selection, the split, the preprocessing and the chart are hidden.
- Step 5: the formula and the metrics cannot be modified.

#### CP-46. Modify the description of a loaded model and save it

**Story:** #24, #33
**Goal:** check that the modified description is saved and the rest of the model does not change.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40. The application is freshly opened and no dataset or model is loaded.
**Test data:** file `no_description.onnx`, located in the project's `data/` folder; description `Added description`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load model” box.
2. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.
3. Note the formula and the metrics.
4. In the “DESCRIPTION” area, delete any text there and type `Added description`.
5. Observe the state of the application.
6. Click the “Save model” button.
7. Observe the folder and the file name that the file browser proposes.
8. Click “Save”.
9. In the confirmation question, click “Replace” or “Yes”.
10. In the “Model saved” message, click “OK”.
11. Observe the state of the application.
12. Close the application window.
13. In the terminal, run `uv run sustentable`.
14. In the “How do you want to start?” dialog, click the “Load model” box.
15. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.

**Expected result:**

- Step 5: the application indicates that the model has unsaved changes.
- Step 7: the browser proposes the `data/` folder and the name `no_description.onnx`.
- Step 8: confirmation is asked before overwriting the file.
- Step 11: the application no longer indicates unsaved changes.
- Step 15: the description area shows `Added description`, and the formula and the metrics are the ones noted in step 3.

#### CP-47. Confirmation before discarding an unsaved model

**Story:** #24
**Goal:** check that confirmation is asked before replacing an unsaved model with a loaded one, and that it can be kept.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40. The application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; file `no_description.onnx`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Load model” button.
11. In the confirmation question, click “Keep model”.
12. Click the “Load model” button.
13. In the confirmation question, click “Discard changes”.
14. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.

**Expected result:**

- Step 10: the application asks for confirmation before replacing the model, because it has not been saved.
- Step 11: the created model remains, unchanged.
- Step 14: the model of `no_description.onnx` is loaded.

#### CP-48. Load a dataset after a loaded model

**Story:** #24
**Goal:** check that loading a dataset brings back the work sections with data and discards the loaded model, with confirmation if it has unsaved changes.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40. The application is freshly opened and no dataset or model is loaded.
**Test data:** file `no_description.onnx`, located in the project's `data/` folder; file `housing.csv` (see section “Test data”), located in the project's `data/` folder; description `Unsaved`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load model” box.
2. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.
3. In the “DESCRIPTION” area, type `Unsaved`.
4. Click the “Dataset” tab.
5. Click the “Browse” button.
6. In the confirmation question, click “Discard changes”.
7. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
8. Try to click the “Predict” tab.

**Expected result:**

- Step 6: the application asks for confirmation before discarding the model, because its description has unsaved changes.
- Step 7: the work sections with data are shown again, with the table of `housing.csv` and the column selection.
- Step 8: no prediction can be made, because the loaded model has been discarded.

#### CP-49. Invalid model file

**Story:** #24
**Goal:** check that an empty, other-format or incomplete model file gives a clear error and the previously loaded model is kept.
**Preconditions:** `data/no_description.onnx` exists, created in CP-40. The application is freshly opened and no dataset or model is loaded.
**Test data:** file `no_description.onnx`, located in the project's `data/` folder; `empty.onnx` (0 bytes), `fake.onnx` (copy of `housing.csv`) and `incomplete.onnx` (model saved without its metrics), created by the setup script (see section “Setup”).
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load model” box.
2. In the file browser, go to the project's `data/` folder, select `no_description.onnx` and click “Open”.
3. Click the “Load model” button.
4. In the file browser, go to the project's `data/` folder, select `empty.onnx` and click “Open”.
5. In the error message, click “OK”.
6. Click the “Load model” button.
7. In the file browser, go to the project's `data/` folder, select `fake.onnx` and click “Open”.
8. In the error message, click “OK”.
9. Click the “Load model” button.
10. In the file browser, go to the project's `data/` folder, select `incomplete.onnx` and click “Open”.
11. In the error message, click “OK”.

**Expected result:**

- Steps 4, 7 and 10: a clear error message appears indicating that the file cannot be loaded because it is empty, damaged, has another format or is missing information. The message contains no Python tracebacks.
- Steps 5, 8 and 11: the application keeps the model of `no_description.onnx` and another file can be loaded.

#### CP-50. Cancel loading and load from a path with ñ

**Story:** #24
**Goal:** check that closing the browser without choosing a file changes nothing and that a model is loaded from a path with special characters.
**Preconditions:** `data/tests ñandú/model año.onnx` exists, created in CP-43. The application is freshly opened and no dataset or model is loaded.
**Test data:** file `model año.onnx`, located in the project's `data/tests ñandú/` folder.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load model” box.
2. In the file browser, click “Cancel”.
3. In the “How do you want to start?” dialog, click the “Load model” box.
4. In the file browser, go to the project's `data/tests ñandú/` folder, select `model año.onnx` and click “Open”.

**Expected result:**

- Step 2: no message appears and the application stays in its previous state.
- Step 4: the model is loaded and its formula is `median_house_value = 41933.8494 * median_income + 44459.7292`.

### 4.8 Prediction

#### CP-51. Prediction not available without a model

**Story:** #22
**Goal:** check that it is not possible to predict while there is no model.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Without creating the model, try to click the “Predict” tab.

**Expected result:** the prediction section is disabled or hidden: the “Predict” step cannot be opened or, if it opens, no prediction can be made.

#### CP-52. Prediction with a created model

**Story:** #22
**Goal:** check the input fields, the comma as decimal separator and the format of the result.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”; values `2000`, `400`, `350` and `3,5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.
12. Click the “Continue” button.
13. Observe the fields of the “INPUTS” area.
14. Type `2000` in the `total_rooms` field.
15. Type `400` in the `total_bedrooms` field.
16. Type `350` in the `households` field.
17. Type `3,5` in the `median_income` field.
18. Click the “Make prediction” button.

**Expected result:**

- Step 13: there is one field for each input column, four in total, labelled `total_rooms`, `total_bedrooms`, `households` and `median_income`.
- Step 18: the result is `median_house_value = 184665.2590`, with the same decimals as the formula.

#### CP-53. Boundary values in the prediction

**Story:** #22
**Goal:** check the prediction with boundary values: zero, a negative value and a large value.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; input values `0`, `-1`, `15` and `3.5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Continue” button.
11. In the `median_income` field, type `0`.
12. Click the “Make prediction” button.
13. In the `median_income` field, replace the value with `-1`.
14. Click the “Make prediction” button.
15. In the `median_income` field, replace the value with `15`.
16. Click the “Make prediction” button.
17. In the `median_income` field, replace the value with `3.5`.
18. Click the “Make prediction” button.

**Expected result:**

- Step 12: `median_house_value = 44459.7292`.
- Step 14: `median_house_value = 2525.8798`.
- Step 16: `median_house_value = 673467.4701`.
- Step 18: `median_house_value = 191228.2020`.

#### CP-54. Missing values

**Story:** #22
**Goal:** check that the missing variables are indicated and that they can be completed afterwards.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”; values `2000`, `400`, `350` and `3,5`.
**Steps:
1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.
12. Click the “Continue” button.
13. Type `2000` in the `total_rooms` field.
14. Type `350` in the `households` field.
15. Click the “Make prediction” button.
16. Type `400` in the `total_bedrooms` field.
17. Type `3,5` in the `median_income` field.
18. Click the “Make prediction” button.

**Expected result:**

- Step 15: no result is shown and an error message appears indicating that the values of `total_bedrooms` and `median_income` are missing.
- Step 18: the result is `median_house_value = 184665.2590`.

#### CP-55. Non-numeric value

**Story:** #22
**Goal:** check that the variable with an invalid value is indicated and that it can be corrected afterwards.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; input values `abc`, `3.5.1` and `3,5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Continue” button.
11. In the `median_income` field, type `abc`.
12. Click the “Make prediction” button.
13. In the `median_income` field, replace the value with `3.5.1`.
14. Click the “Make prediction” button.
15. In the `median_income` field, replace the value with `3,5`.
16. Click the “Make prediction” button.

**Expected result:**

- Steps 12 and 14: no result is shown and an error message appears indicating that the value of `median_income` is not valid.
- Step 16: the result is `median_house_value = 191228.2020`.

#### CP-56. Same result with a created and a loaded model

**Story:** #22, #24
**Goal:** check that a model with several inputs predicts the same before saving it and after loading it, and that the fields are regenerated when loading it.
**Preconditions:** the application is freshly opened and no dataset is loaded. `data/model_m.onnx` does not exist.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”; file name `model_m`; values `2000`, `400`, `350` and `3,5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. In the “Strategy” drop-down, choose “Delete rows with missing values”.
8. Click the “Apply preprocessing” button.
9. Click the “Continue” button.
10. Click the “Create model” button.
11. In the “Model created” message, click “OK”.
12. Click the “Continue” button.
13. Type `2000` in the `total_rooms` field.
14. Type `400` in the `total_bedrooms` field.
15. Type `350` in the `households` field.
16. Type `3,5` in the `median_income` field.
17. Click the “Make prediction” button and note the result.
18. Click the “Model” tab.
19. Click the “Save model” button.
20. In the empty description warning, click “Save without description”.
21. In the file browser, go to the project's `data/` folder, type `model_m` as the file name and click “Save”.
22. In the “Model saved” message, click “OK”.
23. Click the “Load model” button.
24. In the file browser, go to the project's `data/` folder, select `model_m.onnx` and click “Open”.
25. Click the “Predict” tab and observe the fields.
26. Type `2000` in the `total_rooms` field.
27. Type `400` in the `total_bedrooms` field.
28. Type `350` in the `households` field.
29. Type `3,5` in the `median_income` field.
30. Click the “Make prediction” button.

**Expected result:**

- Step 17: the result is `median_house_value = 184665.2590`.
- Step 25: the fields have been regenerated empty and the result of the previous prediction is not shown.
- Step 30: the result is `median_house_value = 184665.2590`, the same as in step 17.

### 4.9 Interface and user experience

#### CP-57. Hint at startup

**Story:** #37, #24
**Goal:** check that at startup the application indicates how to begin: load a dataset or load a saved model.
**Preconditions:** the application is closed.
**Test data:** none.
**Steps:**

1. In the terminal, run `uv run sustentable`.
2. Read what the window shows.

**Expected result:** the application indicates that it is possible to start by loading a dataset to create a model or by loading a saved model, and offers both options.

#### CP-58. Application state at all times

**Story:** #37
**Goal:** check that the loaded file, whether there is a created or loaded model and whether it has unsaved changes are always visible.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; file name `status`; description `change`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Click the “Continue” button.
11. Click the “Model” tab.
12. Click the “Save model” button.
13. In the empty description warning, click “Save without description”.
14. In the file browser, go to the project's `data/` folder, type `status` as the file name and click “Save”.
15. In the “Model saved” message, click “OK”.
16. In the “DESCRIPTION” area, type `change`.

After each step, note what the window indicates about the loaded file and about the model.

**Expected result:** in every step the name of the loaded file (`housing.csv`) is visible without changing tabs and, from step 9 on, that there is a created model. After step 9 it indicates that the model is not saved; after step 15, that it is saved; after step 16, that it has unsaved changes.

#### CP-59. Consistent messages without tracebacks

**Story:** #37
**Goal:** check that all messages are shown in the same way, explain the problem and show no tracebacks.
**Preconditions:** cases CP-06 to CP-10, CP-14, CP-16, CP-18, CP-20, CP-24, CP-31, CP-32, CP-44, CP-49, CP-54 and CP-55 have been run, and their messages have been noted.
**Test data:** the notes from those cases.
**Steps:**

1. For each success, warning or error message of those cases, note where it appeared: pop-up window, window footer or next to the control.
2. For each error, note whether it says what failed and whether it says how to fix it.
3. For each message, note whether it contains `Traceback`, the name of a Python class followed by `Error`, or library file paths.

**Expected result:** all messages of the same type appear in the same way. All errors say what failed and, when possible, how to fix it. None contains tracebacks or technical library messages.

#### CP-60. Window size

**Story:** #37
**Goal:** check that the window can be resized and that everything is visible and usable on a 1366 × 768 screen.
**Preconditions:** screen with a 1366 × 768 resolution. The application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `total_rooms`, `total_bedrooms`, `households` and `median_income`; output column `median_house_value`; strategy “Delete rows with missing values”.
**Steps:**

1. Maximize the application window.
2. In the “How do you want to start?” dialog, click the “Load dataset” box.
3. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
4. In the “INPUTS (X)” list, check `total_rooms`, `total_bedrooms`, `households` and `median_income`.
5. In the “OUTPUT (Y)” list, check `median_house_value`.
6. Click the “Confirm columns” button.
7. Click the “Confirm split” button.
8. In the “Strategy” drop-down, choose “Delete rows with missing values”.
9. Click the “Apply preprocessing” button.
10. Click the “Continue” button.
11. Click the “Create model” button.
12. In the “Model created” message, click “OK”.
13. Click each tab of the step bar and check that all its controls are visible.
14. Restore the window size.
15. Shrink the window by dragging a corner to half the screen.
16. Click each tab of the step bar again.

**Expected result:**

- Step 13: in each tab all the controls described in section 3 are visible and usable, with no cut-off elements.
- Step 16: the elements rearrange without being cut off or overlapping.

### 4.10 Full flow

#### CP-61. Full flow: create, save, load and predict

**Story:** #14, #11, #41, #26, #16, #33, #21, #24, #22
**Goal:** check that a model created from a dataset is saved, loaded in a new session and predicts the same value.
**Preconditions:** the application is freshly opened and no dataset or model is loaded. `data/full_flow.onnx` does not exist.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input column `median_income`; output column `median_house_value`; description `Price by income`; file name `full_flow`; input value `3.5`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. In the “DESCRIPTION” area, type `Price by income`.
11. Click the “Save model” button.
12. In the file browser, go to the project's `data/` folder, type `full_flow` as the file name and click “Save”.
13. In the “Model saved” message, click “OK”.
14. Click the “Continue” button.
15. In the `median_income` field, type `3.5`.
16. Click the “Make prediction” button and note the result.
17. Close the application window.
18. In the terminal, run `uv run sustentable`.
19. In the “How do you want to start?” dialog, click the “Load model” box.
20. In the file browser, go to the project's `data/` folder, select `full_flow.onnx` and click “Open”.
21. Click the “Predict” tab.
22. In the `median_income` field, type `3.5`.
23. Click the “Make prediction” button.

**Expected result:**

- Step 9: the formula is `median_house_value = 41933.8494 * median_income + 44459.7292`.
- Step 13: the confirmation message shows the full path of the file, ending in `data/full_flow.onnx`.
- Step 16: the result is `median_house_value = 191228.2020`.
- Step 20: the same formula, the metrics (R² `0.4770` in training and `0.4589` in test; MSE `6,991,447,170.1828` in training and `7,091,157,771.7655` in test) and the description `Price by income` are shown.
- Step 23: the result is `median_house_value = 191228.2020`, the same as in step 16.

### 4.11 Features added by the team

These cases test features that no story asks for and that the team added. Story #29 requires also testing “any other feature added by the team”.

#### CP-62. Sort the table by a column

**Story:** none (feature added by the team)
**Goal:** check that clicking a column header sorts the table by it, first ascending and then descending.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; column `median_income`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. Click the header of the table's `median_income` column.
4. Click the header of the `median_income` column again.
5. Drag the table's vertical scroll bar to the end.

**Expected result:**

- Step 3: the first row has `median_income` = `0.4999` and the values of that column increase downwards.
- Step 4: the first row has `median_income` = `15.0001` and the values of that column decrease downwards.
- Step 5: the last row has `median_income` = `0.4999`. The table still has 20,640 rows and the loaded file does not change.

#### CP-63. 3D chart of a model with two inputs

**Story:** none (feature added by the team)
**Goal:** check that a model with two inputs is drawn as a 3D plane that can be rotated, panned and zoomed.
**Preconditions:** the application is freshly opened and no dataset is loaded.
**Test data:** file `housing.csv` (see section “Test data”), located in the project's `data/` folder; input columns `median_income` and `housing_median_age`; output column `median_house_value`.
**Steps:**

1. In the “How do you want to start?” dialog, click the “Load dataset” box.
2. In the file browser, go to the project's `data/` folder, select `housing.csv` and click “Open”.
3. In the “INPUTS (X)” list, check `median_income` and `housing_median_age`.
4. In the “OUTPUT (Y)” list, check `median_house_value`.
5. Click the “Confirm columns” button.
6. Click the “Confirm split” button.
7. Click the “Continue” button.
8. Click the “Create model” button.
9. In the “Model created” message, click “OK”.
10. Observe the chart.
11. With the mouse over the chart, hold down the left button and drag to the right.
12. Hold down the “Shift” key.
13. Without releasing “Shift”, drag the chart upwards with the left button.
14. Release the “Shift” key.
15. With the mouse over the chart, turn the wheel forward three notches.
16. Turn the wheel backward six notches.
17. Click the “Create model” button.
18. In the “Model created” message, click “OK”.

**Expected result:**

- Step 10:
  - The chart shows in 3D the training points and the test points, differentiated by colour and shape, and a regression plane.
  - The legend shows “Training”, “Test” and “Regression plane”.
  - The axes are named `median_income`, `housing_median_age` and `median_house_value`.
  - The hint “Drag to rotate · Shift-drag to pan · Scroll to zoom” is shown.
- Step 11: the chart rotates around the vertical axis while dragging.
- Step 13: the chart moves upwards without rotating.
- Step 15: the chart zooms in.
- Step 16: the chart zooms out. It stops shrinking when it reaches a minimum size and stays visible.
- Step 18: the chart returns to the initial view of step 10.

---

## 5. Requirements not covered by this plan

Some acceptance criteria of the stories cannot be checked from the interface, because they refer to the code and not to what the user sees: how it is organized, which functions it has and which tests it includes. Some errors that the interface does not let you trigger, such as choosing a file that does not exist, are also left out. All of them are checked with the conventional automated tests (`uv run pytest`).

---

## 6. Execution log

One table is copied for each execution of the plan. In **Status**, write `Pass` or `Fail`. If it is `Fail`, **Issue** describes what happened.

### Execution 1 · date: 2026-12-03 · version (`dev` commit): e728064

| Case | Run by | Date | Status | Issue |
|---|---|---|---|---|
| CP-01 | | | | |
| CP-02 | | | | |
| CP-03 | | | | |
| CP-04 | | | | |
| CP-05 | | | | |
| CP-06 | | | | |
| CP-07 | | | | |
| CP-08 | | | | |
| CP-09 | | | | |
| CP-10 | | | | |
| CP-11 | | | | |
| CP-12 | | | | |
| CP-13 | Adrian | 2026-12-03 | Pass | |
| CP-14 | Adrian | 2026-12-03 | Pass | |
| CP-15 | Adrian | 2026-12-03 | Pass | |
| CP-16 | Adrián | 2026-12-03 | Fail | The error message apears in step 8 instead of 5|
| CP-17 | Pablo F | 2026-12-03 | Pass | |
| CP-18 | Pablo F | 2026-12-03 | Pass | |
| CP-19 | Pablo F | 2026-12-03 | Pass | |
| CP-20 | Pablo F | 2026-12-03 | Fail | Accepts float values and rounds them to int |
| CP-21 | Pablo F | 2026-12-03 | Pass | |
| CP-22 | Pablo F | 2026-12-03 | Pass | |
| CP-23 | Pablo F | 2026-12-03 | Pass | |
| CP-24 | Pablo F | 2026-12-03 | Fail | Allows the split to be performed |
| CP-25 | Pablo S | 2026-12-03 | Pass | |
| CP-26 | Pablo S | 2026-12-03 | Pass | |
| CP-27 | Pablo S | 2026-12-03 | Pass | |
| CP-28 | Pablo S | 2026-12-03 | Pass | |
| CP-29 | Pablo S | 2026-12-03 | Pass | |
| CP-30 | Pablo S | 2026-12-03 | Pass | |
| CP-31 | Pablo S | 2026-12-03 | Pass | |
| CP-32 | Pablo S | 2026-12-03 | Pass | |
| CP-33 | Pablo S | 2026-12-03 | Pass | |
| CP-34 | Pablo F | 2026-12-03 | Pass | |
| CP-35 | Pablo F | 2026-12-03 | Pass | |
| CP-36 | Pablo F | 2026-12-03 | Pass | |
| CP-37 | Pablo F | 2026-12-03 | Pass | |
| CP-38 | Pablo F | 2026-12-03 | Pass | |
| CP-39 | Adrian | 2026-12-03 | Fail | Before creating model allows write in description area |
| CP-40 | Adrian | 2026-12-03 | Pass | |
| CP-41 | Adrian | 2026-12-03 | Pass | |
| CP-42 | Adrian | 2026-12-03 | Pass | |
| CP-43 | Adrian | 2026-12-03 | Pass | |
| CP-44 | Adrian | 2026-12-03 | Pass | |
| CP-45 | Pablo S | 2026-12-03 | Pass | |
| CP-46 | Pablo S | 2026-12-03 | Pass | |
| CP-47 | Pablo S | 2026-12-03 | Fail | The model picker opens before the discard prompt. |
| CP-48 | Pablo S | 2026-12-03 | Fail | The dataset picker opens before the discard prompt. |
| CP-49 | Pablo S | 2026-12-03 | Pass | |
| CP-50 | Pablo S | 2026-12-03 | Pass | |
| CP-51 | Adrian | 2026-12-03 | Pass | |
| CP-52 | Adrian | 2026-12-03 | Pass | |
| CP-53 | Adrian | 2026-12-03 | Pass | |
| CP-54 | | | | |
| CP-55 | | | | |
| CP-56 | | | | |
| CP-57 | Pablo F | 2026-12-03 | Pass | |
| CP-58 | Pablo F | 2026-12-03 | Fail | Doesnt show a message saying "not saved" |
| CP-59 | Pablo F | 2026-12-03 | Pass | |
| CP-60 | Pablo F | 2026-12-03 | Pass | |
| CP-61 | Adrian | 2026-12-03 | Pass | |
| CP-62 | | | | |
| CP-63 | | | | |
