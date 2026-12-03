[![Python 3.14](https://img.shields.io/badge/python-3.14-orange.svg)](https://www.python.org/downloads/)

# SUSTENTABLE

This project is a Python application that allows you to create, visualize, and predict linear regression models (simple and multiple) from data stored in CSV files, Excel spreadsheets, and SQLite databases. The application includes a graphical user interface (GUI) for ease of use, as well as features to save, load, and utilize trained models.

---

### Prerequisites
- Python 3.14 or higher
- uv 0.13 or higher

### Steps to run the application
1. Clone the repository:
   ```bash
   git clone https://github.com/PabloFl07/sustentable.git
   ```
2. Navigate to the project directory:
   ```bash
   cd sustentable
   ```
3. Install dependencies:
   ```bash
   uv sync
   ```

---

### Key Features

1. **Train Model**
   - Select dependent/independent variables.
   - Choose between simple or multiple regression.
   - Visualize results (R² score, coefficients, graphs...).

2. **Save/Load Model**
   - Save models in `pickle` or `joblib` format.
   - Load previously saved models for quick predictions.

3. **Make Predictions**
   - Input new values and get predictions from the model.

---

## USage Guide

1. **Select the task you will do.**
![](docs/resources/dataset_loader/ini.png)
***Load model*** will show you the file manager to choose an apropiate model, after that will lead you to the model interface to see it's information and then you will be able to make predictions with it.
***Load dataset*** will show you the file manager to choose an dataset in the handled file formats.

2. **Choose the input an output values**
![](docs/resources/dataset_loader/load_dataset.png)
Choose the input values on it's column and the output value on the other column. The app will detect automateticatly if you will train a simple regresion or a multiple regresion model.

<div style="display: flex; gap: 10px; align-items: center;">
  <img src="docs/resources/dataset_loader/multiple_regression(dataload).png" width="300">
  <img src="docs/resources/dataset_loader/simple_regresion(dataload).png" width="300">
</div>

3. **Chose training and test data**
![](docs/resources/dataset_loader/split.png)
Once you have selected the model values, you will be lead to the split step where you input the percentaje dedicated to train and to test in the slidevar. The data for each part is selected psudorandomly with an seed, so if you want to recreate it you only have to put the correct seed.
4. **Preprocess data**
![](docs/resources/dataset_loader/preprocess.png)
If the dataset contains invalid values shuch as text, NaN, etc. You will have to choose a method to replace them. For this you select one option of the Strategies given, note that to add a constant value you have to select the correct strategy, otherwise you won't be able to input a value on the text box.
![](docs/resources/dataset_loader/preprocess_popup.png)
When you have selected and applied the strategy you will see information of the changes made at the left bottom of the page.
![](docs/resources/dataset_loader/preprocess_inform.png)
5.**Model step**
![](docs/resources/dataset_loader/create%20model.png)
Here you have the option of create a model or load it. If you load an apropieated formated model (in onnx extension), you will be able to continue to the prediction step.  
When you create the model, the training process will start and after finish, there will be apear an graphic with training values and the button ***save model*** will active
![](docs/resources/dataset_loader/model_created.png)
If you want, you could add a ddescription to the model wich will be shown in the sam text box where you wrote it when someone load the model.
![](docs/resources/dataset_loader/description_model.png)
When you press the button ***save model***, if you haven't enter an description in the description box, it will show  popup to confirm the save without description
![](docs/resources/dataset_loader/save_model_popup.png)
in the other case it will open a file manager window to select the directory where you want to save the model.
After save the model a popup will be launched shown the directory where it have been saved.
![](docs/resources/dataset_loader/model_saved_popup.png)
6. **Predcition step**
![](docs/resources/dataset_loader/predict.png)
At the end, when you have the model, In the prediciton step you introduce the input values and get the prediction clicking on the button **Make prediciton**
---
## Code Style Guidelines
- We follow **PEP8** style guidelines for Python.
- Variable and function names in `snake_case`.
- Comments and documentation using docstrings.

---

## Repository Structure
```
regression-app/
│
├── src/
│   └── sustentable/
│       ├── __init__.py               # Entry point: main()
│       ├── dataset/                  # Data loading, no GUI dependencies
│       │   ├── readers.py            # File checks and readers (CSV, Excel, SQLite)
│       │   └── exceptions.py         # Data import errors
│       └── gui/                      # Pysual windows and dialogs
│           ├── dataset_window.py     # Window that loads and shows a dataset
│           ├── error_dialog.py       # Modal error messages
│           └── controls/             # Reusable Pysual controls
│               ├── panda_grid.py     # DataFrame grid
│               └── loading_spinner.py
├── tests/                # Unit and integration tests, mirroring src/sustentable/
│   ├── conftest.py       # Example data files shared by all tests
│   ├── dataset/
│   └── gui/
├── docs/                 # Module documentation
├── prototipos/           # Proofs of concept
├── AGENTS.md             # Rules for coding agents
├── CONTRIBUTING.md       # Contributing guide
└── README.md             # This file
```

---

## Contribution & Collaboration

To contribute in this project, please read first the [contribution guide](CONTRIBUTING.md). If you use a coding agent, it must follow [AGENTS.md](AGENTS.md).

---

*This project was developed using Scrum with an Agile approach.*
