# Crop Yield & Soil Analysis Forecasting

**Axlero DS/ML • Project 3 • Maize grain yield at day 90**

The program estimates the final **mean grain yield of a maize trial** in tonnes per hectare using soil tests and the first 90 days of weather. It uses real Genomes to Fields (G2F) observations from North America. All three input tables, a fitted model and an offline demo are included. The example profiles are hypothetical.

## See the result in one minute

1. Extract the ZIP first. Open **MaizeDemo.html** in Chrome, Edge or Firefox. The page needs no installation and makes no network requests for calculations.
2. The sample field should show **10.80 t/ha**. Select **Hot & dry** to see **8.07 t/ha**. The profiles differ in several inputs, so the difference cannot be attributed to heat alone.
3. Select **Show all factors** to see signed SHAP contributions. Edit a field, reset the current profile or use **Save result** to export JSON.
4. Read [the report](reports/MaizeReport.pdf). In the original ZIP, the private review folder also contains an oral presentation, Q&A, setup instructions and a work allocation draft. Git ignores that folder.

## Run from VS Code on Windows

Choose a short local folder, for example `C:\MaizeForecast`. Open the folder that contains `run.py`. Use **64-bit Python 3.12** for the pinned libraries and saved model. On Windows with the Python launcher installed, **RebuildWindows.bat** creates a virtual environment and runs the steps below. Internet is needed to install packages. The training data is already included.

PowerShell commands from the project root, with no activation required

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.modeling.predict examples/farm.json
.\.venv\Scripts\python.exe run.py
```

On Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.modeling.predict examples/farm.json
.venv/bin/python run.py
```

For interactive notebooks, select the virtual environment in the VS Code Jupyter extension. The included notebooks already have outputs. Load only trusted joblib files. The batch file is a Windows convenience wrapper. The full Python pipeline was tested on Linux using a fresh Python 3.12 environment.

## Run individual steps

Run the following commands with the virtual environment selected. Keep the repository root as the working directory. The full run regenerates model files, metrics, plots, notebooks, the demo and tests. The PDF report is a written analysis of this version. Update it if the data or method changes.

| Command | What it does |
| --- | --- |
| `python -m src.features` | Read raw extracts, audit the joins, calculate weather summaries and write the training CSV. |
| `python -m src.modeling.train` | Rebuild features, validate the models, log MLflow runs and save the selected pipeline. |
| `python -m src.analysis` | Create the yield, soil, test error and SHAP figures plus SHAP tables. |
| `python -m src.notebooks` | Execute both bundled notebooks in-process using IPython. |
| `python -m src.dashboard` | Embed the fitted trees, profile examples and image in one offline HTML file. |
| `python -m src.modeling.predict examples/hot.json` | Predict and return the explanation, warnings and checks for one field. |
| `python -m unittest discover -s tests -v` | Run ten tests after training. |

## Data and decisions

- [Data sources and units](data/README.md) describes the fixed extracts. To rebuild the raw files from their online source, run `python -m src.sources`. This optional step checks full-file SHA-256 hashes. Keep the bundled files for normal use.
- The plot table contains 173,960 rows. The project first calculates one arithmetic mean of measured plot yields per environment and year. It uses the modal planting date, with the earliest date breaking a tie. Matching uses the trial code and year. No yield or harvest field is passed to the model.
- The audit starts with 272 trial environments. Of these, 87 lack a matching soil report, 60 have a late report and one lacks a complete weather window. The remaining **124 trials** cover 2015–2023 and represent 80,541 nonmissing plot yields. A model row is a trial mean, never a plot.
- Day 1 is planting day. The pipeline aggregates days 1–90 inclusive and checks that harvest comes later. Soil results must be reported by the cutoff. Days 61–90 provide a late heat measure, not a measured flowering period. NASA POWER weather is retrospective and may be revised, so this is a historical simulation.
- All rows concern maize. Soil texture is one-hot encoded. Missing texture becomes an explicit category. Numeric medians are learned only from each training fold. The additional feature is total rain times mean temperature. Environment labels, dates, plot counts, yields and years are excluded as predictors.
- The fixed candidates are a 200-tree Random Forest and an 80-stage Gradient Boosting regressor. Each fold trains on earlier years and predicts the next year for 2019–2022. The selection rule uses the lowest pooled RMSE, breaking exact ties on MAPE. The selected pipeline is then fitted to 105 rows through 2022 and tested once on 19 environments from 2023. The saved pipeline excludes 2023.
- MAE and RMSE use t/ha. MAPE is the mean absolute percentage error and can be large for small measured yields. R² uses the evaluation set mean as its reference. Each environment has equal weight.

| Evaluation | Model | RMSE | MAE | MAPE | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| 2019–2022, pooled | Past mean | 2.715 | 2.251 | 30.69% | −0.432 |
| 2019–2022, pooled | Random Forest | 2.307 | 1.831 | 27.15% | −0.033 |
| 2019–2022, pooled | Gradient Boosting | 2.319 | 1.722 | 26.68% | −0.044 |
| 2023 test | Past mean | 2.523 | 2.071 | 19.98% | −0.222 |
| 2023 test | Random Forest | 2.321 | 1.876 | 17.52% | −0.034 |

**Interpretation.** On 2023 trials, the forest lowers RMSE by about 8% compared with using the past mean. Its R² is slightly negative. It misses several high yields and has weak predictive power. The results do not establish performance on new regions, individual farms, other crops or Indian growing conditions. Use this for research demonstrations only.

## What the results mean

TreeSHAP contributions start at the model baseline and sum to the prediction. The browser calculates path-dependent Shapley values directly from the shallow trees. It combines signed one-hot texture terms just as the Python code does. Organic matter has the largest average absolute contribution in 2023. Soil nitrogen and rainfall contributions cannot be read as treatment effects. Recommendations are checks on measurements and field records. There is no evidence for prescribing a fertilizer dose.

The MLflow client records three validation runs and two final runs per rebuild in a local `mlruns/` folder. The included `reports/mlflow_runs.csv` is the portable export. The environment-specific run store is ignored by Git. You can inspect the local run names and metrics after rebuilding with `python -m src.history`.

## Project files

| Location | Contents |
| --- | --- |
| `data/raw/`, `data/interim/`, `data/processed/` | Compressed source columns, full exclusion audit, merged cohort and training table |
| `src/dataset.py`, `src/features.py`, `src/modeling/` | Join rules, preprocessing, training, evaluation and prediction |
| `models/` | Fitted pipeline and a JSON summary of model settings and training ranges |
| `notebooks/` | Executed EDA and model explanation notebooks |
| `reports/` | Technical report, plots, validation, predictions and experiment exports |
| `dashboard/`, `examples/` | Rebuildable offline interface and three artificial input profiles |
| `review/` | Personal speaking notes, allocation draft and GitHub guidance in the original ZIP only |

## Attribution and review

G2F data DOI [10.25739/78mn-4394](https://doi.org/10.25739/78mn-4394). The weather series originate with the NASA Langley Research Center POWER Project. The dashboard uses [Maize field, Arlington](https://commons.wikimedia.org/wiki/File:Maize_field,_Arlington.jpg), CC0, resized for offline use.

This is an AI-assisted project package. Review, run and explain the work and disclose assistance under your internship rules. The package contains no claimed attendance, GitHub contribution history or mentor approval. A local rebuild, MLflow log or ZIP cannot establish the internship's required work days.
