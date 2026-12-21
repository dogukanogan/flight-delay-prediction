# Flight Delay Prediction

A CENG 480 project that studies cancellation risk, departure delay probability, and expected delay minutes for U.S. domestic flights. The prediction cutoff is 60 minutes before scheduled departure.

## Getting started

Run from the repository root with Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m flight_delay_prediction check-config
python -m unittest discover -s tests -v
```

The configuration check reads the study cutoff and split dates from `configs/data/study.toml`. The [Kaggle ingestion guide](docs/KAGGLE_INGESTION.md) shows how to stage the raw archive as monthly Parquet files. The [Set A guide](docs/SET_A_SCHEDULE.md) shows how to build the schedule features, and the [labels guide](docs/SET_A_LABELS.md) shows how to build and load the matched labels, and the [baselines guide](docs/SET_A_BASELINES.md) shows how to train and evaluate the Set A baselines, and the [boosted models guide](docs/SET_A_BOOSTED.md) shows how to tune and compare CatBoost, LightGBM, and XGBoost, and the [weather guide](docs/SET_B_WEATHER.md) shows how to build the cutoff-safe weather features, and the [A versus B comparison](docs/FEATURE_SET_COMPARISON.md) shows what the weather adds, and [Set C](docs/SET_C_FEATURES.md) adds calendar, traffic, and rolling statistics. [Calibration and the freeze](docs/CALIBRATION_AND_FREEZE.md) fixes the models before 2023 is scored, and the [success criteria](docs/SUCCESS_CRITERIA.md) say how the result will be judged. Model training and the demo will be implemented under the paths below.

| Path | Purpose |
| --- | --- |
| `src/flight_delay_prediction/data/` and `features/` | Input data, dataset contracts, and cutoff-safe feature engineering |
| `src/flight_delay_prediction/models/` and `evaluation/` | Training, inference, scoring, and model comparison |
| `configs/data/` and `configs/models/` | Study settings and future experiment specifications |
| `tests/` | Automated checks and future synthetic fixtures |
| `notebooks/` | Exploratory analysis |
| `app/` | Historical flight demo |
| `reports/` | Results and figures selected for version control |
| `data/` and `artifacts/` | Local inputs and generated outputs, ignored by Git |

## Project plan

Read the [project overview](docs/PROJECT_OVERVIEW.md) for the current status, results, and who owns which issue. The personal plans are [Doğukan's tasks](docs/TASKS_DOGUKAN.md) and [Oğuz's tasks](docs/TASKS_OGUZ.md). Read the [unified project plan](docs/PROJECT_BLUEPRINT.md) for the current status, data and evaluation rules, remaining work, and completion criteria.
