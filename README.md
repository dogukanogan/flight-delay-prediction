# Flight Delay Prediction

A CENG 480 project that studies cancellation risk, departure delay probability, and expected delay minutes for U.S. domestic flights. The prediction cutoff is 60 minutes before scheduled departure.

## Reproduce a small run

Use CPython 3.14 (the CI version, and the one the models were frozen with), Git
and a POSIX shell. The exact runtime pins target 3.14, and the frozen models
load only with Python 3.14 and the pinned library versions. On macOS install the
OpenMP runtime with `brew install libomp` if needed.

```sh
git clone https://github.com/dogukanogan/flight-delay-prediction.git
cd flight-delay-prediction
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
python -m pip check
python -m flight_delay_prediction check-config
python -m unittest discover -s tests -p test_smoke.py -v
python -m unittest discover -s tests -v
```

Run from the repository root. Expect a 60-minute cutoff and `OK` from both
test commands. The smoke test creates a temporary 15-flight ZIP, stages it,
builds Set A and labels, fits all baseline tasks and checks saved predictions
against Brier scores and MAE. It uses five training flights and ten validation
flights (eight delay eligible). Outputs are removed automatically. No credentials
or external datasets are needed. The full suite also exercises synthetic weather,
rolling features, boosted training, comparisons and freezing.

The one-time 2023 run and its rehearsal are described in [holdout scoring](docs/HOLDOUT_SCORING.md).

Follow the [reproduction guide](docs/REPRODUCIBILITY.md) for source attribution,
checksums, real-data commands, validation tables, saved models, troubleshooting
and the current limits on reproducing figures and the demo.

## Historical replay

Follow the [Streamlit replay guide](docs/REPLAY.md) to prepare four synthetic
examples or connect trusted development bundles. Use the separate replay
environment because Streamlit requires a different PyArrow version.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/flight_delay_prediction/data/` and `features/` | Input data, dataset contracts, and cutoff-safe feature engineering |
| `src/flight_delay_prediction/models/` and `evaluation/` | Training, validation, model comparison and freezing |
| `configs/data/` and `configs/models/` | Study settings and future experiment specifications |
| `tests/` | Automated checks and synthetic fixtures |
| `notebooks/` | Exploratory analysis |
| `app/` | Streamlit historical replay dashboard and demo dependencies |
| `reports/` | Reserved for reports and figures (#15 and #17) |
| `data/` and `artifacts/` | Local inputs and generated outputs, ignored by Git |

## Project plan

Read the [project overview](docs/PROJECT_OVERVIEW.md) for the current status, results, and who owns which issue. The personal plans are [Doğukan's tasks](docs/TASKS_DOGUKAN.md) and [Oğuz's tasks](docs/TASKS_OGUZ.md). Read the [unified project plan](docs/PROJECT_BLUEPRINT.md) for the current status, data and evaluation rules, remaining work, and completion criteria.

## Validation figures

[Generate diagnostic plots and learning curves](docs/DIAGNOSTICS.md) from archived July–December 2022 predictions or reproduce a labeled synthetic demonstration.

[Native TreeSHAP global and local explanations](docs/EXPLAINABILITY.md) are available for saved model bundles.
