# Set A Baselines

`train-baselines` fits the constant and linear baselines from the [baseline and evaluation protocol](BASELINE_EVALUATION_PROTOCOL.md) on the training split and scores the 2022 validation split. It reads only `train` and `validation`, so the 2023 holdout stays untouched. The run manifest records `holdout_used: false`.

## Run

Build the [features](SET_A_SCHEDULE.md) and [labels](SET_A_LABELS.md) first. Use a new output directory for each run.

```sh
python -m flight_delay_prediction train-baselines \
  --features data/processed/set-a-v1 \
  --labels data/processed/set-a-v2-labels \
  --output artifacts/baselines-set-a-v1
```

| Output | Contents |
| --- | --- |
| `metrics.json` | Run manifest: commit, library versions, label manifest and source archive checksums, model settings, omitted features, and validation metrics by task and model |
| `validation_predictions_<task>.parquet` | `flight_id`, the observed target, and one prediction column per model for each eligible validation flight |

## Models

| Task | Baselines |
| --- | --- |
| `cancellation` | Training prevalence, training majority class (ties go to class 0), and L2 logistic regression with C = 1 |
| `delay_15` | The same three, fitted on delay-eligible rows |
| `delay_minutes` | Training median and ordinary least squares with predictions clipped at zero, fitted on the nonnegative delay target |

Inputs are the six allowlisted Set A columns. Carrier, origin, destination, and HHMM are one-hot encoded with unseen categories ignored. The two numeric columns use training-median imputation and scaling. A numeric column with no finite training value is omitted and listed in the manifest. Hard-decision metrics use a 0.5 threshold, which is a placeholder until thresholds are chosen on the October–December 2022 window.

## Validation results (Kaggle v7, Set A)

Fit on 2019–2021, scored on all of 2022. These are the full-year validation numbers, not the later calibration windows.

| Task | Eligible | Prevalence | Model | AP | ROC-AUC | Brier |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Cancellation | 687,860 | 2.68% | Prevalence | 0.027 | 0.500 | 0.0261 |
| | | | Logistic regression | 0.037 | 0.605 | 0.0260 |
| Delay ≥ 15 min | 669,412 | 21.31% | Prevalence | 0.213 | 0.500 | 0.1707 |
| | | | Logistic regression | 0.338 | 0.661 | 0.1617 |

| Delay minutes | Eligible | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Training median (0 min) | 669,412 | 15.36 | 53.05 | -0.092 |
| OLS, clipped at zero | 669,412 | 19.38 | 50.59 | 0.008 |

Schedule-only features carry a modest signal for the delay classifier and almost none for cancellation. OLS has a lower RMSE but a higher MAE than the median because delay is heavily right-skewed, so MAE is the primary regression metric and the median is the reference to beat. The boosted models and the B and C feature sets need to improve on these numbers.
