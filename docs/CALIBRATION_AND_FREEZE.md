# Calibration, Thresholds, and the Experiment Freeze

This step turns the tuned models into one frozen set of models, calibrators, and thresholds, and records them in [`frozen/freeze_manifest.json`](../frozen/freeze_manifest.json). The 2023 holdout is not read. Nothing in 2023 may be scored until the manifest has both sign-offs (see below).

## What was frozen

| Item | Choice |
| --- | --- |
| Feature set | C: Set A plus [weather](SET_B_WEATHER.md) (report lag 0) plus [Set C](SET_C_FEATURES.md) |
| Training rows | 2019-01-01 through 2021-12-31 only. 2022 is never used for fitting, so the 2022 scores below stay out of sample. |
| Cancellation | CatBoost, from the Set C run |
| Delay of 15 minutes or more | CatBoost, from the Set C run |
| Delay minutes | LightGBM with an **absolute-error** objective |
| Seed | 42, for sampling, model initialization, and Optuna |
| Hyperparameters | The best Optuna trial of each family, stored per task in the manifest |

**How the family was chosen.** For each task the family with the best January–June 2022 selection score, across the squared-error and absolute-error runs. Selection uses that window only, so the later windows stay clean for calibration and thresholds.

**Why an absolute-error objective for minutes.** The squared-error regressors had a worse MAE than predicting the training median (19 against 15 minutes). Training on absolute error targets the median and fixes that: on July–December 2022 the three families score 14.46, 14.48, and 14.78 minutes against 15.05 for the median.

## Windows

| Window | Dates | Use |
| --- | --- | --- |
| Selection | 2022-01-01 to 2022-06-30 | Choose hyperparameters and family |
| Calibration | 2022-07-01 to 2022-09-30 | Fit the sigmoid calibrator |
| Threshold | 2022-10-01 to 2022-12-31 | Choose raw or calibrated scores by Brier score, and the F1 threshold |

Positive and negative counts per window (eligible flights):

| Task | Selection | Calibration | Threshold |
| --- | --- | --- | --- |
| Cancellation | 10,903 / 327,366 | 3,342 / 174,593 | 4,203 / 167,453 |
| Delay ≥ 15 min | 71,191 / 256,175 | 37,201 / 137,392 | 34,291 / 133,162 |

Each cell is positives over negatives. A class needs at least 50 examples in the calibration window; otherwise raw scores are kept and the manifest says so. Both classes are well above that here.

## Rules

- **Calibration.** A sigmoid (Platt) fit on the log-odds of the raw score, on the calibration window.
- **Raw or calibrated.** Whichever has the lower Brier score on the threshold window.
- **Threshold.** The highest F1 on the threshold window; a tie goes to the higher threshold; 0.5 if a class is missing. A cut never splits flights with identical scores.

## Result

| Task | Scores used | Brier on threshold window (raw, calibrated) | Threshold |
| --- | --- | --- | --- |
| Cancellation | calibrated | 0.016715, 0.016704 | 0.3147 |
| Delay ≥ 15 min | calibrated | 0.140852, 0.140693 | 0.2232 |

CatBoost was already well calibrated, so the sigmoid changes the Brier score only in the fourth decimal place. It was kept because the rule says the lower score wins.

Metrics of the frozen models at the chosen threshold (the "0.5" columns show the default threshold for comparison):

| Task and window | AP | ROC AUC | Precision | Recall | F1 | F1 at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cancellation, Jan–Jun | 0.322 | 0.861 | 0.488 | 0.246 | 0.327 | 0.248 |
| Cancellation, Jul–Sep | 0.240 | 0.840 | 0.564 | 0.145 | 0.230 | 0.150 |
| Cancellation, Oct–Dec (threshold chosen here) | 0.456 | 0.931 | 0.504 | 0.519 | 0.511 | 0.409 |
| Delay ≥ 15 min, Jan–Jun | 0.462 | 0.728 | 0.383 | 0.607 | 0.470 | 0.275 |
| Delay ≥ 15 min, Jul–Sep | 0.467 | 0.734 | 0.383 | 0.612 | 0.471 | 0.298 |
| Delay ≥ 15 min, Oct–Dec (threshold chosen here) | 0.454 | 0.734 | 0.380 | 0.587 | 0.462 | 0.257 |

| Delay minutes window | Model MAE | Train median MAE | Model RMSE |
| --- | ---: | ---: | ---: |
| Jan–Jun | 15.10 | 15.68 | 52.21 |
| Jul–Sep | 14.68 | 15.31 | 51.36 |
| Oct–Dec | 14.24 | 14.78 | 51.58 |

How to read this:

- **The Oct–Dec F1 is optimistic**, because the threshold was tuned on it. The other two windows are the fair estimate of what the threshold gives on new flights.
- **The delay F1 is stable** at about 0.47 in every window.
- **The cancellation F1 swings from 0.23 to 0.51.** Cancellations are rare and cluster in disruption weeks; December 2022 had one of the worst, which lifts the Oct–Dec numbers. The threshold of 0.31 was chosen on that window, so a calmer period will have lower recall.
- **The default threshold of 0.5 is clearly worse** for both tasks, which is why a tuned threshold is part of the freeze.

## Run

Build [Set C](SET_C_FEATURES.md) and train the runs first, then:

```sh
python -m flight_delay_prediction train-boosted \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 --set-c-features data/processed/set-c-v1 \
  --baselines artifacts/baselines-set-a-v1 --output artifacts/boosted-set-c-v1-abs \
  --trials 12 --tune-rows 300000 --seed 42 --tasks delay_minutes --regression-objective absolute
```

```sh
python -m flight_delay_prediction freeze-experiment \
  --runs artifacts/boosted-set-c-v1 artifacts/boosted-set-c-v1-abs \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 --set-c-features data/processed/set-c-v1 \
  --output artifacts/frozen-v1
```

The command refuses to run with uncommitted changes, so the manifest names the exact commit. It refits each chosen model on the 2019–2021 rows and checks that its 2022 predictions match the tuning run (the largest difference was 0).

| Output | Contents |
| --- | --- |
| `freeze_manifest.json` | Commit, dataset versions and checksums, allowlist, preprocessing, hyperparameters, seed, calibration, thresholds, counts, metrics, and slice definitions |
| `models/<task>.joblib` | The fitted encoder and model for each task, plus the feature set and extra column names |
| `scores_2022_<task>.parquet` | Raw and calibrated scores and the decision for every 2022 flight |

Model files (about 8 MB) and scores are not in Git. The manifest copy in `frozen/` is. A rerun reproduces the same predictions, but CatBoost model files can differ in bytes, so the `model_sha256` values identify a file, not a result.

## Ablation models (Set A and Set B)

The comparison of feature sets on 2023 needs frozen models for Set A and Set B too, so they were frozen the same way: same training rows, seed, and rules, each with the best family per task from its own 2022 tuning run, and absolute-error regressors for delay minutes. Their manifests are [`frozen/freeze_manifest_set_a.json`](../frozen/freeze_manifest_set_a.json) and [`frozen/freeze_manifest_set_b.json`](../frozen/freeze_manifest_set_b.json), with the same sign-off fields. Set C stays the primary model.

Frozen models on the 2022 windows (the F1 values use each task's own threshold; the Oct–Dec window is the one the threshold was tuned on):

| Task | Set | Family | Scores | Threshold | F1 Jan–Jun | F1 Jul–Sep | F1 Oct–Dec |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Cancellation | A | CatBoost | raw | 0.0392 | 0.074 | 0.054 | 0.078 |
| | B | CatBoost | raw | 0.0870 | 0.235 | 0.143 | 0.224 |
| | C | CatBoost | calibrated | 0.3147 | 0.327 | 0.230 | 0.511 |
| Delay ≥ 15 min | A | CatBoost | calibrated | 0.2010 | 0.417 | 0.427 | 0.392 |
| | B | CatBoost | calibrated | 0.1976 | 0.437 | 0.443 | 0.422 |
| | C | CatBoost | calibrated | 0.2232 | 0.470 | 0.471 | 0.462 |

| Delay minutes (LightGBM, absolute error) | MAE Jan–Jun | MAE Jul–Sep | MAE Oct–Dec |
| --- | ---: | ---: | ---: |
| Set A | 15.58 | 15.19 | 14.70 |
| Set B | 15.56 | 15.12 | 14.69 |
| Set C | 15.10 | 14.67 | 14.24 |

With the absolute-error objective, weather barely changes the minutes MAE (about 0.07 minutes), and most of the gain comes from Set C. That differs from the squared-error runs, where weather helped and Set C hurt, so the claim about the order A, B, C for delay minutes is judged on these frozen models.

## Slices

The manifest fixes the subgroup definitions for the holdout report: origin airport (the 20 busiest origins in 2019–2021, others pooled), season (DJF, MAM, JJA, SON), month, and missing weather (an origin or destination weather flag set).

## Sign-off

The manifest starts with `"status": "pending_review"` and empty `sign_offs`. Each of the two teammates reviews it in the pull request. Once both have approved, each fills in their own entry (name and date) and sets the status to `frozen`. The holdout scorer (#8) is to refuse a manifest that is not `frozen`. Changing a model, threshold, or feature after that means a new freeze and a new sign-off.
