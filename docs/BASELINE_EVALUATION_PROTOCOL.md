# Baseline and Evaluation Protocol

This protocol covers [issue #3](https://github.com/dogukanogan/flight-delay-prediction/issues/3). Start with the schedule-only Set A in the [schedule data contract](SCHEDULE_DATA_CONTRACT.md). Use the [study configuration](../configs/data/study.toml) as the source of split dates.

## Targets and baselines

| Task | Eligible rows and target | Baselines fitted on training rows | Primary metric |
| --- | --- | --- | --- |
| Cancellation | A valid cancellation flag. Predict the reported cancellation indicator | Constant training prevalence for probability metrics, training majority class for hard decisions, and logistic regression | Average precision (AP) |
| Departure delay classification | An operated flight with a finite departure delay. Predict 1 at 15 minutes or later | Task-specific training prevalence, training majority class, and logistic regression | Average precision (AP) |
| Departure delay regression | Same rows as delay classification. Predict signed departure delay clipped at zero | Constant training median and ordinary least-squares regression with predictions clipped at zero | Mean absolute error (MAE), in minutes |

Compute each constant using its task's eligible training rows. Break a majority tie in favor of class 0. With the Kaggle sample, cancellation is retrospective schedule-level risk because cancellation announcement times are unavailable. Both delay outputs are conditional on operation.

For the first logistic baseline, use L2 regularization with C = 1 and natural class prevalence. Treat carrier, airport codes, and the HHMM feature as categorical and use one-hot encoding that handles unseen categories. For numeric features, use training-set median imputation and scaling for the linear baselines. Omit any numeric feature with no finite training values and record the omission. Fit each transformation on the fitting split or fold only. Use the same eligibility rules across models within a task. Keep label fields, flight IDs, and split metadata outside the model input allowlist.

## Chronological workflow

| Window | Allowed use |
| --- | --- |
| January 2019–December 2021 | Fit preprocessing, prevalence and median constants, logistic and linear baselines, and boosted models. Use chronological folds inside training when extra development runs are needed. |
| January–June 2022 | Select feature sets and model configurations using AP or MAE. Start with CatBoost, LightGBM, and XGBoost when the Set A baselines are reproducible. |
| July–September 2022 | Fit a sigmoid probability calibrator per selected classifier when there are enough examples of both classes. Keep the uncalibrated scores available for comparison. |
| October–December 2022 | Compare calibrated and uncalibrated scores using Brier score. For the chosen probability output, select the threshold with the highest F1 on this window. Break threshold ties by choosing the higher threshold. |
| January–August 2023 | Score the frozen comparison on the holdout at its natural prevalence. Compute the agreed metrics and slices using the frozen predictions. |

Record realized positive and negative counts in the 2022 windows. If a calibration window lacks both classes, retain raw scores. If threshold selection lacks both classes, use a prespecified threshold of 0.5 and report the limitation. Log any revision to the validation windows before accessing the holdout. Keep the selected model fitted on the training split so its calibrator and threshold remain paired with the model that produced those validation scores.

Freeze the commit, dataset version and split membership, model and preprocessing settings, seeds, feature allowlist, any training weights, calibration, thresholds, metrics, and subgroup definitions before evaluating 2023. Check label availability at fitting boundaries and document any exclusions or source limitations. Never fit or tune on holdout labels.

## Reporting and comparison

- For classifiers, report AP, eligible flight count, positive prevalence, ROC-AUC, and Brier score. Show precision-recall and calibration curves. Report precision, recall, F1, and a confusion matrix at the frozen threshold. If a slice lacks a class needed by a metric, mark that metric unavailable and show the counts.
- For regression, report MAE, RMSE, and R². Show MAE and signed residuals by observed delay severity with sample counts.
- Compare schedule-only models on the same flight IDs within each task. Apply the same rule to feature sets A through C when enrichment is ready. An optional Set D comparison uses the same covered rows for C and D and reports coverage.
- Save a run manifest and report validation and holdout metrics separately. Each result should trace to a target, model, feature set, dataset version, split, and flight count.
