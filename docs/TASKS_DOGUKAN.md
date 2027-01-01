# Doğukan Ogan Work Plan

> **Historical working note.** Written during the project; it does not describe the final state. See the [README](../README.md).

Updated December 21, 2026. This replaces the earlier six-week plan.

You own the **critical path**: the remaining features, the experiment freeze, and the one-time holdout scoring. Nothing on your list waits for Oğuz except a short sign-off on the freeze. Oğuz builds the inference service, demo, figures, and report draft in parallel on the existing Set B run ([his plan](TASKS_OGUZ.md)). The shared picture is in the [project overview](PROJECT_OVERVIEW.md).

## Order of work

```text
#10 BTS decision ─┐
                  ├─► #3 Set C ─┐
#16 Set D decision ─────────────┼─► #2 Freeze ─► #8 Holdout scoring ─► #9 Final submission (with Oğuz)
```

#10 and #16 can run side by side. The holidays and traffic parts of #3 can start on day one as well.

## 1. #10 · Decide between the Kaggle sample and full BTS records

[Issue #10](https://github.com/dogukanogan/flight-delay-prediction/issues/10) · Start now

- [ ] Measure how many completed flights each route and carrier has in the trailing windows you plan to use (for example 7, 28, and 90 days) on the 2019–2022 sample. Report the share of flights whose window has fewer than the minimum count.
- [ ] If too sparse, download the BTS monthly on-time files for 2019–2023. Record the version, checksum, terms, and retrieval commands, and keep the Kaggle flights as the scored cohort.
- [ ] Check identifier compatibility and the match rate with the Kaggle flights, and whether timestamps support point-in-time history.
- [ ] Write the decision with the sparsity and matching evidence in `docs/`.

**Done when** there is a written decision that #3 can build on.

## 2. #16 · Set D go or no-go

[Issue #16](https://github.com/dogukanogan/flight-delay-prediction/issues/16) · Start now, alongside #10

- [ ] Check whether tail numbers exist in the sample or in BTS, and whether the previous leg's completion is known at the cutoff.
- [ ] Check FAA aircraft data coverage and licensing.
- [ ] Most likely outcome: a short note explaining why Set D is excluded. Build it only if coverage is comparable and cutoff-safe.

**Done when** the decision is in `docs/` and referenced from the blueprint.

## 3. #3 · Set C features

[Issue #3](https://github.com/dogukanogan/flight-delay-prediction/issues/3) · Holidays and traffic now, rolling statistics after #10

- [ ] Federal holiday indicators from OPM for 2019–2023 on the origin-local date, with both actual and observed dates, plus days to the nearest holiday.
- [ ] Scheduled departures per origin airport and hour, and arrivals per destination and hour, from the schedule only.
- [ ] Rolling route and carrier delay and cancellation rates from completed events only, computed before any subsampling and carried across month boundaries. Use only flights whose outcome was known before the cutoff.
- [ ] A versioned allowlist change and a point-in-time availability note for every new column. Keep flight membership identical to Set A.
- [ ] Leakage tests in the style of Set B: a row that uses information after the cutoff stops the build.
- [ ] Train the three boosted families on Set C with the same budget and seed, and add C to the matched comparison (`compare-runs`) with the A versus B results.

**Done when** Set C builds from a documented command, passes the leakage checks, and the A, B, C comparison is recorded.

## 4. #2 · Calibration, thresholds, and freeze

[Issue #2](https://github.com/dogukanogan/flight-delay-prediction/issues/2) · After #3 and #16

- [ ] Pick the final feature set and the model family per task from the July–December 2022 comparison. Consider an absolute-error objective for regression, since squared error still loses to the median on MAE.
- [ ] Fit a sigmoid calibrator on July–September 2022 and choose calibrated or raw scores by Brier score on October–December 2022.
- [ ] Choose the highest-F1 threshold on October–December 2022, ties to the higher threshold. Record positive and negative counts per window.
- [ ] Write the freeze manifest: commit, dataset version, allowlist, preprocessing, hyperparameters, seeds, calibration, thresholds, metrics, and slice definitions.
- [ ] Save the fitted models, calibrators, and thresholds in the format Oğuz's #6 loads, so he can switch the demo to the frozen models.
- [ ] **Ask Oğuz to review and sign off** in the PR. This is the only point where you need him.

**Done when** the manifest is merged with both sign-offs.

## 5. #8 · Holdout scoring and tables

[Issue #8](https://github.com/dogukanogan/flight-delay-prediction/issues/8) · After #2

- [ ] Score January–August 2023 once under the frozen manifest at natural prevalence and archive the predictions with the run ID.
- [ ] Build the unified comparison table: every method on the same test flights for each task.
- [ ] Report AP, ROC-AUC, Brier, precision, recall, F1, MAE, RMSE, R², calibration error, and the A, B, C ablation.
- [ ] Report airport, season, period, and missing-weather slices with counts.
- [ ] Tell Oğuz where the archived predictions are, so he reruns the #17 figures and SHAP on them.

**Done when** every number traces to the frozen run.

## 6. #9 · Final submission, together with Oğuz

[Issue #9](https://github.com/dogukanogan/flight-delay-prediction/issues/9)

- [ ] Review Oğuz's dataset and preprocessing section in the report draft (#15) when he asks.
- [ ] Fill in the evaluation numbers and tables from #8, and check that the report and slides match.
- [ ] Present the data and features part. Rehearse the demo together and walk through the submission checklist.

## Files you work in

`src/flight_delay_prediction/data/`, `features/`, `evaluation/`, `models/train_*.py`, and `configs/`. Shared files (`__main__.py`, `README.md`, `pyproject.toml`) take small, separate additions. Rebase on `main` often.
