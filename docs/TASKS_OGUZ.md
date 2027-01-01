# Oğuz Arda Orhan Work Plan

> **Historical working note.** Written during the project; it does not describe the final state. See the [README](../README.md).

Updated December 21, 2026. This replaces the earlier six-week plan.

You own the **delivery side**: reproducibility, the inference service, the Streamlit demo, figures and SHAP, and the report draft. **Everything on your list can start today** using the existing Set B run (`artifacts/boosted-set-b-v1-lag0`). When Doğukan freezes the experiment (#2) and scores the holdout (#8), you rerun your finished code on the frozen outputs. Doğukan's side is in [his plan](TASKS_DOGUKAN.md) and the shared picture in the [project overview](PROJECT_OVERVIEW.md).

## Getting set up

1. Clone, install, and run the tests as in the [overview quick start](PROJECT_OVERVIEW.md#9-quick-start).
2. Rebuild the data and the Set B run in this order: [ingestion](KAGGLE_INGESTION.md) → [Set A](SET_A_SCHEDULE.md) → [labels](SET_A_LABELS.md) → [baselines](SET_A_BASELINES.md) → [Set A boosted](SET_A_BOOSTED.md) → [Set B](SET_B_WEATHER.md) → [A versus B](FEATURE_SET_COMPARISON.md). Set B training takes about 30 minutes on a 10-core laptop. Doing this rebuild is also the first real test of #11.

## Order of work

```text
#11 Reproducibility ──────────────────────────────┐
#6 Inference service ─► #7 Streamlit demo ────────┤
#17 Figures and SHAP (on validation predictions) ─┼─► #9 Final submission (with Doğukan)
#15 Report draft and slide skeleton ──────────────┘

Later reruns: frozen models from #2 → #6 and #7 · holdout predictions from #8 → #17
Also: review and sign off Doğukan's freeze manifest in #2
```

The four items are independent, so pick the order that suits you. A sensible one is #11 first (it forces a clean rebuild), then #6 and #7, with #15 and #17 in between.

## 1. #11 · Reproducibility package

[Issue #11](https://github.com/dogukanogan/flight-delay-prediction/issues/11) · Start now

- [ ] `requirements.txt` with exact versions of every library used, consistent with `pyproject.toml`.
- [ ] Document the fixed seeds (sampling, model initialization, Optuna). Tuning is already Optuna TPE with 12 trials per family and 300,000 tuning rows, so document that budget rather than choosing a new one.
- [ ] README steps from a clean checkout: download the Kaggle dataset and Arimancy files, install, and reproduce every table and figure.
- [ ] A small end-to-end smoke run (for example one or two months of data) that finishes in a few minutes.
- [ ] List deviations from the proposal's tool list for the report.

## 2. #6 · Inference service with saved artifacts

[Issue #6](https://github.com/dogukanogan/flight-delay-prediction/issues/6) · Start now on Set B models

- [ ] `train-boosted` does not save fitted models yet. Add a save step for fitted preprocessing, models, and (later) calibrators and thresholds, with a manifest. Prefer a new module or a small flag, and tell Doğukan before changing `train_boosted.py` so you do not collide.
- [ ] Add `models/inference.py` with a prediction function that validates columns, handles unseen categories and missing weather, and returns a finite cancellation probability, a conditional delay probability, and nonnegative delay minutes, with the model version and the feature path used.
- [ ] Add a fixture with expected outputs and a test that the service reproduces offline predictions.
- [ ] After #2: point it at the frozen artifacts and rerun the fixture test.

## 3. #7 · Streamlit historical replay demo

[Issue #7](https://github.com/dogukanogan/flight-delay-prediction/issues/7) · Start after the first version of #6

- [ ] Look up a historical flight by ID (and optionally by date, carrier, and flight number) and show scheduled departure, cutoff, weather status, model version, and all three predictions with the conditional wording ("if the flight operates…").
- [ ] Show a local SHAP explanation for the shown flight, and clear messages for unknown IDs and missing inputs.
- [ ] Prepare ordinary, delayed, canceled, and weather-missing demo cases, and measure latency.
- [ ] After #2: switch to the frozen artifacts and check every demo case against the service.

## 4. #17 · Diagnostic figures and SHAP

[Issue #17](https://github.com/dogukanogan/flight-delay-prediction/issues/17) · Start now on validation predictions

- [ ] One script that reads a predictions directory and draws confusion matrices, ROC and precision-recall curves, calibration plots, residual plots, and MAE by delay severity into `reports/figures/`.
- [ ] Learning curves for the selected boosted family.
- [ ] SHAP global summaries and local examples (ordinary flight, severe delay, cancellation, clear error), stating the explained output scale.
- [ ] Draft the error and failure analysis.
- [ ] After #8: rerun the same script on the archived holdout predictions.

## 5. #15 · Report draft and slide skeleton

[Issue #15](https://github.com/dogukanogan/flight-delay-prediction/issues/15) · Start now

- [ ] IEEE two-column LaTeX template and bibliography.
- [ ] Introduction, related work by theme, dataset and preprocessing, and methodology. The `docs/` guides already hold most of the facts and numbers.
- [ ] Slide skeleton in the guideline's order with placeholders for final numbers.
- [ ] Ask Doğukan to review the dataset and preprocessing section.

## 6. #2 sign-off and #9 final submission

- [ ] When Doğukan opens the #2 freeze PR, review the manifest and approve it. Try to do this the same day, since #8 waits on it.
- [ ] [#9](https://github.com/dogukanogan/flight-delay-prediction/issues/9) together: merge the results into the report, check that the report and slides match, build the archive, rehearse, and walk through the checklist. You present the modeling, demo, and results part.

## Files you work in

`src/flight_delay_prediction/models/inference.py`, `app/`, `reports/figures/`, the report LaTeX, and `requirements.txt`. Shared files (`__main__.py`, `README.md`, `pyproject.toml`) take small, separate additions. Rebase on `main` often.
