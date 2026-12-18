# Oğuz Arda Orhan Work Plan

You own experiment design, model training, tuning, final evaluation, explanations, and the demo prediction service. Doğukan owns the data pipeline and historical replay UI. Use the [project blueprint](PROJECT_BLUEPRINT.md) for the shared contract and [Doğukan’s plan](TASKS_DOGUKAN.md) for dataset handoffs. The six weeks are relative to kickoff.

## O1 · Week 1 · Design experiments and start from the fixture

- [ ] Draft the experiment table for all three targets, baselines, boosted models, and feature sets. Set initial budgets, seeds, metrics, calibration options, and a validation-only threshold rule.
- [ ] Review the proposed data contract with Doğukan. Build a fixture-based reader and tests for label eligibility, feature allowlists, and chronological separation while the full data is being prepared.
- [ ] Review boosting, imbalanced-class evaluation, and SHAP references. Draft the model and metric rationale for the report.

**M1 handoff.** Send Doğukan the model-ready schema feedback, fixture test results, and experiment protocol for joint review.

## O2 · Week 2 · Run the schedule-only baselines

- [ ] Consume Doğukan’s Set A, labels, and split manifest. Verify unique join keys, cohort counts, date ranges, and target distributions in training and validation.
- [ ] Implement prevalence and majority decisions and logistic regression for both classifiers. Implement the training median and a simple linear baseline for regression. Fit preprocessing on training data.
- [ ] Add a repeatable training and scoring entry point. Save baseline run metadata, validation tables, and a small set of reproducible predictions for the fixture.

**M2 handoff.** Doğukan can rerun all three baseline tasks and reconcile cohort counts with the data manifest.

## O3 · Week 3 · Implement boosted models and run pilot ablations

- [ ] Train CatBoost, LightGBM, and XGBoost for cancellation, conditional delay classification, and conditional delay regression through one shared workflow. XGBoost is a required fourth method alongside the linear baselines.
- [ ] Load Sets B and C and compare matched validation cohorts across feature sets. Inspect missing-weather behavior, class imbalance, and runtime. Log any training subsampling and compare data membership with Doğukan.
- [ ] Build reusable metrics for classifiers and regression. Add an inference interface with saved preprocessing, model metadata, and a fixture that the UI can use independently.

**M3 handoff.** Deliver pilot validation results, experiment configs, and an inference interface stub. Confirm A–C dataset membership with Doğukan.

## O4 · Week 4 · Tune, calibrate, and freeze the evaluation plan

- [ ] Tune on chronological validation data using the agreed budget. Select classifier calibration and thresholds on validation, with chronological subdivisions where feasible. Record the chosen decision rule and tradeoffs.
- [ ] Lock model families, hyperparameters, feature groups, thresholds, calibration, seeds, dataset version, metrics, and slice definitions. Include the matched C-versus-D comparison if the optional data passes review.
- [ ] Test saved-model round trips, unseen categories, column validation, missing weather, finite probabilities, and nonnegative delay output. Verify that feature extraction and scoring agree on the contract.
- [ ] Review the dataset freeze with Doğukan. Obtain joint sign-off before any holdout scoring.

**M4 handoff.** Publish the frozen run manifest, validation comparison, and prediction service interface with machine-readable fixture outputs.

## O5 · Week 5 · Evaluate the holdout and connect inference

- [ ] Run the frozen 2023 plan at natural prevalence. Archive predictions and report classification and regression metrics, calibration, ablations, and subgroup results with sample counts.
- [ ] Produce SHAP global and representative local explanations. Select cases and document the explained output scale, error patterns, and caveats.
- [ ] Connect the inference service and explanation payload to Doğukan’s app. Verify parity with offline predictions and confirm the fallback or missing-weather path.
- [ ] Draft the experimental setup, results, limitations, and interpretation sections. Review unusual results with Doğukan and record any required rerun.

**M5 handoff.** Give Doğukan the saved artifacts and loading instructions, final metric tables and figures, and representative demo cases.

## O6 · Week 6 · Verify the results and prepare the presentation

- [ ] Reproduce the reported metrics from archived predictions and replay a small scoring run from a clean checkout. Verify demo startup and record response time and the environment.
- [ ] Finalize the slides and results figures. Make sure each headline claim traces to a named run, comparison cohort, and table.
- [ ] Prepare and present the modeling and results walkthrough. Review Doğukan’s release package for completeness and rehearse the demo together.

**M6 evidence.** A verified results bundle, saved model or rebuild instructions, final slides, and joint sign-off on the report and demo.
