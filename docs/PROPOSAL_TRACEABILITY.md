# Proposal-to-evidence checklist

Draft audit, 23 December 2026, branch docs/15-report-presentation, starting commit 178e223. The standalone official proposal and instructor report/presentation templates were unavailable in the project and relevant local files. This checklist maps the explicit commitments in Issue #15, PROJECT_BLUEPRINT.md, PROJECT_OVERVIEW.md, team task plans and SUCCESS_CRITERIA.md. Reconcile it with the original proposal and instructor guidelines when supplied. Newer code and manifests supersede older planning snapshots.

**Status key:** Implemented (code and/or documented development run), Partial (outstanding evidence or deviation), Pending (final deliverable/review unavailable), Optional excluded (decision documented). Module paths such as data/, models/, evaluation/ and reporting/ are relative to src/flight_delay_prediction/. Bare documentation filenames are under docs/; other paths are repository-relative. Real data, scores and binaries are absent locally; checked-in metrics are evidence of reported development runs and were not independently refitted here.

| Commitment | Status | Evidence and qualification |
|---|---|---|
| 60-minute lead time; cutoff-safe prediction | Implemented | data/schedule.py, models/inference.py, tests/data/test_schedule.py, configs/data/study.toml |
| Jan 2019–Aug 2023 domestic scope | Implemented | docs/KAGGLE_DATA_AUDIT.md, SET_A_SCHEDULE.md, study.toml; archival scope only |
| Kaggle acquisition, BTS provenance | Implemented | docs/KAGGLE_INGESTION.md, KAGGLE_DATA_AUDIT.md; v7, CSV checksum, BTS credit |
| Full BTS for network histories | Partial/deviation | docs/BTS_AND_SET_D_DECISION.md; sampled history, unmeasured full-record match rate, shrinkage |
| Airport reference, time zones, NOAA-derived weather | Implemented | docs/SET_B_WEATHER.md, REPRODUCIBILITY.md; pin 417479c, CC BY 4.0 |
| Licenses, versions, checksums, attribution | Partial | docs/REPRODUCIBILITY.md; Kaggle description/redistribution terms to confirm; paper bibliography credits sources |
| Ingestion, duplicate/conflict handling, data cleaning | Implemented | src/flight_delay_prediction/data/kaggle.py, schedule.py; tests/data/test_kaggle.py, test_schedule.py |
| Origin-local date, UTC, midnight, DST, stable IDs | Implemented | docs/SCHEDULE_DATA_CONTRACT.md; data/schedule.py and tests |
| Separate labels and matching eligibility | Implemented | data/labels.py, dataset.py; tests/data/test_labels.py, test_fixture.py |
| A schedule-only features | Implemented | data/fixture.py; docs/SET_A_SCHEDULE.md, SET_A_LABELS.md |
| B point-in-time weather, station mapping and lag | Implemented with limitation | data/weather.py, tests/data/test_weather.py; SET_B_WEATHER.md, FEATURE_SET_COMPARISON.md; publication and provider-imputation timing uncertain |
| Missing/stale weather and schedule fallback | Implemented | data/weather.py, models/inference.py; tests/models/test_inference.py; 120/360-min rule |
| Federal holiday/calendar features | Implemented | data/set_c.py, tests/data/test_set_c.py; SET_C_FEATURES.md; actual/observed, Juneteenth from 2021 |
| Scheduled congestion | Implemented with limitation | data/set_c.py; SET_C_FEATURES.md; sample traffic counts, not full volumes |
| Cutoff-safe carrier, origin and route histories | Implemented with limitation | data/set_c.py, tests/data/test_set_c.py; 3h/24h origin, 24h carrier, 28d route, priors, 120-min sensitivity; proxy timing |
| FAA ASPM/OPSNET | Optional excluded | BTS_AND_SET_D_DECISION.md; no audited comparable cutoff-safe integration |
| FAA registry/prior leg/Set D | Optional excluded | BTS_AND_SET_D_DECISION.md; sample lacks tail numbers, unverified effective dates/availability |
| Cancellation classification | Implemented | data/labels.py, models/baselines.py, boosted.py; retrospective schedule-level risk |
| Conditional delay ≥15 classification | Implemented | data/labels.py, models/inference.py; operated and finite-delay eligibility |
| Nonnegative conditional regression | Implemented | data/labels.py, models/boosted.py; clip, absolute-objective candidate |
| Prevalence/majority and logistic | Implemented | models/baselines.py, train_baselines.py; SET_A_BASELINES.md |
| Median and OLS | Implemented | same; SET_A_BOOSTED.md documents MAE/RMSE/R² |
| CatBoost, XGBoost, LightGBM | Implemented | models/boosted.py, train_boosted.py, tests/models/test_boosted.py; A/B/C docs |
| Natural prevalence and class imbalance | Implemented | models/boosted.py, baselines.py; AP and threshold, no weights/rebalance |
| TPE optimization, fixed seed/budget | Implemented | models/train_boosted.py; SET_A_BOOSTED.md; 12 trials/300k/42 |
| Chronological fitting and validation roles | Implemented development | study.toml, models/freeze.py, tests/models/test_freeze.py; CALIBRATION_AND_FREEZE.md |
| Sigmoid calibration, Brier and thresholds | Implemented candidate | frozen/freeze_manifest.json plus A/B; pending_review, signatures empty |
| Final reviewed freeze and one-time holdout | Pending | HOLDOUT_SCORING.md, evaluation/holdout.py, tests/test_holdout.py; final results unavailable |
| AP/AUC, precision/recall/F1, confusion and prevalence | Implemented validation | evaluation/metrics.py; SET_A_BOOSTED.md and candidate manifests |
| Brier, calibration error, reliability curve | Partial | metrics.py, holdout.py, reporting/figures.py; candidate Brier in manifest; real curves and final ECE pending |
| MAE, RMSE, R², signed error and severity | Implemented validation | evaluation/metrics.py; committed candidate manifests |
| Matched A/B/C ablation and paired bootstrap intervals | Implemented validation | evaluation/compare.py; FEATURE_SET_COMPARISON.md, SET_C_FEATURES.md; final intervals pending |
| Airport, season, year/period, missing-weather groups | Partial | evaluation/holdout.py, reporting/analysis.py, tests/test_holdout.py; real slices pending; no independent pandemic subset evidence |
| Failure analysis, PR/ROC/calibration/residual/learning figures | Partial | reporting package, tests/test_reporting.py, DIAGNOSTICS.md; synthetic figures, real archives absent |
| Global/local SHAP, alignment and additivity | Implemented synthetic | models/explain.py, reporting/shap_report.py, tests/models/test_explain.py, EXPLAINABILITY.md; real figures pending |
| Artifact persistence, verified loading, offline parity | Implemented development | models/artifacts.py, inference.py; tests/models/test_artifacts.py, test_inference.py; MODEL_ARTIFACTS.md |
| Streamlit replay and SHAP, outcomes separate | Implemented development | app/streamlit_app.py, data/replay.py, tests/test_replay.py, REPLAY.md |
| System tests, latency, usability | Partial | tests/test_smoke.py, test_replay.py, test_inference.py; current report branch 102 tests passed; separate Issue 7 commit e13481f documents 105 tests, 5 cold/80 warm/120 SHAP timings and Safari walkthrough; final frozen rerun pending, no human ratings |
| Exact setup, acquisition and reproduction | Implemented | README.md, requirements.txt, app/requirements.txt, REPRODUCIBILITY.md, tests/test_smoke.py |
| Experiment tracking and proposed tools | Deviation documented | JSON manifests/checksums/joblib and CLI; MLflow omitted; native SHAP |
| IEEE report, references, editable slide skeleton | Implemented draft | reports/paper/main.tex, sections/, references.bib, reports/presentation/OUTLINE.md; instructor format unverified |
| Final submission, presentation and demo rehearsal | Pending | #2, #8, #9; approved scores/figures, frozen demo, synchronize report and slides |

## Before final submission

- Reconcile with original proposal and instructor guidelines; confirm author order/affiliation, page limit and presentation duration. Ask Doğukan to review data, feature and preprocessing sections.
- Review all candidate manifests, dataset hashes and sign-offs. Review provider-imputation concern on approved development metadata only.
- Insert all required approved test results including unfavorable results, sample counts, calibration, intervals and group errors. Match report and slide numbers to the archive.
- Generate real diagnostic and SHAP figures using the approved artifacts/predictions. Verify the frozen replay and remeasure latency.
- Recompile, check layout and references, and preserve dataset redistribution and credential exclusions.
