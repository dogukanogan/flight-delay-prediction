# Proposal-to-evidence checklist

> **Historical working note.** Written during the project; it does not describe the final state. See the [README](../README.md).

Technical update after PRs #33 and #34. This checklist follows Issue #15 and the repository study plan. Confirm the original proposal and instructor requirements at submission.

**Status key:** Implemented (code and/or documented development run), Partial (outstanding evidence or deviation), Pending (final deliverable/review unavailable), Optional excluded (decision documented). Module paths such as data/, models/, evaluation/ and reporting/ are relative to src/flight_delay_prediction/. Bare documentation filenames are under docs/; other paths are repository-relative. See [frozen handoff](FROZEN_HANDOFF.md) for real archive evidence. Local bundles and rows are excluded from Git.

| Commitment | Status | Evidence and qualification |
|---|---|---|
| 60-minute lead time; cutoff-safe prediction | Implemented | data/schedule.py, models/inference.py, tests/data/test_schedule.py, configs/data/study.toml |
| Jan 2019–Aug 2023 domestic scope | Implemented | docs/KAGGLE_DATA_AUDIT.md, SET_A_SCHEDULE.md, study.toml; archival scope only |
| Kaggle acquisition, BTS provenance | Implemented | docs/KAGGLE_INGESTION.md, KAGGLE_DATA_AUDIT.md; v7, CSV checksum, BTS credit |
| Full BTS for network histories | Implemented | FULL_HISTORY.md, data/full_history.py, signed C v2 and D history hashes |
| Airport reference, time zones, NOAA-derived weather | Implemented | docs/SET_B_WEATHER.md, REPRODUCIBILITY.md; pin 417479c, CC BY 4.0 |
| Licenses, versions, checksums, attribution | Partial | docs/REPRODUCIBILITY.md; Kaggle description/redistribution terms to confirm; paper bibliography credits sources |
| Ingestion, duplicate/conflict handling, data cleaning | Implemented | src/flight_delay_prediction/data/kaggle.py, schedule.py; tests/data/test_kaggle.py, test_schedule.py |
| Origin-local date, UTC, midnight, DST, stable IDs | Implemented | docs/SCHEDULE_DATA_CONTRACT.md; data/schedule.py and tests |
| Separate labels and matching eligibility | Implemented | data/labels.py, dataset.py; tests/data/test_labels.py, test_fixture.py |
| A schedule-only features | Implemented | data/fixture.py; docs/SET_A_SCHEDULE.md, SET_A_LABELS.md |
| B point-in-time weather, station mapping and lag | Implemented with limitation | data/weather.py, tests/data/test_weather.py; SET_B_WEATHER.md, FEATURE_SET_COMPARISON.md; publication and provider-imputation timing uncertain |
| Missing/stale weather and schedule fallback | Implemented | data/weather.py, models/inference.py; tests/models/test_inference.py; 120/360-min rule |
| Federal holiday/calendar features | Implemented | data/set_c.py, tests/data/test_set_c.py; SET_C_FEATURES.md; actual/observed, Juneteenth from 2021 |
| Scheduled congestion | Implemented | FULL_HISTORY.md, data/full_history.py and data/set_c.py |
| Cutoff-safe carrier, origin and route histories | Implemented with limitation | FULL_HISTORY.md and data/set_c.py, observed event availability is a proxy |
| FAA ASPM/OPSNET | Optional excluded | BTS_AND_SET_D_DECISION.md; no audited comparable cutoff-safe integration |
| FAA registry/prior leg/Set D | Previous leg implemented | FULL_HISTORY.md, models/previous_leg.py, tests/test_frozen_replay.py. Actual aircraft assignment can differ at cutoff. FAA registry excluded |
| Cancellation classification | Implemented | data/labels.py, models/baselines.py, boosted.py; retrospective schedule-level risk |
| Conditional delay ≥15 classification | Implemented | data/labels.py, models/inference.py; operated and finite-delay eligibility |
| Nonnegative conditional regression | Implemented | data/labels.py, models/boosted.py; clip, absolute-objective candidate |
| Prevalence/majority and logistic | Implemented | models/baselines.py, train_baselines.py; SET_A_BASELINES.md |
| Median and OLS | Implemented | same; SET_A_BOOSTED.md documents MAE/RMSE/R² |
| CatBoost, XGBoost, LightGBM | Implemented | models/boosted.py, train_boosted.py, tests/models/test_boosted.py; A/B/C docs |
| Natural prevalence and class imbalance | Implemented | models/boosted.py, baselines.py; AP and threshold, no weights/rebalance |
| TPE optimization, fixed seed/budget | Implemented | models/train_boosted.py; SET_A_BOOSTED.md; 12 trials/300k/42 |
| Chronological fitting and validation roles | Implemented development | study.toml, models/freeze.py, tests/models/test_freeze.py; CALIBRATION_AND_FREEZE.md |
| Sigmoid calibration, Brier and thresholds | Verified | Four signed manifests, model-specific policy and exact validation parity in FROZEN_HANDOFF.md |
| Final reviewed freeze and one-time holdout | Verified archive | HOLDOUT_RESULTS.md, reports/holdout-2023/results.json, reporting/frozen.py |
| AP/AUC, precision/recall/F1, confusion and prevalence | Verified archive | reporting/final.py, DIAGNOSTICS.md and official results |
| Brier, calibration error, reliability curve | Verified archive | reporting/final.py, reporting/figures.py and frozen C probability audit |
| MAE, RMSE, R², signed error and severity | Verified archive | evaluation/metrics.py and archived severity panels |
| Matched A/B/C ablation and paired bootstrap intervals | Verified archive | reporting/final.py, matched linked and unlinked delay panels, archived differences and confidence limits |
| Airport, season, year/period, missing-weather groups | Partial | 374 official rows checked, plus descriptive local hours. Eight months in one year, no independent pandemic cohort |
| Failure analysis, PR/ROC/calibration/residual/learning figures | Partial | DIAGNOSTICS.md and FROZEN_HANDOFF.md; 30 archived panels and three genuine classification learning curves. Six regression fits and final figure packaging remain |
| Global/local SHAP, alignment and additivity | Verified with limits | reporting/final_shap.py, EXPLAINABILITY.md. Final-score reconstruction for 2023 and native margins checked on validation |
| Artifact persistence, verified loading, offline parity | Verified | reporting/replay_check.py, tests/test_frozen_replay.py, FROZEN_HANDOFF.md |
| Streamlit replay and SHAP, outcomes separate | Verified | app/streamlit_app.py, REPLAY.md, FROZEN_HANDOFF.md; frozen browser walkthrough and AppTest, C v2 and D routing with A fallback |
| System tests, latency, usability | Verified with scope limits | FROZEN_HANDOFF.md; 117-test full pass, six frozen browser cases and measured service timings. No human-participant ratings or mobile walkthrough recorded |
| Exact setup, acquisition and reproduction | Implemented | README.md, requirements.txt, app/requirements.txt, REPRODUCIBILITY.md, tests/test_smoke.py |
| Experiment tracking and proposed tools | Deviation documented | pandas/PyArrow/NumPy for data, Matplotlib for diagnostics, native TreeSHAP, project holiday rules and zoneinfo, JSON manifests/checksums/joblib and CLI. No DuckDB, Polars, MLflow, Seaborn or standalone SHAP package in the audited workflow |
| IEEE report, references, editable slide skeleton | Implemented draft | reports/paper/main.tex, sections/, references.bib, reports/presentation/OUTLINE.md; instructor format unverified |
| Final submission, presentation and demo rehearsal | Pending | #2, #8, #9; approved scores/figures, frozen demo, synchronize report and slides |

## Before final submission

- Reconcile with original proposal and instructor guidelines; confirm author order/affiliation, page limit and presentation duration. Ask Doğukan to review data, feature and preprocessing sections.
- Review all candidate manifests, dataset hashes and sign-offs. Review provider-imputation concern on approved development metadata only.
- Insert all required approved test results including unfavorable results, sample counts, calibration, intervals and group errors. Match report and slide numbers to the archive.
- Review the technical handoff, coordinate real learning points and rehearse the six frozen cases.
- Recompile, check layout and references, and preserve dataset redistribution and credential exclusions.
