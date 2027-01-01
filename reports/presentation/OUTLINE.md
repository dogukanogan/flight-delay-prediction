# Multi-Source Flight Delay and Cancellation Prediction Using Machine Learning

> **Early outline, replaced by `Presentation.pptx`.** Kept as a working note; its pending items are done.

**CENG 480 · Doğukan Ogan and Oğuz Arda Orhan**

Editable 13-slide skeleton, with references/backup. Confirm the instructor's slide-count, duration and format before rehearsal. A separate guideline was unavailable. Presenter division follows the team plans. Every development-results slide must say 2022 validation. Fill final placeholders only from approved Issue #8 archives.

## 1. Motivation and objectives · Both

- Flight disruptions create planning uncertainty. Fixed prediction instant 60 minutes before scheduled departure.
- Cancellation, delay ≥15 minutes conditional on operation, nonnegative delay minutes conditional on operation.
- How much predictive information comes from weather and recent operations beyond scheduling?
- Visual: flight timeline, scheduled departure, UTC cutoff, eligible observations.

## 2. Literature and contribution · Oğuz

- Rebollo and Balakrishnan (2014): local and network delay context.
- Choi et al. (2016): schedules, weather and supervised delay prediction.
- Boosted trees, AP for rare events and SHAP for explanations.
- Contribution: matched chronological comparisons, temporal controls and historical replay. No claim of a new learning algorithm.

## 3. Data sources and cohort · Doğukan

- BTS-based Kaggle v7 sample, 3,000,000 flights Jan 2019–Aug 2023. 2,999,999 retained schedule rows.
- Arimancy airport mapping and NOAA-derived weather, revision 417479c; CC BY 4.0.
- OPM holiday rules. Optional FAA data and full BTS history unused.
- Visual: source-to-cohort diagram; indicate sample coverage and attribution.

## 4. Data integration and availability · Doğukan

- Stable six-part flight ID, separate labels; local date, IANA zone, UTC, 2400 rollover and DST.
- Backward observation-time join; stale >120 min, missing >360 min.
- Current-flight outcomes excluded; proxy for prior outcome availability.
- Visual: cutoff join with future observation rejected.

## 5. Feature engineering · Doğukan

- A: six scheduled inputs. B: airport reference/weather.
- C: holidays/calendar, sampled scheduled traffic, shrunk rolling airport/carrier/route histories.
- D: optional, excluded; tail numbers and historical assignment unavailable.
- Visual: nested A → B → C blocks, D excluded.

## 6. Model methodology · Oğuz

- Prevalence/logistic, median/OLS, CatBoost/XGBoost/LightGBM with fitted encoders.
- Optuna TPE, 12 trials/family/task, 300,000 tuning rows maximum, seed 42.
- Natural prevalence; AP and MAE. Squared vs absolute loss and conditional median.
- Visual: method × task table.

## 7. Experimental protocol · Oğuz

- 2019–2021 fit; Jan–Jun 2022 selection; Jul–Sep calibration; Oct–Dec probability/threshold selection.
- Candidate Set C CatBoost classifiers, absolute-error LightGBM minutes. A/B/C manifests pending review.
- Jan–Aug 2023 reserved, matched cohorts and paired service-day intervals.
- Visual: timeline with calibration and threshold windows labeled development.

## 8. Validation results and final comparison placeholder · Oğuz

- July–December 2022 Set A logistic AP .0327 cancellation, .3323 conditional delay; median MAE 15.05 min.
- Candidate Set C Oct–Dec F1 .511 cancellation/.462 delay; thresholds .3147/.2232 selected here.
- Candidate minutes MAE 14.24, median 14.78; severe errors persist.
- Pending final AP, ROC-AUC, precision/recall/F1, confusion counts, Brier, calibration error, MAE/RMSE/R², counts and prevalence. Use approved results.json only.

## 9. Ablation and robustness · Oğuz

- LightGBM raw July–December 2022 AP A/B/C cancellation .0328/.1268/.3695; delay .3481/.3963/.4586.
- Squared-error MAE 19.10/18.55/19.04 min. Absolute-error candidates evaluated separately.
- Weather +30 min lag and history +120 min lag sensitivity.
- Pending final paired intervals, airport/season/month/weather groups and severity/errors. Use the report's ablation table.

## 10. Explainability · Oğuz

- Native TreeSHAP, 128 eligible primary-path rows per task by default.
- Classifier raw log-odds, regression unclipped minutes. Expected value plus contributions.
- Ordinary, severe, canceled, mispredicted and missing-weather cases.
- Visual: real global and local charts pending. Use explicitly labeled synthetic demonstration if needed.

## 11. Live demonstration and system verification · Oğuz

- Select trusted development case; inspect cutoff, scores, weather, feature path, calibration and model version.
- Open local explanation; reveal outcome only after scoring. Repeat missing-weather fallback.
- Four seeded cases in docs/REPLAY.md. Separate Issue 7 commit e13481f reports 69.8 ms cold median (5 loads), warm medians 20.2/19.9/19.8/7.0 ms (80 calls) and local SHAP medians 8.1–25.0 ms (120 calls); Safari walkthrough. Current report branch 102 tests passed.
- Pending reviewed-artifact parity, repeated latency and usability verification.

## 12. Limitations · Both

- Sample completeness, no tail numbers/full BTS counts, proxy availability, lack of cancellation announcement timestamps.
- Missing and stale weather, rare events, pandemic/chronological shift.
- Conditional delay semantics and long-tail errors; SHAP cannot establish causation.
- MLflow unused; academic historical prototype with no live operational feed.

## 13. Conclusion and questions · Both

- 2022 validation supports improved classification ranking from enriched inputs.
- Regression loss matters; severe errors persist.
- Reviewed artifacts, final test claims and submission verification are pending.
- Fill in final conclusions only after approval and one-time scoring.

## References and backup

Use IEEE citation numbers consistent with ../paper/references.bib. Backup: eligibility/cutoff, calibration and confusion counts, severity, evidence checklist, replay walkthrough. Ensure all final numbers match the approved paper.
