# Flight Delay Prediction Project Plan

> **Historical working note.** Written during the project; it does not describe the final state. See the [README](../README.md).

CENG 480 project by Doğukan Ogan and Oğuz Arda Orhan. Status verified on **December 15, 2026**. Repository [dogukanogan/flight-delay-prediction](https://github.com/dogukanogan/flight-delay-prediction).

This is the shared implementation plan and handoff for anyone continuing the project. Read the current state and the next task first. The later sections specify the data contract, experiments, delivery order, and acceptance criteria.

## 1. Goal and scope

Build a reproducible academic prototype that estimates disruption risk for U.S. domestic flights scheduled between January 2019 and August 2023. At 60 elapsed minutes before scheduled departure, estimate cancellation risk, the probability of a departure delay of at least 15 minutes conditional on operation, and the expected nonnegative departure delay in minutes conditional on operation.

The research question is how much airport context, historical weather, holidays, and recent operations improve on schedule-only models. Use matched flight cohorts to isolate the value of each enrichment and report where the models perform poorly. The deliverables are a reproducible data and modeling pipeline, an evaluation and explanation report, and a Streamlit demo that replays historical flights.

## 2. Current state and next action

**The current status, results, owners, and order of the remaining issues are in the [project overview](PROJECT_OVERVIEW.md).** Set A, labels, baselines, the three boosted families, Set B, and the A versus B comparison are done. The personal plans are [Doğukan's tasks](TASKS_DOGUKAN.md) and [Oğuz's tasks](TASKS_OGUZ.md). The table below is the earlier foundation snapshot from December 15, 2026. Its issue numbers refer to an earlier issue list, not the current one.

| Work | Verified status |
| --- | --- |
| Repository and CI | Python 3.14 is the CI version and the version of the frozen models. The package declares Python 3.11 or later, and the exact pins in `requirements.txt` target 3.14. CI installs the package, checks the study config, and runs the unit suite. The [CI run for the Set A PR](https://github.com/dogukanogan/flight-delay-prediction/actions/runs/47398284303) passed. |
| Week 1 | Dataset audit, schedule contract, baseline evaluation protocol, and the seven-case synthetic fixture reader are merged. Issues #2, #3, #4, and #5 are closed. |
| Kaggle ingestion | [PR #13](https://github.com/dogukanogan/flight-delay-prediction/pull/13) is merged and #10 is closed. The v7 archive yielded 3,000,000 rows in 56 monthly Parquet files with zero ingestion rejects. |
| Set A schedule features | [PR #14](https://github.com/dogukanogan/flight-delay-prediction/pull/14) is merged and #11 is closed. It produced 2,999,999 unique flight IDs. The Arimancy reference covered all 380 origins. One flight was excluded because its local departure time was ambiguous during the fall daylight-saving transition. |
| Real data outputs | The audited local checkout contains the Kaggle archive, Arimancy airport reference, staged monthly partitions, and Set A feature partitions. These files are Git-ignored and must be acquired or rebuilt in another checkout. |
| Remaining implementation | Set C (#3, #10), the Set D decision (#16), freeze (#2), holdout scoring (#8), inference (#6), demo (#7), figures and SHAP (#17), reproducibility (#11), and the report (#15, #9). See the [project overview](PROJECT_OVERVIEW.md#7-remaining-work-and-owners). |

| Existing Set A split | Inclusive origin-local service dates | Feature rows | Purpose |
| --- | --- | ---: | --- |
| Train | 2019-01-01 to 2021-12-31 | 1,848,655 | Fit preprocessing and models |
| Validation | 2022-01-01 to 2022-12-31 | 687,860 | Compare and tune models, calibrate classifiers, and choose thresholds |
| Test | 2023-01-01 to 2023-08-31 | 463,484 | Final evaluation after the experiment is frozen |
| **Total** | | **2,999,999** | Counts are before task-specific label eligibility |

## 3. Prediction and dataset contract

### Flight identity and time

- A row represents a scheduled flight leg. Build the ID as `YYYY-MM-DD|carrier_dot_id|flight_number|origin|destination|HHMM` from Kaggle `FL_DATE`, `DOT_CODE`, `FL_NUMBER`, `ORIGIN`, `DEST`, and `CRS_DEP_TIME`. Reuse `normalize_flight_key` in `src/flight_delay_prediction/data/schedule.py`.
- Normalize carrier and flight number to integers, airport codes to uppercase, and HHMM to four digits. Retain one copy of identical staged rows and exclude all rows for a conflicting key, including conflicts in outcome fields. Audit source row counts and reasons.
- Assign splits by the original origin-local service date. Interpret departure time using the origin airport's IANA zone. A `2400` time rolls to the next local midnight for UTC conversion while preserving the original service date and flight ID. Audit missing time zones and local times with no unique UTC instant.
- Compute `cutoff_utc = scheduled_departure_utc - 60 minutes` in UTC. An event-derived feature can use a value only when that value was available by the cutoff.

### Set A feature schema

| Role | Columns and semantics |
| --- | --- |
| Join and audit metadata | `flight_id`, `service_date`, `flight_number`, `origin_timezone`, `scheduled_departure_utc`, `cutoff_utc`, `split` |
| Current model input allowlist | `carrier_dot_id`, `origin`, `destination`, `scheduled_departure_hhmm`, `scheduled_elapsed_minutes`, `distance_miles` |
| Data types | Parquet date for `service_date`, UTC timestamps for departure and cutoff, integer flight and carrier IDs, strings for airport and HHMM fields, and nullable numeric duration and distance |
| Candidate schedule-derived features | Route, weekday, month, and time-of-day encodings can be added through an explicit, versioned allowlist change. The first reproducible baseline uses the six existing model inputs. |

### Label schema and target rules

Keep one label row per retained feature flight ID in a separate table. Join by `flight_id` and verify uniqueness and identical membership per split and month. Preserve null outcomes and filter by task eligibility at training and scoring time.

| Field | Rule |
| --- | --- |
| `flight_id` | The identical normalized key used in the matching feature row |
| `cancelled` | Normalize `CANCELLED` to 0, 1, or null. This is the cancellation target |
| `departure_delay_minutes` | Normalize `DEP_DELAY` to signed, finite minutes or null |
| `diverted` | Normalize `DIVERTED` to 0, 1, or null for label audits |
| `cancellation_eligible` | True when `cancelled` is 0 or 1 |
| `delay_eligible` | True when `cancelled == 0` and the signed departure delay is finite |
| `delay_15_target` | 1 for delay of at least 15 minutes and 0 below it for delay-eligible rows. Otherwise null |
| `nonnegative_delay_target_minutes` | `max(0, departure_delay_minutes)` for delay-eligible rows. Otherwise null |

Canceled flights with a recorded delay remain eligible for cancellation only. An operated, diverted flight with a valid gate departure delay remains eligible for both delay tasks. An unknown cancellation flag excludes the flight from all three targets. Kaggle has no announcement timestamp, so present cancellation predictions as retrospective schedule-level risk. Present both delay predictions as conditional on the flight operating.

The raw audit found 1,496 canceled flights with a recorded delay. The fixture covers that case, missing delays, the 14/15 threshold, a negative delay, diversion, an unknown cancellation flag, and local-date split boundaries. [Schedule data contract](SCHEDULE_DATA_CONTRACT.md) · [Kaggle data audit](KAGGLE_DATA_AUDIT.md)

## 4. Sources and feature sets

| Source | Current or planned use | Verify before use |
| --- | --- | --- |
| [Patrickzel Flight Delay and Cancellation Dataset](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) | Kaggle v7 is Set A's schedule and outcome source. It is a sample of BTS records. | Use the audited CSV member `flights_sample_3m.csv`. Record the source revision and observed checksum. Treat its coverage as a sample for operational counts. |
| [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ) | Full monthly records for traffic counts and rolling route, airport, and carrier features in Set C. Keep the Kaggle flight cohort for matched A–C comparisons. | Verify monthly coverage, sampling differences, compatible identifiers, matching rates, and whether individual timestamps or outcomes support point-in-time reconstruction. |
| [Arimancy airport reference and weather tables](https://huggingface.co/datasets/Arimancy/bts-flights-weather) | Airport-to-IANA-zone crosswalk already used by Set A. Use airport/station metadata and source observations for Set B after an availability audit. | Attribute Arimancy under CC BY 4.0. Use the crosswalk and check weather timestamps, station matching, units, quality flags, and hourly aggregation or imputation. |
| [NOAA Global Hourly / ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) | Primary archive for source weather observations and timestamps where needed for Set B. | Verify source coverage and availability by station. Retain observation timestamp and the reporting timestamp when available. |
| [OPM federal holidays](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) | Historical U.S. holiday indicators for Set C. | Check both actual and observed dates for 2019–2023 and define which indicators use origin-local date. |
| [FAA performance data](https://www.faa.gov/about/office_org/headquarters_offices/ato/service_units/systemops/perf_analysis/perf_data) and [FAA aircraft registry](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download) | Optional Set D for traffic or historically valid aircraft metadata. | Establish access, effective dates, coverage, and what was known by the cutoff. Record why an optional source is omitted if it fails. See [the BTS and Set D decision](BTS_AND_SET_D_DECISION.md). |

| Set | Increment | How to compare |
| --- | --- | --- |
| **A** | Scheduled carrier, airports, departure time, duration, and distance. Additional schedule-derived columns require an allowlist update. | Train and measure all three tasks on the documented schedule-only baseline. |
| **B** | A plus airport metadata and cutoff-safe weather at both ends of the route. | Preserve the same eligible flights, including those missing weather, and compare to A. |
| **C** | B plus holiday indicators, scheduled traffic, and cutoff-safe rolling statistics. | Preserve the same eligible flights and compare to A and B. |
| **D, optional** | C plus historically valid FAA or aircraft attributes. | Compare C and D on the same covered subset and report its coverage relative to the full cohort. |

### Availability and leakage rules

- For weather, left join the latest eligible origin and destination observation using backward as-of joins against the departure cutoff. Use actual report availability when known. An hourly bucket start alone does not establish feature availability. Require a completed bucket for bucket-wide statistics and test any documented conservative reporting lag when actual availability is unknown.
- Audit prejoined or imputed weather fields for future observations. Retain weather age, missingness, and stale flags. Report matched coverage by airport and month. Keep a validated missing-weather path or an evaluated Set A fallback.
- Use full BTS records for scheduled traffic and historical disruption statistics. Build histories before training subsampling and carry them across month boundaries. Define trailing windows and minimum sample counts on development data. Use completed outcomes that were available by the focal cutoff. If the source cannot establish availability, omit that feature or document and test a defensible lag.
- Use prior-leg or aircraft features only with a historically valid aircraft assignment and an available completed event as of cutoff. A final aircraft assignment, realized flight times, reported delay causes, diversion, labels, and cancellation reasons stay outside current-flight model inputs.
- Record version, checksum, download instructions, terms, time coverage, feature definitions, and exclusions for every source. Raw data, credentials, generated tables, and model binaries stay outside Git.

## 5. Unified delivery roadmap

The original six-week plan uses two three-week sprints measured from kickoff. The table shows implementation order and gates rather than calendar deadlines. Start dependent work only after the upstream output passes its acceptance checks. Experiment design, source exploration, and demo scaffolding can advance in parallel where they do not require a frozen dataset.

| Sprint and work package | Deliverable and acceptance |
| --- | --- |
| **Sprint 1 · Foundation · Complete** | CI, audited Kaggle source, fixed study windows, data contract, evaluation protocol, and synthetic fixture with passing checks. |
| **Sprint 1 · Set A features · Complete** | Reproducible ZIP ingestion and normalized monthly schedule features with unique keys, UTC cutoff, split counts, and one documented exclusion. |
| **Sprint 1 · Publish Set A labels · Next, #12** | Run the label builder against real staged data. Publish matched feature/label partitions, a manifest, and a development loading example. Demonstrate that all three tasks have usable 2019–2022 labels. |
| **Sprint 1 · Schedule-only baselines** | Implement training and evaluation entry points for all three tasks. Run a small smoke test and produce reproducible validation metrics and a run manifest for the real Set A data. |
| **Sprint 1 · Enriched features and boosted pilot** | Build B and C, pass point-in-time checks, record coverage, and run CatBoost, LightGBM, and XGBoost on development data. Produce a matched A–C validation comparison or document the remaining enrichment blocker. |
| **Sprint 2 · Tune and freeze** | Complete coverage and compatibility audits, select model configurations using 2022 data, resolve whether D is viable, and freeze the experiment before final scoring. |
| **Sprint 2 · Final evaluation and explanations** | Score the frozen January–August 2023 holdout once for the planned comparison. Archive predictions, report subgroup results and data limitations, and generate SHAP examples. Document reasons for any later rerun. |
| **Sprint 2 · Demo and submission** | Deliver versioned inference, a working Streamlit historical replay, setup and data acquisition instructions, final report, figures, slides, and a clean-checkout reproducibility check. |

### Next issue implementation checklist

- [ ] Use the merged `main` and a dedicated issue branch. Inspect the staged Kaggle schema, the existing Set A feature partitions, and the data contract. Reuse the current flight key implementation.
- [ ] Map normalized outcomes into typed labels one month at a time. Join to retained feature keys so reported Set A exclusions stay excluded. Treat conflicting duplicate sources and missing or extra IDs as explicit validation failures unless an existing exclusion accounts for the row.
- [ ] Preserve nulls and separate feature and label schemas. Cover cancellation with a recorded delay, missing or invalid values, early departure, diversion, exact 14/15-minute cases, and one-to-one join failures using synthetic tests.
- [ ] Verify matched key counts and partitions on the full audited archive. Reconcile with 2,999,999 expected feature rows for the known snapshot and explain any discrepancy. Keep the output version distinct from the already published feature-only build.
- [ ] Write the dataset manifest with source versions and checksums, schema and types, feature allowlist, split ranges and row counts, exclusions, task eligibility counts, and build information.
- [ ] Document a loading path that reads only `train` and `validation` by default. Keep the 2023 holdout separate and preserve it for the frozen comparison. Include a clean-checkout run and small fixture in the verification notes.

## 6. Training and evaluation protocol

### Model plan

| Task | Baselines | Boosted models | Primary metric |
| --- | --- | --- | --- |
| Cancellation | Training prevalence for probability scores, majority class for hard decisions, and L2 logistic regression | CatBoost, LightGBM, and XGBoost | Average precision (AP) |
| Delay of at least 15 minutes | Task-specific prevalence and majority class, and L2 logistic regression | CatBoost, LightGBM, and XGBoost | AP |
| Nonnegative delay minutes | Training median and ordinary least-squares regression | CatBoost, LightGBM, and XGBoost | Mean absolute error (MAE) in minutes |

Use `C=1` and natural prevalence for the initial logistic regressions. For the linear baselines, use one-hot encoding that tolerates unseen categories, training-only median imputation and scaling, and a documented rule for numeric columns with no finite training values. Use squared-error objectives for conditional-mean regression comparisons and clip predictions at zero. Report the median baseline as the MAE reference. The study proposes four methods: logistic or linear regression, CatBoost, LightGBM, and XGBoost. All three boosted families run through the same workflow, feature sets, and tuning budget. Optuna, MLflow, and a broader search are optional after the core results reproduce.

### Development and freeze

1. Fit preprocessing, class statistics, and models on 2019–2021. Use forward-chaining inside training if more development folds are needed. Audit outcome availability near fitting boundaries and record exclusions or limitations.
2. Use January–June 2022 to select candidate settings by AP or MAE. Use July–September to fit a sigmoid calibrator when there are enough positive and negative examples.
3. Use October–December 2022 to choose calibrated or raw probabilities by Brier score and choose the highest-F1 threshold for each classifier. Resolve ties with the higher threshold. If threshold selection lacks both classes, use 0.5 and record the limitation. Keep calibration and thresholds paired to the model that produced the development scores.
4. Freeze the code commit, dataset version and flight IDs or partition manifests, feature allowlist, preprocessing, hyperparameters, seed, sampling and class weights, calibration, thresholds, metrics, and subgroup definitions. Keep the final holdout at natural prevalence. Do not use 2023 outcomes to set parameters or choose reporting slices.
5. Score January–August 2023 under the frozen protocol. Earlier events may enter later cutoff-safe history only through the already fixed feature policy. Archive predictions and distinguish development tables from final results.

### Results and explanations

- **Classification:** Report AP, ROC-AUC, Brier score, eligible count, positive prevalence, precision-recall curves, calibration plots, and precision, recall, F1, and confusion matrices at frozen thresholds. Mark metrics unavailable for slices without the required classes.
- **Regression:** Report MAE, RMSE, R², signed residuals, and MAE by observed delay severity. Include counts and units.
- **Ablation and robustness:** Compare A–C on the same eligible flight IDs within each task. Keep documented tuning budgets and show airport, month or season, period, and missing-weather slices where sample sizes support interpretation. Discuss pandemic-era shifts as a training-data observation. Keep 2022 and 2023 results distinct.
- **SHAP:** Produce global summaries and representative local explanations for the selected boosted models. Include ordinary flights, severe delays, cancellation cases, and model errors where appropriate. Specify the explained model output and interpret contributions as associations.

[Baseline and evaluation protocol](BASELINE_EVALUATION_PROTOCOL.md)

## 7. Demo and final deliverables

- **Inference:** Load a validated historical feature row and the saved preprocessing and model artifacts. Produce cancellation probability, conditional 15-minute delay probability, conditional nonnegative delay minutes, and a model version. Use the recorded missing-weather policy and expose which path was used.
- **Streamlit:** Look up a historical flight by a supported identifier. Display departure time, prediction cutoff, weather status, predictions, and a local explanation. Handle unknown IDs and missing inputs. Verify representative ordinary, delayed, canceled, and weather-missing cases and record measured latency.
- **Reproducibility:** Provide pinned input revisions or checksums, install and acquisition commands, dataset and experiment manifests, expected outputs for a fixture, and a small end-to-end workflow from a clean checkout.
- **Submission:** Include final methods, source limitations, model metrics, A–C feature comparisons, a decision on optional D, subgroup results, calibration and SHAP figures, demo instructions, and presentation slides.

The project is complete when a reviewer can reproduce a small end-to-end run, trace the final scores to frozen artifacts and eligible cohorts, and replay a historical prediction in the demo.

## 8. Repository map and working commands

| Path | Role |
| --- | --- |
| `src/flight_delay_prediction/__main__.py` | Existing CLI commands `check-config`, `ingest-kaggle`, and `build-set-a` |
| `src/flight_delay_prediction/data/{study,kaggle,schedule,fixture}.py` | Current study config, raw ingestion, schedule feature builder, and synthetic reader |
| `configs/data/study.toml` | Canonical forecast lead time and chronological split windows |
| `tests/data/` and `tests/fixtures/data_contract/` | Current tests and synthetic feature/label examples |
| `src/flight_delay_prediction/{features,models,evaluation}/` and `configs/models/` | Package scaffolds for enrichment, modeling, evaluation, and experiment settings |
| `app/`, `reports/`, `notebooks/` | Demo, figures and results, and exploratory work |
| `data/` and `artifacts/` | Git-ignored raw inputs, generated Parquet files, training outputs, and model artifacts |

Run from the repository root using Python 3.14.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
python -m flight_delay_prediction check-config
python -m unittest discover -s tests -v
```

Place Kaggle v7 at `data/raw/kaggle/flights_sample_3m-v7.zip`. Download the Arimancy airport reference from the pinned revision below. Use new output directories for reruns.

```sh
mkdir -p data/raw/arimancy
curl -fL 'https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/417479c/airports_reference.parquet' \
  -o data/raw/arimancy/airports_reference.parquet

python -m flight_delay_prediction ingest-kaggle \
  --archive data/raw/kaggle/flights_sample_3m-v7.zip \
  --output data/staged/kaggle-v7

python -m flight_delay_prediction build-set-a \
  --staged data/staged/kaggle-v7 \
  --airports data/raw/arimancy/airports_reference.parquet \
  --output data/processed/set-a-v1
```

| Audited input | SHA-256 |
| --- | --- |
| Downloaded Kaggle v7 ZIP used locally | `4f547366fb54979a70ccdcd31251b86e67ce875b4466bfcdfd7fbe79fc12064a` |
| Kaggle CSV member | `66c338ff6c99db352ceee1af0d3e41329cf466c1c203abee52aec1dc56fe7dc4` |
| Pinned Arimancy airport reference | `a8110b7368a8f84637e10b839adfd1a88b1b4b6789e0c398cc496754ac9fe823` |

Check `data/staged/kaggle-v7/ingest_report.json`, `data/processed/set-a-v1/schedule_report.json`, and `data/processed/set-a-v1/excluded_rows.csv` against the expected counts above. Detailed runbooks are available for [Kaggle ingestion](KAGGLE_INGESTION.md) and [Set A schedule features](SET_A_SCHEDULE.md).

## 9. Collaboration and continuation

Use this plan as the shared backlog. Assign work by issue as people are available. Start from the current default branch, keep one reviewable change per PR, and link issues in the PR description. Record the verification command and evidence for each handoff. Update the contract and protocol together if a change affects target definitions, cutoff rules, feature membership, or split dates.

To continue from this handoff, check the current GitHub issues and the [project overview](PROJECT_OVERVIEW.md) first. Reuse the existing data modules and genuine fixture cases. Treat the status date as a snapshot and confirm newer work before replacing anything.

## 10. Research references

- Rebollo and Balakrishnan on temporal and network departure-delay prediction. [Transportation Research Part C](https://doi.org/10.1016/j.trc.2014.04.007)
- Choi et al. on weather-based airline delay prediction and class imbalance. [IEEE DASC](https://doi.org/10.1109/DASC.2016.7777956)
- The proposed boosting methods, all three required. [CatBoost](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), [LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), [XGBoost](https://doi.org/10.1145/2939672.2939785)
- Lundberg and Lee on model attribution. [SHAP](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
- Saito and Rehmsmeier on precision-recall evaluation for imbalanced classes. [PLOS ONE](https://doi.org/10.1371/journal.pone.0118432)
