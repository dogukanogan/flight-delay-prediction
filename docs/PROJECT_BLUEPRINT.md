# Flight Delay Prediction Project Blueprint

**Course:** CENG 480  
**Team:** Doğukan Ogan and Oğuz Arda Orhan

## 1. Project goal

Build a reproducible, explainable machine learning prototype for U.S. domestic flights scheduled from January 2019 through August 2023. For each flight, use information available 60 minutes before its scheduled departure to estimate cancellation risk, the probability of a departure delay of at least 15 minutes if the flight operates, and expected nonnegative departure delay in minutes if it operates.

The main research question is whether airport metadata, observed weather, calendar effects, and recent operations improve predictions over flight schedules alone. A secondary question is where the models perform well or poorly across airports, seasons, and years. FAA traffic and dated aircraft data are optional extensions. The final interface will replay historical flights for an academic demonstration.

## 2. Prediction contract

Set `cutoff_utc = scheduled_departure_utc - 60 minutes`. Each row represents one reported scheduled flight leg. Use the origin-local flight service date for study-period and split assignment. Convert timestamps to UTC for feature availability and joins.

| Task | Eligible flights | Target | Output |
| --- | --- | --- | --- |
| Cancellation | Eligible scheduled flights with a valid cancellation flag | Reported cancellation flag | Probability from 0 to 1 |
| Delay classification | Operated flights with valid departure-delay minutes | 1 for departure delay of 15 minutes or more | Probability conditional on operation |
| Delay regression | Same operated-flight cohort | Maximum of zero and signed departure-delay minutes | Expected nonnegative minutes conditional on operation |

Keep outcomes from canceled flights out of both delay tasks. A missing label stays missing. Verify whether diverted flights with valid gate-departure data meet the operated-flight definition and document the chosen rule before training. If cancellation announcement timestamps are unavailable, report cancellation as retrospective schedule-level risk. If reliable timestamps are available, define any still-active-at-cutoff analysis as a distinct cohort and record its exclusions.

## 3. Data sources

| Source | Use | First audit |
| --- | --- | --- |
| [Patrickzel Flight Delay and Cancellation Dataset](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) | Starting source for schedules, routes, and outcomes | Verify actual month coverage, sampling, carrier identifiers, target fields, and dataset terms |
| [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ) | Field definitions and complementary records or replacement source | Validate comparable populations, key compatibility, and completeness before using it for traffic counts or aircraft histories |
| [Arimancy airport weather and reference tables](https://huggingface.co/datasets/Arimancy/bts-flights-weather) and [NOAA Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) | Weather observations, station mapping, and airport metadata | Verify airport-to-station mapping, timestamps, units, quality flags, and weather coverage. Attribute Arimancy under CC BY 4.0 |
| [OPM federal holidays](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) | Historical U.S. holiday and observed-date reference | Verify the holiday rules and dates used for 2019–2023 |
| [FAA performance data](https://www.faa.gov/about/office_org/headquarters_offices/ato/service_units/systemops/perf_analysis/perf_data) and [FAA aircraft registry](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download) | Optional traffic and aircraft attributes | Establish historical coverage, access, effective dates, and whether each value was available by the cutoff |

For each input, record the provider, snapshot date and version, covered months, files and checksums, retrieval instructions, terms, and known gaps. Profile flight rows by month, airport, and carrier. Choose a single canonical flight source for each purpose and reconcile any overlap before joining. If the Kaggle data is sampled, use full BTS history where needed for defensible congestion and rolling features, or report which history features were omitted. Keep downloaded files and credentials outside Git and publish acquisition instructions and small synthetic fixtures.

## 4. Data pipeline and feature availability

| Stage | Implementation | Acceptance evidence |
| --- | --- | --- |
| Ingest | Load source snapshots into typed monthly Parquet partitions. Normalize codes, date fields, timestamp units, and missing value markers. | Source manifest and counts by partition |
| Build flight spine | Derive a stable flight ID using service date, operating carrier, flight number, origin, destination, and scheduled local departure where supported. Resolve repeated records and quarantine ambiguous collisions. | Unique keys, duplicate audit, and exclusion counts |
| Create labels | Create a separate table keyed by flight ID with eligibility flags, outcomes, and label provenance. Audit missing and conflicting values. | Cohort counts and tests for canceled, operated, missing, and 14/15-minute cases |
| Resolve time | Use airport time zones to convert local schedules to UTC. Handle valid midnight rollovers and document how unresolved daylight-saving times are quarantined. | Tests for cross-zone flights, midnight, daylight-saving transitions, and split boundaries |
| Join sources | Left join reference data and choose the latest eligible observation at the origin and destination using backward as-of joins. | One row per flight, coverage by airport and month, and a zero-future-joins audit |
| Build features | Generate schedule, weather, holiday, and past operations inputs. Attach availability provenance and lag or missingness flags. | Feature allowlists, availability tests, and reports on coverage and missingness |
| Publish dataset | Export partitioned feature and label tables, a split manifest, dictionaries, and a small model-ready fixture. Keep preprocessing of model inputs in the modeling pipeline. | Jointly reviewed data contract, reproducible build, and recorded dataset version |

For weather, use the actual observation timestamp and a reporting timestamp when available. An hourly bucket may begin before the underlying report, so use a completed bucket for bucket-wide summaries and require the report to be available by the cutoff. When reporting time is unknown, use a documented conservative lag and run a sensitivity check. Use weather at both airports as of the departure cutoff. Audit any vendor imputation for future data before using it. Retain missing and stale flags and report fallback coverage.

For rolling airport, route, and carrier features, start with trailing counts and delay rates with documented windows, minimum sample sizes, and missing-history handling. Use completed events only if the relevant outcome was available by the focal cutoff. Build histories before any training subsampling and carry past state across month boundaries. Use only completed prior legs that can be linked to an aircraft assignment known at the cutoff. If old datasets contain final aircraft assignments or operations reports without defensible availability times, leave those fields out and document the source limitation.

Keep actual departure and arrival times, final aircraft assignments, realized outcomes, cancellation reason, and reported delay causes out of current-flight features. Historical event timestamps and outcomes can feed audited aggregates under the availability rules. Use feature allowlists so joins and future schema changes cannot silently expose labels or identifiers to a model.

## 5. Feature sets and model comparisons

| Set | Inputs |
| --- | --- |
| A | Schedule only. Carrier, origin, destination, route, schedule time, weekday, month, and scheduled duration or distance if available |
| B | A plus airport reference attributes and cutoff-safe weather such as wind, visibility, precipitation, and weather availability flags |
| C | B plus holiday indicators and cutoff-safe historical operational features such as scheduled airport traffic and recent route or carrier delay rates |
| D | C plus FAA traffic or dated aircraft attributes that pass the availability and coverage audit |

Compare A through C on the same eligible flight IDs for each prediction task. Keep flights with missing enrichment and track missingness. If D applies to a subset, compare C and D on that same subset and report its coverage. Use fixed split membership, tuning budgets, and evaluation rules within each comparison. Distinguish differences across algorithms from differences across feature sets.

| Task | Baselines | Model candidates | Primary comparison |
| --- | --- | --- | --- |
| Cancellation | Training prevalence and majority decision, logistic regression | CatBoost, XGBoost, LightGBM | Average precision |
| Delay classification | Training prevalence and majority decision, logistic regression | CatBoost, XGBoost, LightGBM | Average precision with the precision and recall tradeoff shown |
| Delay regression | Training median and simple linear regression | CatBoost, XGBoost, LightGBM | MAE, with RMSE used to check sensitivity to severe errors |

The proposal requires baselines and at least two boosted-tree approaches for all three tasks. Start with CatBoost and LightGBM and add XGBoost when the core comparisons are reproducible. Use squared-error regression where supported for a conditional mean comparison. Clip regression outputs at zero consistently and document the policy. Interpret the median baseline as an MAE reference. Log any objective or model-family substitutions. Use a small fixed search first and expand with Optuna if the compute budget permits.

## 6. Validation and final evaluation

| Split | Scheduled service dates | Purpose |
| --- | --- | --- |
| Training | January 2019 through December 2021 | Fit preprocessing, baselines, and models. Use forward-chaining inside training where useful |
| Validation | January through December 2022 | Choose configurations, calibrate probabilities, and select thresholds |
| Test | January through August 2023 | Run the frozen comparative evaluation at natural prevalence |

Fit imputation, encoding, class weights, and other learned transformations on the fitting data for each split or fold. Use chronological subdivisions of 2022 where feasible to keep tuning, calibration, and threshold choice from relying on the same predictions. Record exact dates and any small-class limitation. Exclude training or validation outcomes that arrive beyond their declared fitting boundary where necessary, and record counts. During historical replay, earlier validation or test events may contribute observable history to later cutoffs without fitting parameters or changing settings on test labels.

- **Classifications:** Record prevalence, sample size, average precision, ROC-AUC, Brier score, a calibration plot, precision, recall, F1, and a confusion matrix at the frozen threshold. Include precision-recall curves and a prevalence reference for cancellation. Log the validation threshold rule and resulting precision-recall tradeoff for each classifier.
- **Regression:** Report MAE, RMSE, R², and absolute error by delay-severity band. Include signed residual summaries to show under- or overprediction on long delays.
- **Ablations and slices:** Report out-of-sample performance by feature set and compare major airports, seasons, and years where those splits are available. Include sample size, prevalence where applicable, and missing-weather coverage. Use validation slices for 2022 and clearly distinguish them from test slices for 2023. Describe pandemic-era shifts using the training data and document volatility in small slices.
- **Explanations:** Produce SHAP global summaries and representative local cases for the selected boosted models. Include typical, severe-delay, cancellation, and error cases where supported. Explain the model output scale and interpret feature contributions as model associations.
- **Freeze:** Record code commit, data version, eligible flights, model settings, seeds, metrics, calibration, and thresholds before scoring the 2023 holdout. Archive scored test predictions and record any rerun and its reason.

## 7. Implementation and deliverables

Use Python with DuckDB or Polars for monthly transformations, Parquet for data, scikit-learn for baselines and evaluation, the planned boosting libraries for models, SHAP for explanations, and Streamlit for the historical demo. Keep reusable transformations and training logic in modules with runnable entry points. Use notebooks for exploration and figures. A versioned run manifest can track experiments, with MLflow optional.

The paths below are planned locations for the implementation.

| Location | Contents |
| --- | --- |
| `src/data/`, `src/features/`, `tests/data/` | Acquisition and processing entry points, cutoff-safe transforms, and data checks |
| `src/models/`, `src/evaluation/`, `tests/models/` | Training, inference, metrics, model validation, and explanations |
| `configs/data/`, `configs/models/` | Source settings, feature sets, split definitions, and experiment configurations |
| `app/` | Streamlit historical flight view and prediction service |
| `docs/`, `reports/` | Acquisition guide, data dictionary, runbook, metrics, figures, final report, and presentation materials |
| Local `data/` and `artifacts/` | Downloaded inputs, generated tables, model files, and scored predictions. Document how to rebuild or retrieve them |

### Shared handoff contract

- A versioned dataset contains a unique `flight_id`, local service date, scheduled departure and cutoff in UTC, split, and named feature columns. Model input files and label files are separate. Eligibility flags and outcomes live with labels. Date, split, and ID are metadata unless explicitly designated in a feature allowlist.
- The dataset manifest lists schemas, units, nullability, feature group membership, availability rules, exclusions, date ranges, row counts, and a fixture usable with a small local run.
- The prediction service accepts a validated historical feature row and returns the two probabilities, nonnegative delay minutes, and a model version. If explanations are available, it also returns short feature-contribution data with the output scale noted. The app displays the cutoff, missing-data status, and conditional meaning of delay outputs. If weather is unavailable, it uses the validated missing-weather path or separately evaluated schedule-only fallback and identifies that path.
- The demo can look up a known historical case, handle an unknown ID and missing inputs, display all three outputs, and show a representative explanation. Test startup and response time on a fresh setup. Record machine and measured latency for a small case list.

## 8. Ownership and milestones

See [Doğukan’s work plan](TASKS_DOGUKAN.md) and [Oğuz’s work plan](TASKS_OGUZ.md) for individual checklists. Doğukan owns data, features, and reproducibility of the dataset. Oğuz owns models, evaluation, and reproducibility of the results. Each reviews the counterpart's handoffs. The week numbers are relative to kickoff.

| Week | Doğukan | Oğuz | Milestone |
| --- | --- | --- | --- |
| 1 | D1. Audit sources and draft the data contract | O1. Design experiments and build fixture-based checks | M1. Agree on labels, splits, schema, and the kickoff fixture |
| 2 | D2. Build the flight spine, labels, and schedule dataset | O2. Run three baseline tasks on Set A | M2. Reproduce schedule-only baselines on training and validation data |
| 3 | D3. Add time-safe weather, airport, holiday, and operations features | O3. Implement boosted models and pilot the comparisons | M3. Review dataset coverage and freeze A–C membership |
| 4 | D4. Complete data QA, optional-source audit, and historical lookup | O4. Tune and calibrate on validation data, then freeze model choices | M4. Sign off data and model manifests before test scoring |
| 5 | D5. Build the historical replay UI and draft data methods | O5. Score the holdout, produce explanations, and wire inference into the demo | M5. Review final results and demonstrate a historical case |
| 6 | D6. Verify clean rebuild, lead release assembly, and present data methods | O6. Verify reproducible results, finalize slides, and present modeling results | M6. Submit reproducible code, results, report, and demo |

Open one GitHub pull request per reviewable deliverable and request the other contributor's review for handoffs. Where ownership meets, use the published schema and fixture to unblock parallel work. Record approved changes to labels, scope, feature availability, or evaluation in the relevant pull request and update the contract and both plans when affected.

## 9. Risks and decisions

| Risk | Action and owner |
| --- | --- |
| Sparse or sampled flight history | Doğukan checks month and route coverage against BTS and documents limits before enabling rolling features |
| Sparse or late weather | Doğukan audits timestamps, joins, and staleness. Oğuz measures weather-missing performance and the fallback |
| Rare cancellations | Oğuz preserves test prevalence, uses validation for weighting and thresholds, and reports AP and counts |
| Expensive training | Doğukan partitions processing by month. Oğuz reduces the tuning grid or training sample with a fixed selection rule and keeps the full final comparison cohort |
| Pandemic and airport shifts | Oğuz reports period and airport slices. Both interpret coverage and error patterns |
| Missing FAA or aircraft provenance | Doğukan documents coverage or access limits. Both decide by M4 whether D is viable |
| Deadline pressure | Finish all three tasks, core feature sets A–C, baselines, two boosted families, explanations, and the demo first. Defer D, a third boosted family, and expanded tuning as needed |

Before M2, agree on the canonical flight source, flight ID, and diverted-flight rule. Before M3, record weather lag and staleness rules, history windows and minimum counts, and whether prior-leg features can be supported. Before M4, record model inclusion, optional sources, metrics and threshold rules, and the final test protocol. If the course deadline compresses the schedule, preserve these handoffs in order.

## 10. Completion criteria

- A teammate can follow the runbook from a clean checkout to rebuild the data and at least a small end-to-end run.
- Label cohorts, point-in-time joins, source coverage, split boundaries, and missing-data behavior are checked and documented.
- Each task has baselines and at least two boosted-tree approaches, with A–C ablations and a documented decision on D.
- The final results use the frozen 2023 holdout. The report covers metrics, calibration, feature ablations, performance slices, limitations, and SHAP examples.
- The Streamlit demo can replay representative historical flights and present the three predictions with clear semantics.
- Both teammates sign off on the source code, acquisition instructions, configurations, experiment results, report, and presentation. Project success is defined by reproducible evaluation and a working prototype.

## 11. Research references

- Rebollo and Balakrishnan on temporal and network departure-delay prediction. [Transportation Research Part C](https://doi.org/10.1016/j.trc.2014.04.007)
- Choi et al. on weather-based delay prediction and class imbalance. [IEEE DASC](https://doi.org/10.1109/DASC.2016.7777956)
- The proposed boosting methods. [XGBoost](https://doi.org/10.1145/2939672.2939785), [LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), [CatBoost](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
- Lundberg and Lee on feature attribution. [SHAP](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
- Saito and Rehmsmeier on precision-recall evaluation for imbalanced classes. [PLOS ONE](https://doi.org/10.1371/journal.pone.0118432)
