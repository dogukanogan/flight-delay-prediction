# Project Overview

CENG 480 project by Doğukan Ogan and Oğuz Arda Orhan. Status as of **December 21, 2026**. Repository [dogukanogan/flight-delay-prediction](https://github.com/dogukanogan/flight-delay-prediction).

This page is the single entry point: what the project is, what is already built and measured, what is left, who does it, and in what order. The [project blueprint](PROJECT_BLUEPRINT.md) holds the full data contract and evaluation protocol. The personal plans are [Doğukan's tasks](TASKS_DOGUKAN.md) and [Oğuz's tasks](TASKS_OGUZ.md).

## 1. The problem

For a U.S. domestic flight, predict three things **60 minutes before scheduled departure**, using only information available at that moment:

| Task | Target | Eligible flights | Primary metric |
| --- | --- | --- | --- |
| Cancellation | Is the flight canceled? | All scheduled flights | Average precision (AP) |
| Delay classification | Departure delay of at least 15 minutes | Operated flights only | AP |
| Delay regression | Departure delay in minutes, clipped at zero | Operated flights only | Mean absolute error (MAE) |

The research question is how much airport context, weather, holidays, and recent operations add on top of a schedule-only model. Each richer feature set is compared with the previous one on **exactly the same flights**, so the difference comes from the inputs and not from the cohort.

## 2. Data

| Source | Use | Notes |
| --- | --- | --- |
| Kaggle flight sample, v7 | Flights and outcomes, January 2019 to August 2023 | 3,000,000 rows, a sample of the BTS on-time records. See the [audit](KAGGLE_DATA_AUDIT.md). |
| Arimancy airport reference (CC BY 4.0, revision `417479c`) | Airport time zones, coordinates, elevation, matched weather station | Covers all 380 origins |
| Arimancy hourly airport weather (same revision) | Observed weather at both route ends | Joined on report time, not the hour bucket |
| BTS monthly on-time files | Possible source for rolling statistics | Decision pending in #10 |

After normalization and one excluded daylight-saving edge case, **2,999,999 flights** remain, each with a stable ID `YYYY-MM-DD|carrier|flight_number|origin|destination|HHMM`.

### Chronological split

| Split | Service dates | Flights | Canceled | Delay eligible | Delayed ≥ 15 min |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 2019-01-01 to 2021-12-31 | 1,848,655 | 52,883 | 1,795,772 | 284,393 |
| Validation | 2022-01-01 to 2022-12-31 | 687,860 | 18,448 | 669,412 | 142,683 |
| Test (holdout) | 2023-01-01 to 2023-08-31 | 463,484 | 7,809 | 455,675 | 103,956 |

The 2022 validation year is divided further:

| Window | Role |
| --- | --- |
| January–June 2022 | Hyperparameter selection |
| July–September 2022 | Fit probability calibrators |
| October–December 2022 | Choose calibrated versus raw scores and decision thresholds |
| July–December 2022 | Fair model comparison, since it played no part in tuning |

**The 2023 holdout is scored exactly once, after the experiment is frozen (#2).** No code reads it before then.

## 3. Feature sets

| Set | Inputs | Status |
| --- | --- | --- |
| **A** schedule | Carrier, origin, destination, scheduled departure time, scheduled duration, distance | Done ([guide](SET_A_SCHEDULE.md)) |
| **B** weather and airport | Set A plus airport coordinates and elevation, 20 weather variables at each end, observation age, missing and stale flags | Done ([guide](SET_B_WEATHER.md)) |
| **C** calendar and operations | Set B plus federal holidays, scheduled departures per airport and hour, rolling route and carrier delay and cancellation rates | Open, #3 and #10 |
| **D** aircraft (optional) | Prior-leg and aircraft features | Go or no-go decision in #16 |

Leakage rule: a feature may use a value only if it existed at `cutoff_utc = scheduled_departure_utc − 60 min`. The weather join takes the latest report with `obs_time_utc <= cutoff_utc − lag`, and rebuilding with a 30-minute lag did not reduce the gain, which argues against a timing artifact.

## 4. Methods

| Task | Baselines | Boosted models |
| --- | --- | --- |
| Cancellation | Training prevalence, L2 logistic regression | CatBoost, LightGBM, XGBoost |
| Delay ≥ 15 min | Training prevalence, L2 logistic regression | CatBoost, LightGBM, XGBoost |
| Delay minutes | Training median, ordinary least squares | CatBoost, LightGBM, XGBoost |

All boosted families share one workflow: the same rows, seed 42, and an Optuna TPE search with 12 trials per family and task on 300,000 sampled training rows, scored on January–June 2022, then refit on all training rows. Details are in the [boosted models guide](SET_A_BOOSTED.md).

## 5. Results so far (validation, July–December 2022)

Models fit on 2019–2021. The 2023 holdout has not been touched.

| Task | Baseline | Best Set A | Best Set B | B − A (95% interval) |
| --- | ---: | ---: | ---: | --- |
| Cancellation AP (2.16% positive) | 0.0327 (logistic) | 0.0335 (CatBoost) | 0.1268 (LightGBM) | about +0.09, every family excludes zero |
| Delay ≥ 15 min AP (20.9% positive) | 0.3323 (logistic) | 0.3528 (CatBoost) | 0.4019 (CatBoost) | about +0.05, every family excludes zero |
| Delay minutes MAE | 15.05 (median) | 19.06 (CatBoost) | 18.55 (CatBoost, LightGBM) | about −0.5 min |

What this says:

- **Weather is the biggest gain so far.** Cancellation AP rises about fourfold, and delay AP by 0.05.
- **Boosted families are close to each other.** Features matter more than the choice of family.
- **Regression still loses to the median on MAE**, because squared-error models predict the mean of a right-skewed delay. An absolute-error objective is a candidate to try before the freeze.

Full tables are in [Set A boosted](SET_A_BOOSTED.md) and [A versus B](FEATURE_SET_COMPARISON.md).

## 6. Completed work

| Issue or PR | What it delivered |
| --- | --- |
| Scaffold, CI, audit, data contract | Package, Python 3.11 CI, Kaggle audit, schedule contract, synthetic fixture |
| Kaggle ingestion | 56 monthly Parquet partitions, zero rejects |
| Set A features and labels | Stable flight IDs, UTC cutoff, splits, matched labels, dataset manifest, development loader |
| Baselines | Prevalence, median, logistic and linear regression, shared metrics |
| #1 | CatBoost, LightGBM, and XGBoost on Set A with Optuna |
| #4 | Set B weather and airport features with a cutoff-safe join |
| #5 | Data sources confirmed with the instructor |
| A versus B comparison | Matched comparison with day-level bootstrap intervals and the lag test |

## 7. Remaining work and owners

| Issue | Work | Owner | Can start now? | Waits for |
| --- | --- | --- | --- | --- |
| [#10](https://github.com/dogukanogan/flight-delay-prediction/issues/10) | Sample sparsity check and BTS decision | Doğukan | Yes | — |
| [#16](https://github.com/dogukanogan/flight-delay-prediction/issues/16) | Set D go or no-go | Doğukan | Yes | — |
| [#3](https://github.com/dogukanogan/flight-delay-prediction/issues/3) | Set C features | Doğukan | Yes, holidays and traffic | #10 for rolling statistics |
| [#2](https://github.com/dogukanogan/flight-delay-prediction/issues/2) | Calibration, thresholds, experiment freeze | Doğukan, Oğuz signs off | After #3 | #3, #16 |
| [#8](https://github.com/dogukanogan/flight-delay-prediction/issues/8) | Holdout scoring, unified table, slices | Doğukan | After #2 | #2 |
| [#11](https://github.com/dogukanogan/flight-delay-prediction/issues/11) | Reproducibility package | Oğuz | Yes | — |
| [#6](https://github.com/dogukanogan/flight-delay-prediction/issues/6) | Inference service and saved artifacts | Oğuz | Yes, on Set B models | Rerun after #2 |
| [#7](https://github.com/dogukanogan/flight-delay-prediction/issues/7) | Streamlit historical replay demo | Oğuz | Yes, on top of #6 | Rerun after #2 |
| [#17](https://github.com/dogukanogan/flight-delay-prediction/issues/17) | Diagnostic figures and SHAP | Oğuz | Yes, on validation predictions | Final rerun after #8 |
| [#15](https://github.com/dogukanogan/flight-delay-prediction/issues/15) | Report draft and slide skeleton | Oğuz | Yes | — |
| [#9](https://github.com/dogukanogan/flight-delay-prediction/issues/9) | Final report, slides, submission archive | Both | At the end | #8, #11, #15, #17 |

### How the split avoids waiting

The critical path is **#10 → #3 → #2 → #8 → #9**. Doğukan owns the head of that chain, so the data and freeze work never waits on anyone. Oğuz owns work that can start today on the existing Set B run and only needs a rerun once frozen artifacts exist.

```mermaid
flowchart LR
  subgraph D[Doğukan]
    I10["#10 BTS decision"] --> I3["#3 Set C"]
    I16["#16 Set D decision"] --> I2
    I3 --> I2["#2 Freeze"]
    I2 --> I8["#8 Holdout scoring"]
  end
  subgraph O[Oğuz]
    I11["#11 Reproducibility"]
    I6["#6 Inference service"] --> I7["#7 Streamlit"]
    I17["#17 Figures and SHAP"]
    I15["#15 Report draft"]
  end
  I2 -. frozen artifacts .-> I6
  I8 -. holdout predictions .-> I17
  I8 --> I9["#9 Final submission, both"]
  I17 --> I9
  I15 --> I9
  I11 --> I9
  I7 --> I9
```

The only hand-offs are:

1. **#2 sign-off:** Oğuz reviews the frozen manifest. This is a short review, not a build step.
2. **Frozen artifacts:** after #2, Oğuz reruns #6 and #7 against the frozen models. His code is already working by then.
3. **Holdout predictions:** after #8, Oğuz reruns the #17 figure script on the archived predictions.

### Avoiding merge conflicts

| Area | Owner |
| --- | --- |
| `src/flight_delay_prediction/data/`, `features/`, `evaluation/`, `models/train_*.py`, `configs/` | Doğukan |
| `src/flight_delay_prediction/models/inference.py`, `app/`, `reports/figures/`, report LaTeX, `requirements.txt` | Oğuz |
| `__main__.py`, `README.md`, `pyproject.toml` | Shared. Add your own subcommand or section and rebase on `main` often. |

If #6 needs `train-boosted` to save fitted models, Oğuz adds a separate save step or a small, clearly scoped flag and tells Doğukan before touching `train_boosted.py`.

## 8. Working rules

- One issue per branch, one reviewable PR per change, `Closes #N` in the PR description. The other person reviews before merging.
- Never read the 2023 holdout before #2 is merged and signed off.
- Each data build and training run writes to a new output directory and records its command, commit, seed, and checksums.
- Any change to targets, cutoff rules, feature membership, or split dates updates the blueprint and the data contract in the same PR.

## 9. Quick start

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m flight_delay_prediction check-config
python -m unittest discover -s tests -v
```

The full rebuild order is: [ingestion](KAGGLE_INGESTION.md) → [Set A](SET_A_SCHEDULE.md) → [labels](SET_A_LABELS.md) → [baselines](SET_A_BASELINES.md) → [Set A boosted](SET_A_BOOSTED.md) → [Set B](SET_B_WEATHER.md) → [A versus B](FEATURE_SET_COMPARISON.md). Raw data and artifacts are Git-ignored and must be downloaded or rebuilt in each checkout.
