# Project Overview

CENG 480 project by Doğukan Ogan and Oğuz Arda Orhan. **The study is complete.**

## Problem

For a U.S. domestic flight, predict 60 minutes before scheduled departure, using only information
available at that moment:

| Task | Target | Eligible flights | Primary metric |
| --- | --- | --- | --- |
| Cancellation | Is the flight canceled? | All scheduled flights | Average precision (AP) |
| Delay classification | Departure delay of at least 15 minutes | Operated flights | AP |
| Delay regression | Departure delay minutes, clipped at zero | Operated flights | Mean absolute error (MAE) |

## Data and split

The study flights are the 3,000,000-row Kaggle sample (January 2019 to August 2023) with
airport and weather tables from Arimancy. History features use all 29.4 million BTS records.

| Split | Dates | Flights |
| --- | --- | ---: |
| Train | 2019–2021 | 1,848,655 |
| Validation (all choices) | 2022 | 687,860 |
| Test (scored once) | January–August 2023 | 463,484 |

## Feature sets and methods

Nested sets: **A** schedule, **B** + airport weather, **C** + calendar, traffic and recent
outcomes, **D** + the same aircraft's previous flight (delay tasks, linked flights only).
Constant and linear baselines are compared with CatBoost, LightGBM and XGBoost.

## Results on 2023

| Metric | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Cancellation AP | 0.021 | 0.096 | 0.302 | – |
| Delay ≥ 15 min AP | 0.367 | 0.421 | 0.488 | 0.726 |
| Delay MAE (min; median gives 17.37) | 17.27 | 17.21 | 16.63 | 13.21 |

Details: [official results](HOLDOUT_RESULTS.md) and the [report](../reports/paper/main.pdf).
