# Feature Set A versus B

This compares schedule-only Set A with Set A plus cutoff-safe weather and airport metadata (Set B) for CatBoost, LightGBM, and XGBoost. Both runs use the same flights, the same seed, the same Optuna budget (12 trials per family, 300,000 tuning rows), and the same January–June 2022 selection window. Only the inputs differ. Neither run reads the 2023 holdout.

## Run

Build [Set A](SET_A_SCHEDULE.md), the [labels](SET_A_LABELS.md), the [Set A boosted run](SET_A_BOOSTED.md), and [Set B](SET_B_WEATHER.md) first.

```sh
python -m flight_delay_prediction train-boosted \
  --features data/processed/set-a-v1 \
  --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 \
  --baselines artifacts/baselines-set-a-v1 \
  --output artifacts/boosted-set-b-v1-lag0 \
  --trials 12 --tune-rows 300000 --seed 42
```

```sh
python -m flight_delay_prediction compare-runs \
  --a artifacts/boosted-set-a-v1 \
  --b artifacts/boosted-set-b-v1-lag0 \
  --output artifacts/compare-a-b-lag0 \
  --bootstrap 100 --seed 42
```

`--weather-features` adds the Set B model inputs (airport coordinates and elevation, 20 weather variables per route end, and the age, missing, and stale flags) as numeric columns. Missing weather stays missing. `compare-runs` checks that both runs scored identical flights, then reports B minus A per task, family, and window. The 95% interval resamples whole service days, because flights on one day share weather and operations. It is computed for July–December 2022 only, the window that played no part in choosing settings. Training Set B took about 30 minutes on a 10-core laptop.

## Results on July–December 2022

Models fit on 2019–2021. AP for the two classifiers (higher is better) and MAE in minutes for regression (lower is better). The interval is for the difference.

| Task | Family | Set A | Set B | Difference | 95% interval |
| --- | --- | ---: | ---: | ---: | --- |
| Cancellation AP | CatBoost | 0.0335 | 0.1256 | +0.0921 | +0.0396 to +0.1327 |
| | LightGBM | 0.0328 | 0.1268 | +0.0940 | +0.0469 to +0.1432 |
| | XGBoost | 0.0327 | 0.1159 | +0.0832 | +0.0299 to +0.1644 |
| Delay ≥ 15 min AP | CatBoost | 0.3528 | 0.4019 | +0.0491 | +0.0393 to +0.0589 |
| | LightGBM | 0.3481 | 0.3963 | +0.0481 | +0.0389 to +0.0565 |
| | XGBoost | 0.3471 | 0.3986 | +0.0515 | +0.0444 to +0.0613 |
| Delay minutes MAE | CatBoost | 19.06 | 18.55 | -0.51 | -0.64 to -0.35 |
| | LightGBM | 19.10 | 18.55 | -0.55 | -0.70 to -0.41 |
| | XGBoost | 19.10 | 18.58 | -0.51 | -0.66 to -0.41 |

For reference, the cancellation prevalence in this window is 2.16% and the delay prevalence 20.9%. The training median has MAE 15.05 minutes, so the squared-error regressors still do not beat the median on MAE.

## Is the gain a timing artifact?

The source records when each weather report was observed, not when it was published. If reports were published later than their timestamps, Set B could be reading information that did not exist at the cutoff. To test this, Set B was rebuilt with a 30-minute report lag and LightGBM was retrained with the same budget:

| Task (LightGBM, July–December 2022) | Lag 0 | Lag 30 |
| --- | ---: | ---: |
| Cancellation AP | 0.1268 | 0.1271 |
| Delay ≥ 15 min AP | 0.3963 | 0.3973 |
| Delay minutes MAE | 18.55 | 18.59 |

The gain does not shrink when every report is assumed to arrive half an hour late, which argues against a timing artifact. It does not prove the weather was public at the cutoff, since the true publication delay is unknown.

## Reading the results

- **Weather matters most for cancellation.** AP rises about fourfold, from 0.033 to roughly 0.12. Cancellations cluster in storms, so low visibility, low ceilings, and snow at the origin are strong signals. The absolute level is still low because cancellations are rare, so most flagged flights are not canceled.
- **Delay classification improves by about 0.05 AP** (from 0.35 to 0.40) and **regression MAE by about 0.5 minutes**. All nine family and task intervals exclude zero.
- **The families stay close.** The gap between boosted families is small compared with the gain from the new inputs, so features matter more than the choice of model.
- **Limits.** One validation year, one split, and the gain by month and airport is not yet shown. Set C (holidays, traffic, rolling statistics) is next in the A to C comparison.
