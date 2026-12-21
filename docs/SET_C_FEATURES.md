# Set C Calendar, Traffic, and Rolling Features

Set C adds three groups of columns to the [Set A](SET_A_SCHEDULE.md) schedule features, one row per flight, so flight membership stays identical to Set A. Every column is known at the prediction cutoff, 60 minutes before scheduled departure.

## Columns and when each is known

| Group | Columns | Known at the cutoff because |
| --- | --- | --- |
| Calendar | `cal_day_of_week`, `cal_month`, `cal_is_holiday_actual`, `cal_is_holiday_observed`, `cal_days_to_next_holiday`, `cal_days_since_holiday` | They depend only on the origin-local service date. |
| Scheduled traffic | `traffic_origin_deps_pm30`, `traffic_origin_deps_pm180`, `traffic_dest_arrs_pm30` | Airlines publish schedules well ahead. They count other flights scheduled to leave the origin within 30 or 180 minutes of this flight's departure, or to reach the destination within 30 minutes of its arrival. The flight itself is not counted. |
| Rolling statistics | For windows `origin_3h`, `origin_24h`, `carrier_24h`, `route_28d`: `_flights`, `_cancel_rate`, `_delay15_rate`, and for origin windows `_mean_delay_minutes` | They use only flights whose outcome was already known at the cutoff. |

**Holidays.** The 11 federal holidays under 5 U.S.C. 6103 are computed by rule for 2018–2024 (Juneteenth from 2021), not downloaded. A Saturday holiday is observed on Friday and a Sunday holiday on Monday, so `cal_is_holiday_actual` and `cal_is_holiday_observed` differ when a holiday falls on a weekend (for example 2022-01-01 and 2021-12-31). The days-to-next and days-since columns use either date and are capped at 14. Tests pin dates from the OPM list.

**When an outcome is known.** A canceled flight counts as known at its scheduled departure time, which is conservative because a cancellation may be announced earlier. An operated flight counts as known when it departs, taken as the scheduled time plus any positive delay (early departures are treated as on time, which is later). A flight is therefore never known before its own cutoff, so it cannot appear in its own statistics. A window covers outcomes known in the interval (cutoff minus window, cutoff]. The statistics span month and split boundaries: validation flights in January 2022 use December 2021 outcomes.

**Shrunk rates.** The data is a roughly 10% sample of U.S. flights, so many windows hold only a few flights. With a minimum count of 10, the origin 3-hour rates would be missing for 81% of validation flights. Instead each rate is shrunk toward the 2019–2021 rate as if 10 flights at that rate had been added: `(events + 10 × prior) / (flights + 10)`. The window flight count stays as a separate column, so the model can tell a thin window from a busy one. The priors come from the training years only and are written to the report. The strength of 10 and the four windows were fixed in advance, not tuned on validation results.

**Sample counts.** Traffic and rolling counts describe the retained sample, not true volumes. The sample is roughly uniform (2022 has about 57,000 flights a month; 2020 is lower because of the pandemic), so counts are comparable across 2019–2023. They would not carry over to a different sampling rate, and the BTS access decision (#10) would change their scale.

## Build

Build [Set A](SET_A_SCHEDULE.md) and the [labels](SET_A_LABELS.md) first.

```sh
python -m flight_delay_prediction build-set-c \
  --features data/processed/set-a-v1 \
  --labels data/processed/set-a-v2-labels \
  --output data/processed/set-c-v1
```

The default build writes the training and validation splits only. The 2023 rows need 2023 outcomes for their rolling statistics, so they are built only with `--include-holdout`, for the frozen final evaluation. `train-boosted` refuses a Set C build that includes the holdout. A development build is unchanged when the holdout is added, and a test checks this.

| Output | Contents |
| --- | --- |
| `split=NAME/service_month=YYYY-MM/set_c.parquet` | `flight_id` and 23 float columns |
| `set_c_report.json` | Parameters, priors, windows, the share of non-missing values per column, the point-in-time check, and the model input list |

The build recomputes the rolling counts for 2,000 random rows by brute force and stops without publishing if any differs from the vectorized result or uses an outcome after its cutoff.

## Train

```sh
python -m flight_delay_prediction train-boosted \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 \
  --set-c-features data/processed/set-c-v1 \
  --baselines artifacts/baselines-set-a-v1 --output artifacts/boosted-set-c-v1 \
  --trials 12 --tune-rows 300000 --seed 42
```

The run is labelled `C` (A plus B plus Set C). Without `--weather-features` it is labelled `A+C`, which isolates what Set C adds on its own.

## Not done

The issue allows full BTS monthly records if the sample is too sparse. That decision is open (#10). Shrinkage keeps the sample usable, but longer-history and route statistics would be less noisy with the full data.

## Results on July–December 2022

Fit on 2019–2021, same flights, seed, and tuning budget (12 Optuna trials per family) as the [A versus B comparison](FEATURE_SET_COMPARISON.md). Set C here means A plus B plus the 23 Set C columns. The interval is a 95% service-day bootstrap on the difference, computed for the window that did not choose settings.

| Task | Family | Set A | Set B | Set C | C minus B (95% interval) |
| --- | --- | ---: | ---: | ---: | --- |
| Cancellation AP | CatBoost | 0.0335 | 0.1256 | 0.3689 | +0.2432 (+0.1709 to +0.3131) |
| | LightGBM | 0.0328 | 0.1268 | 0.3695 | +0.2427 (+0.1659 to +0.3014) |
| | XGBoost | 0.0327 | 0.1159 | 0.3536 | +0.2377 (+0.1441 to +0.3097) |
| Delay ≥ 15 min AP | CatBoost | 0.3528 | 0.4019 | 0.4608 | +0.0590 (+0.0480 to +0.0698) |
| | LightGBM | 0.3481 | 0.3963 | 0.4586 | +0.0623 (+0.0522 to +0.0759) |
| | XGBoost | 0.3471 | 0.3986 | 0.4551 | +0.0565 (+0.0438 to +0.0689) |
| Delay minutes MAE | CatBoost | 19.06 | 18.55 | 19.05 | +0.50 (+0.30 to +0.65) |
| | LightGBM | 19.10 | 18.55 | 19.04 | +0.49 (+0.34 to +0.64) |
| | XGBoost | 19.10 | 18.58 | 19.04 | +0.45 (+0.29 to +0.63) |

The cancellation gain is large, so it was checked before being reported.

- **By month.** With LightGBM, C beats B in all 12 months of 2022 for both classification tasks. No single event carries the result, although December 2022 (the Southwest disruption) is among the strongest months.
- **Timing rule.** Set C was rebuilt with `--outcome-lag-minutes 120`, which treats every outcome as known two hours later than the rule says. LightGBM then scores cancellation AP 0.339 (from 0.370) and delay AP 0.453 (from 0.459), still far above B (0.127 and 0.396). The gain does not depend on learning outcomes at the last minute.
- **Why it makes sense.** Cancellations and delays cluster in time at an airport and an airline. The 3-hour and 24-hour statistics say whether the origin or carrier is disrupted right now.

## Reading the results

- **Set C helps the two classification tasks a lot**: cancellation AP rises about threefold over B, and delay AP by 0.06. All six intervals exclude zero.
- **Delay minutes get worse.** MAE rises by about 0.5 minutes relative to B, and C is no better than A. The squared-error regressors are pulled by extreme delays, and the rolling means add noise to them. Every family shows the same pattern. An absolute-error objective is the natural fix and is not tried here.
- **Scope.** One validation year and one split. The families agree, so the gain comes from the inputs. The run for Set C without weather (`A+C`) was not done, so the separate contribution of Set C beyond B is shown only as C minus B.
