# 2023 holdout results

Scored once on 23 December 2026, January to August 2023, under the four signed manifests. Full output: [`reports/holdout-2023/results.json`](../reports/holdout-2023/results.json) and [`slices.csv`](../reports/holdout-2023/slices.csv). Nothing was changed after the first look.

463,484 flights; 455,675 operated. 1.7% were canceled and 22.8% of operated flights left 15 or more minutes late.

| Method | Cancellation AP | Delay ≥ 15 min AP | Delay ≥ 15 min F1 | Delay minutes MAE |
| --- | --- | --- | --- | --- |
| Prevalence / median | 0.017 | 0.228 | 0.000 | 17.37 |
| Logistic / linear (schedule) | 0.020 | 0.348 | 0.000 | 21.08 |
| A: schedule | 0.021 | 0.367 | 0.433 | 17.28 |
| B: A + weather | 0.096 | 0.421 | 0.454 | 17.21 |
| C v2: B + operations | 0.302 | 0.488 | 0.489 | 16.63 |
| D: C + previous leg | not used | 0.726 | 0.642 | 13.21 |

F1 is at each model's frozen threshold; baselines use 0.5.

| Difference (95% service-day bootstrap) | Value | Interval |
| --- | --- | --- |
| Cancellation AP, B − A | +0.075 | 0.053 to 0.101 |
| Cancellation AP, C − B | +0.207 | 0.173 to 0.245 |
| Delay AP, B − A | +0.054 | 0.048 to 0.060 |
| Delay AP, C − B | +0.067 | 0.061 to 0.075 |
| Delay AP, D − C | +0.237 | 0.231 to 0.245 |
| Delay MAE, B − A | −0.061 | −0.072 to −0.049 |
| Delay MAE, C − B | −0.581 | −0.672 to −0.503 |
| Delay MAE, D − C | −3.43 | −3.57 to −3.22 |

All five claims in [`SUCCESS_CRITERIA.md`](SUCCESS_CRITERIA.md) are supported for every task they apply to.

## Read with these

- 95.0% of operated flights had a linked previous leg. On those alone, delay AP is 0.48 for C and 0.73 for D.
- D uses the aircraft that actually flew, which may differ from the one assigned at the cutoff, so it is somewhat optimistic ([`FULL_HISTORY.md`](FULL_HISTORY.md)).
- Weather adds almost nothing to delay minutes (0.06 minutes), even though the interval excludes zero.
- Cancellation remains hard: at its threshold, Set C finds 24% of canceled flights, and half of its alarms are right.
- Delay AP by month ranges from 0.67 to 0.78 for D and 0.41 to 0.57 for C.
- Building with 2023 included changes 46 flights of 31 December 2022: three Guam and Saipan flights dated 1 January 2023 left on 31 December UTC, so they are correctly known by then. No 2023 row is affected.
