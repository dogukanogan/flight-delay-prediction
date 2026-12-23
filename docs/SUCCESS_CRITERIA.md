# Success Criteria

This file is written before the 2023 holdout is scored. It says what we will measure, what counts as a result, and what we will do when a result is weak. The numbers below come from 2022 data only. Changing this file after scoring is not allowed; any later note goes in the report as a separate comment.

## Question

How much do airport, weather, holiday, and operations features add to schedule-only models for predicting cancellation, a delay of 15 minutes or more, and delay minutes, 60 minutes before departure? A weak or negative answer is still a valid result, as long as it is measured cleanly.

## Protocol

- Scored once on January–August 2023, under the frozen manifest ([`frozen/freeze_manifest.json`](../frozen/freeze_manifest.json)), at the natural prevalence.
- Every method is scored on the same flights.
- Intervals are 95% service-day bootstrap intervals on differences, as in the 2022 comparisons.
- No model, feature, threshold, or setting changes after the first look. If something is found to be broken, we fix the bug, say so in the report, and report both runs.

## Claims we will test

| # | Claim | Evidence we will report | Counts as supported when |
| --- | --- | --- | --- |
| 1 | The frozen models beat simple baselines | AP against the prevalence rate and the logistic baseline; MAE against the training median and the linear baseline | AP is above both baselines for the two classification tasks, and MAE is below the median, with the difference interval excluding zero |
| 2 | Added information helps: A < B < C | AP and MAE for Set A, B, and C, with the C minus B and B minus A intervals | Both differences point the expected way and the intervals exclude zero, for the two classification tasks. Delay minutes are judged on MAE, lower being better. |
| 3 | The probabilities are usable | Brier score and calibration error, raw against calibrated | The frozen choice is no worse than the other by more than 0.0005 Brier |
| 4 | The tuned threshold beats 0.5 | F1, precision, and recall at both thresholds | F1 at the frozen threshold is higher than at 0.5 for both tasks |
| 5 | Results hold across groups | The slices defined in the manifest, each with positive and negative counts | We report every slice. A slice with fewer than 100 positive flights is marked low-sample and is not used to support a claim |

Claim 2 for delay minutes was not supported in 2022 for Set C (MAE rose by about half a minute under squared error). The frozen regression model uses an absolute-error objective, and claim 2 for that task is judged on the matching runs.

## Reading the outcome

| Outcome | What we write |
| --- | --- |
| Claims 1 and 2 supported | The extra information helps, with the size and interval for each step |
| Claim 1 supported, claim 2 partly | Models beat baselines, but part of the added information does not help; say which part, and show by slice where it helps or does not |
| Claim 1 not supported for a task | The task is hard to predict at this lead time with these inputs; we say so and keep the numbers |
| Large drop from 2022 to 2023 | We report it as a distribution shift, give 2023 prevalence next to 2022, and do not retune |

## What 2022 suggests

For information only; none of these is a pass mark. On July–December 2022, LightGBM scored AP 0.03, 0.13, and 0.37 for cancellation with Set A, B, and C, and 0.35, 0.40, and 0.46 for a delay of 15 minutes or more. The frozen delay F1 was about 0.47 in every 2022 window. The cancellation F1 ranged from 0.23 to 0.51, because cancellations are rare and cluster in disruption weeks. Delay-minute MAE was about 14.5, against 15.05 for the median. 2023 covers only eight months and has a different mix of disruptions, so all of these may shift.

## Limits we will state in the report

- One data source, a roughly 10% sample of U.S. domestic flights, so counts describe the sample.
- Weather timestamps are observation times, not publication times; a 30-minute lag check did not change the 2022 results.
- Outcomes known at the cutoff follow a conservative rule; a two-hour lag check kept most of the gain.
- Delay and cancellation are predicted from information 60 minutes before departure. Causes that appear later, such as the late arrival of the aircraft, are not visible.

## Before scoring

- Sign-offs in the freeze manifest, from both teammates.
- Set A and Set B ablation models, with the hyperparameters of their own 2022 runs, are added to the manifest so claim 2 uses frozen settings too.
- Set C is built with `--include-holdout`, which reads 2023 outcomes for the rolling statistics. That is allowed only at this step.

## Amendment of 23 December 2026, before any 2023 scoring

The history behind the rolling statistics changes from the Kaggle sample to every flight in the BTS Reporting Carrier On-Time files, and a previous-leg set is added. No 2023 score had been computed or seen when this was written. See [`FULL_HISTORY.md`](FULL_HISTORY.md).

- "Set C" in claims 1 to 4 means Set C v2: the same columns, computed from the full history. The old Set C manifest is not signed or scored.
- Sets A and B are unchanged.
- Set D is Set C plus the same aircraft's previous flight, for the two delay tasks only. It applies where that flight is linked; every other flight keeps its Set C score. The scored system is reported as "D".
- Claim 5: D has higher AP than C for a delay of 15 minutes or more, and lower MAE for delay minutes, with the difference interval excluding zero. We also report C and D on the linked flights alone, with their share.
- Limit added: BTS records the aircraft that flew, not the one assigned 60 minutes before departure, so D is somewhat optimistic. Cancellation gets no previous-leg inputs, because a missing tail number would reveal the outcome.
