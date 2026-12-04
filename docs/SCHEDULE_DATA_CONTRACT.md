# Schedule Data Contract

Draft v1 for [issue #4](https://github.com/dogukanogan/flight-delay-prediction/issues/4). This contract defines the schedule-only data handoff between data engineering and modeling. It uses the key and label findings from the [Kaggle dataset audit](KAGGLE_DATA_AUDIT.md).

## Flight identity and time

One row represents one scheduled flight leg. Build `flight_id` as `YYYY-MM-DD|carrier_dot_id|flight_number|origin|destination|HHMM`, using the normalized service date, DOT carrier ID, flight number, airport codes, and scheduled departure time. Write numeric identifiers in base 10 without leading zeros, use uppercase airport codes, and pad the time to four digits. For example, `2021-12-31|99001|9901|JFK|BOS|2345`.

Assign `split` from the **origin-local scheduled service date** using [study.toml](../configs/data/study.toml). A time of `2400` means midnight at the start of the next local day for UTC conversion. Keep the original service date and `2400` in the identity and split. Resolve the origin time zone from airport reference data. Route invalid keys, missing time zones, and unresolved ambiguous or nonexistent local times to the data-quality report. Remove confirmed identical duplicate records and quarantine conflicting rows sharing a key.

Write timestamps as UTC. For text serialization, use RFC 3339 timestamps such as `2022-01-01T04:45:00Z`. Compute `cutoff_utc` by subtracting 60 elapsed minutes from `scheduled_departure_utc`. Future features sourced from events must use values available at or before that cutoff.

## Feature rows

| Column | Type | Role | Source or rule |
| --- | --- | --- | --- |
| `flight_id` | String | Join key | Normalized composite key above |
| `service_date` | Date | Metadata | Kaggle `FL_DATE` |
| `carrier_dot_id` | Integer | Set A input | Kaggle `DOT_CODE`. Treat as categorical |
| `flight_number` | Integer | Identity metadata | Kaggle `FL_NUMBER` |
| `origin`, `destination` | Strings | Set A inputs | Kaggle `ORIGIN`, `DEST`. Treat as categorical |
| `scheduled_departure_hhmm` | String | Set A input | Kaggle `CRS_DEP_TIME`, normalized to four digits |
| `origin_timezone` | String | Metadata | IANA zone from airport reference data |
| `scheduled_departure_utc`, `cutoff_utc` | UTC timestamps | Metadata | Scheduled departure and forecast cutoff |
| `split` | String | Metadata | `train`, `validation`, or `test` according to `service_date` |
| `scheduled_elapsed_minutes` | Number or null | Set A input | Kaggle `CRS_ELAPSED_TIME`, in minutes |
| `distance_miles` | Number or null | Set A input | Kaggle `DISTANCE`, in miles |

Only fields marked **Set A input** form the initial model allowlist. Columns are required in each row, with nulls allowed only where listed. Add derived features explicitly to the allowlist before training. Keep actual timestamps, outcomes, diversion flags, cancellation reasons, and delay causes out of feature rows.

## Label rows

| Column | Type | Meaning |
| --- | --- | --- |
| `flight_id` | String | The same join key as the feature row |
| `cancelled` | Integer or null | Kaggle `CANCELLED`, normalized to 0 or 1. Also the cancellation target |
| `departure_delay_minutes` | Number or null | Kaggle `DEP_DELAY`, signed gate departure delay. Missing or invalid values become null |
| `diverted` | Integer or null | Kaggle `DIVERTED`, normalized to 0 or 1. Retained for label audits |
| `cancellation_eligible` | Boolean | True when `cancelled` is 0 or 1 |
| `delay_eligible` | Boolean | True when `cancelled` is 0 and `departure_delay_minutes` is finite |
| `delay_15_target` | Integer or null | For delay-eligible rows, 1 at 15 minutes or above and 0 below it |
| `nonnegative_delay_target_minutes` | Number or null | For delay-eligible rows, the greater of zero and signed departure delay |

Both derived delay targets are null on ineligible rows. A canceled flight stays in the cancellation cohort even if it has a departure-delay value. A non-canceled diverted flight with a valid gate departure delay enters both delay cohorts because the prediction concerns departure. Preserve all eligible scheduled flights for cancellation, including cancellations that may have been announced before the cutoff. The Kaggle sample has no announcement timestamp, so this is retrospective schedule-level cancellation risk.

Each table has one row per flight ID and both tables cover the same IDs. Join by key and validate a one-to-one match. Row order can differ. Retain rows whose task labels are missing and filter by the eligibility flag for the task being trained or scored.

## Synthetic handoff

The fixture uses JSON arrays with genuine JSON nulls and booleans. Every flight and outcome is synthetic. The label rows deliberately appear in a different order from the feature rows.

- [Feature rows](../tests/fixtures/data_contract/features.json)
- [Label rows and expected eligibility and targets](../tests/fixtures/data_contract/labels.json)

| Flight number | Case | Split | Expected cancellation target | Expected delay class | Expected delay minutes |
| --- | --- | --- | --- | --- | --- |
| 9901 | 14 minutes late. The origin-local date is still 2021 while departure is in 2022 UTC | Train | 0 | 0 | 14 |
| 9902 | Exactly 15 minutes late. Its cutoff is on the previous origin-local day | Validation | 0 | 1 | 15 |
| 9903 | Canceled with a recorded delay | Validation | 1 | null | null |
| 9904 | Operated with no delay label | Validation | 0 | null | null |
| 9905 | Departed 6 minutes early | Validation | 0 | 0 | 0 |
| 9906 | Diverted after a 31-minute departure delay | Test | 0 | 1 | 31 |
| 9907 | Unknown cancellation flag with a recorded delay | Test | null | null | null |

Use these examples to verify join integrity, split assignment, cutoff conversion, and target formation independently of the production Kaggle download.
