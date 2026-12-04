# Kaggle Flight Dataset Audit

For [issue #2](https://github.com/dogukanogan/flight-delay-prediction/issues/2). Audited on 4 December 2026.

**Decision.** Use the Kaggle sample for the first schedule-only baseline and dataset contract. Use complete BTS monthly records when constructing congestion and rolling operations features. The sample omits flights throughout the period, so its flight counts and observed sequences cannot reconstruct complete airport traffic or aircraft rotations.

## Source and snapshot

| Item | Result |
| --- | --- |
| Source | [Patrick Zelazko’s Flight Delay and Cancellation Dataset](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023), Kaggle version 7 |
| Upstream | [BTS Reporting Carrier On-Time Performance](https://transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr+cr4s14zn0pr&gnoyr_VQ=FGJ) |
| Published sampling | The [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) describes a simple random sample of 3 million rows from about 29 million. The sampling seed and process were not independently reproduced. |
| Audited file | `flights_sample_3m.csv`, 614,140,650 bytes, 3,000,000 rows and 32 columns |
| CSV SHA-256 | `66c338ff6c99db352ceee1af0d3e41329cf466c1c203abee52aec1dc56fe7dc4` |
| Attribution | Kaggle lists the license as “Other (specified in description)” and attributes the original records to BTS. Obtain the file directly from Kaggle and keep it in ignored local data storage. |

## Coverage

`FL_DATE` parsed for all rows and spans January 1, 2019 through August 31, 2023. All 56 study months and all 1,704 calendar days are represented. Counts below are raw CSV rows before task eligibility rules. The publisher’s description has conflicting start dates, so the table uses dates observed in the file.

| Month | 2019 | 2020 | 2021 | 2022 | 2023 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jan | 59,412 | 62,160 | 36,914 | 54,895 | 55,321 |
| Feb | 54,565 | 58,479 | 33,742 | 50,685 | 51,026 |
| Mar | 64,894 | 66,305 | 45,143 | 57,748 | 59,009 |
| Apr | 62,080 | 32,074 | 45,735 | 56,739 | 57,289 |
| May | 64,966 | 18,645 | 50,421 | 59,051 | 59,447 |
| Jun | 64,777 | 23,147 | 55,393 | 59,151 | 58,668 |
| Jul | 67,213 | 36,088 | 59,653 | 60,744 | 61,270 |
| Aug | 67,469 | 38,528 | 59,484 | 60,169 | 61,454 |
| Sep | 61,987 | 32,792 | 55,127 | 57,022 | Outside study |
| Oct | 64,869 | 35,935 | 57,396 | 58,590 | Outside study |
| Nov | 61,662 | 37,313 | 55,885 | 56,080 | Outside study |
| Dec | 63,779 | 37,884 | 56,740 | 56,986 | Outside study |
| **Total** | 757,673 | 479,350 | 611,633 | 687,860 | 463,484 |

## Flight key and labels

| Field | Audit finding |
| --- | --- |
| `FL_DATE`, `DOT_CODE`, `FL_NUMBER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME` | Zero missing values and zero duplicate rows on this composite key across the sample, including after normalizing the departure time. Use it as the candidate flight identifier and check uniqueness again when importing BTS. |
| `CRS_DEP_TIME` | Zero invalid values and no `2400` values in this file. Raw times have one to four digits. Zero-pad to HHMM, interpret at the origin airport, and then convert to UTC using an IANA airport time zone. |
| `CANCELLED` | Zero missing or nonbinary values. Use the flag as the cancellation label. The CSV has no cancellation announcement timestamp, so describe this output as retrospective schedule-level risk. |
| `DEP_DELAY` | 77,644 missing values, all on canceled records, and zero nonnumeric present values. Another 1,496 canceled records do have a departure delay. Require `CANCELLED == 0` and a present delay value for both delay tasks. |
| `DIVERTED` | Zero missing flags. There are 7,056 non-canceled diverted rows with a recorded departure delay. Document the final eligibility rule in the data contract. |

For delay classification, use `DEP_DELAY >= 15`. For regression, use `max(0, DEP_DELAY)`. Actual timestamps, delay causes, reported cancellation reasons, diversion status, and realized delays are outcomes or post-cutoff fields for the current flight. Keep them out of its model inputs.

## Implications for the first build

- Start with Kaggle for schedule-only features and the chronological splits in [the study configuration](../configs/data/study.toml). The 2023 observations were included in this source-integrity audit. Reserve them for final model evaluation and perform development and tuning on 2019–2022.
- Use complete monthly BTS records for scheduled traffic counts and recent operations features. Validate overlap with the Kaggle rows and measure coverage before reusing IDs across sources or changing the model cohort.
- The CSV has no tail number, IANA time zone, or cancellation announcement timestamp. Use separate airport reference data for time zones. Consider aircraft history only if a historically available assignment and completed prior leg can be established.

## Reproduce the audit

Download the version 7 sample from [Kaggle](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023?select=flights_sample_3m.csv), verify the extracted CSV checksum, and read `FL_DATE` as a date. Group rows by calendar month and test uniqueness on the six-column key above with departure time normalized. Count null values by selected field, then cross-tabulate `CANCELLED`, `DIVERTED`, and `DEP_DELAY` presence before applying any filters.
