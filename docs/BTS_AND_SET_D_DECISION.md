# Decision: Full BTS Records and Set D

This note settles [#10](https://github.com/dogukanogan/flight-delay-prediction/issues/10) (full BTS monthly records for the rolling statistics) and [#16](https://github.com/dogukanogan/flight-delay-prediction/issues/16) (optional Set D with aircraft and prior-leg features). It records the evidence measured on the data we have and what each choice would cost.

## Decision

1. **Set D is excluded.** The Kaggle sample has no tail number, so no aircraft or prior-leg feature can be built from the data we use. Building one would depend on adopting full BTS records (below).
2. **The scored cohort stays the Kaggle sample** (3,000,000 flights, a simple random sample of about 29 million).
3. **Rolling and traffic features use the sample for now**, with rates shrunk toward the 2019–2021 rate. Full BTS records are the recommended upgrade if time allows, not a requirement for the submission. The report states this as the main limitation of Set C.

Adopting full BTS later would make every Set C column, the freeze, and the holdout scoring be redone, so the choice has to be made before the holdout is scored.

## Evidence: how sparse the sample makes the rolling windows

Completed flights in the window before the cutoff, for July–December 2022 flights (687,860):

| Window | Flights with fewer than 10 completed flights | With none | Median count |
| --- | ---: | ---: | ---: |
| Origin airport, 3 hours | 81.4% | 22.1% | 4 |
| Origin airport, 24 hours | 23.2% | 3.2% | 30 |
| Carrier, 24 hours | 0.1% | 0.0% | 210 |
| Route, 28 days | 29.2% | 1.2% | 16 |

Training years look the same (80%, 26%, 0.3%, and 32%). With a sample of about 10% of flights, the short origin window is mostly empty, and about a third of flights have a thin route history. The carrier window is dense. Shrinkage keeps the thin windows near the prior, and the count column lets the model see how thin they are. Even so, Set C raised cancellation AP from 0.13 to 0.37 on 2022, so the sample is already useful. Full records would give about ten times the counts, making short windows and route histories more reliable, and would turn the scheduled traffic columns from sample counts into true counts.

## What full BTS would involve

| Item | Facts |
| --- | --- |
| Source | BTS Reporting Carrier On-Time Performance, one ZIP per month at `transtats.bts.gov/PREZIP/` (public U.S. government data) |
| Size | About 28 MB per month, 56 months from January 2019 to August 2023: roughly 1.6 GB downloaded, several GB unpacked |
| Matching | The audited composite key (date, DOT carrier code, flight number, origin, destination, scheduled departure) is unique in the sample and should match BTS rows. The match rate has to be measured, and BTS carries the cancellation and delay fields as well. |
| Tail number | Present in BTS, which is what would make Set D possible |
| Work | An ingestion step, a match check, Set C rebuilt over about 29 million rows (about 24 GB of RAM is enough for the vectorized approach, but it is heavy), a new freeze, new training runs (about 1.5 hours), and updated documents |
| Not measured | The match rate, and what the extra density adds to the scores. These are unknown until the files are downloaded. |

## Set D, if BTS is adopted

A prior-leg feature needs the same aircraft's previous flight and its arrival, and the arrival must be known before the cutoff. The late arrival of the previous aircraft is the cause of a large share of delays, so this feature could help the delay tasks more than anything else on the list. It adds three checks: the tail number must be on the BTS row, the previous leg must have landed before the cutoff (otherwise only its scheduled arrival may be used), and an FAA registry join would need an effective date and a coverage check. We would build it only if coverage is comparable across years and the point-in-time rule holds.

## When to revisit

Adopt full BTS if there is time for a rebuild and re-freeze before the holdout is scored. Otherwise keep this decision and say in the report that full records would likely improve the rolling features and enable aircraft features. Nothing was downloaded for this note.
