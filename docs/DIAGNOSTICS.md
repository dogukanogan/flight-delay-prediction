# Diagnostics

## Archived January–August 2023 evaluation

Follow [the package and environment checks](FROZEN_HANDOFF.md). From the
experiment environment, write a new directory with

```sh
python -m flight_delay_prediction.reporting.final artifacts/diagnostics-2023
```

The read-only renderer checks the committed results and slices against the
archive. It checks eligibility, IDs, service dates, outcomes, score ranges,
matched cohorts, decisions, frozen policies, calibration, subgroup counts
and keyed slice values. It reads the original paired confidence limits from
the official results and checks the point differences. It never resamples days.
The archive has no independent published digest for each prediction Parquet.
`audit.json` records local SHA-256 values for subsequent comparisons.

Use D for the complete routed delay policy. The decision cutoff is D on linked
flights and C otherwise. The matched panels separate linked and unlinked
cohorts. Cancellation stops at C. The airport, season, month and missing-weather
groups come from the signed definition. Asterisks follow the official count
rule. Local scheduled hour panels are descriptive additions. Signed error means
predicted minus observed. Cancellation uses A through C and the saved baselines.

## Development diagnostics

Use the [experiment environment](REPRODUCIBILITY.md) from the repository root.
For a selected run, set `RUN` to its local freeze directory containing
`freeze_manifest.json` and the three `scores_2022_<task>.parquet` files.
A manifest alone cannot reconstruct predictions.

```sh
python -m flight_delay_prediction.reporting --run "$RUN"
```

The default output is a fresh `reports/figures/validation/<run-directory>/`.
Use `--output` with a new path for another rendering. Each report includes
a multipage PDF, individual 320 dpi PNGs and `report.json` with the invocation,
versions, source IDs and hashes, selected policies, metrics, subgroup counts,
learning points when requested, and a PNG checksum and PDF page per figure.
Keep future test figures separate. This command accepts development archives only.

## Complete synthetic example

If the real predictions are absent, build the fixture once in a fresh directory.
This trains small synthetic models with one trial and 600 tuning rows per search.
It uses December 2021 training flights, February 2022 selection data and six
validation days. These settings and results are for software checks only.

```sh
python tests/prepare_diagnostics.py --output artifacts/diagnostics-synthetic
```

Regenerate all panels from those archives with one command.

```sh
r=artifacts/diagnostics-synthetic && python -m flight_delay_prediction.reporting \
  --run "$r/selected-C" --also "$r/selected-A" "$r/selected-B" "$r/baselines" \
  "$r/raw-A" "$r/raw-B" "$r/raw-C" \
  --intervals "$r/compare-B/comparison.json" "$r/compare-C/comparison.json" \
  --weather "$r/weather" --learn --features "$r/features" --labels "$r/labels" \
  --set-c "$r/set-c" --synthetic --output reports/figures/validation/synthetic
```

## Study inputs and interpretation

- Substitute actual directories and omit `--synthetic` for study runs.
  Both run directories and manifest paths work. A raw boosted run uses
  `metrics.json` and `validation_predictions_<task>.parquet`. Specify a
  preselected `--family` for multi-family raw input. The primary needs all three tasks.
  Without a saved threshold, confusion counts, precision, recall and F1 are unavailable.
  The reporter never selects a threshold. Frozen decisions use the saved score type
  and threshold. Calibration and decision selection overlap this validation period.
- Supply one archive per set and type via `--also`. Baselines use Set A.
  IDs, dates and labels must agree exactly within each task. Comparisons separate
  raw families from selected policies, which can differ in family or calibration.
  Use same-family raw comparisons for ablations. Optional `--intervals` takes
  existing compare-runs JSON files for the corresponding raw directories.
  Only matching July–December paired day intervals are drawn. Missing sets
  stay unavailable. The validation comparator excludes D. Use the archive command above for routed delays.
- AP is the primary classification diagnostic, especially for cancellations.
  PR references use the eligible cohort prevalence. Delay applies to operated
  flights. Residuals are predicted minus observed minutes.
- Origin groups use frozen airport lists plus OTHER, or observed origins
  for raw archives. Seasons cover only the displayed months. No independent
  pandemic comparison is possible. Weather is missing if either airport's flag
  is set. Without a weather panel the breakdown is unavailable. Fewer than
  100 positives or 100 regression flights receive a low-count flag.
  Undefined metrics are null in JSON.
- Only `--learn` refits models. Supply matching development feature and label
  roots plus weather for B/C and context for C. Nested random subsets of eligible
  2019–2021 training rows use the run seed and fixed parameters. Each fits its own
  encoder and scores the same July–December 2022 cohort using raw AP or MAE.
  Default fractions are 0.1, 0.25, 0.5 and 1.0. Override with `--fractions`.
  No retuning or calibration occurs. Full-size refits can require substantial memory.

Run `python -m unittest discover -s tests -p test_reporting.py -v` for isolated checks.
