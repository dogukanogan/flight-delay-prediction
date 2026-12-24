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

## Failure patterns in the archive

Set C cancellation AP was 0.302 overall. At the frozen threshold it caught
24.0% of cancellations at 50.3% precision. In the official origin groups,
AP ranged from 0.088 at LAX to 0.515 at EWR among groups meeting the count
rule. The monthly AP ranged from 0.071 in May to 0.483 in February. In the
descriptive scheduled local-hour bins it rose from 0.222 at 00–05 to 0.376
at 18–23.

For the routed delay policy, regression MAE ranged from 10.01 minutes at
SEA to 17.73 at DFW among the official origin groups. It was 10.29 minutes
in May and 17.75 in July. In the local-hour bins, MAE rose from 8.84
minutes at 00–05 to 17.77 at 18–23. Delay classification AP also rose
from 0.392 to 0.819 across those bins. These comparisons are descriptive.
Prevalence, the delay severity mix and linked-flight coverage can differ
by group.

The 2023 missing-weather slice covers 155 cancellation rows and 100 operated
delay rows. Both classification metrics for that slice are flagged as low
sample. Routed regression MAE was 17.02 minutes with missing weather and
13.21 minutes with weather present. The archive retains weather flags in
the batch models. The replay fallback uses Set A when weather is missing or
has expired. See the official counts and metrics in [slices.csv](../reports/holdout-2023/slices.csv)
and the descriptive hour groups in `artifacts/diagnostics-2023/local_hours.csv`.

## Genuine development learning curves

Use the pinned experiment environment from the repository root. Point
`--source-root` to the checkout or extracted package containing
`data/processed/` and the C v2 and D validation archives. The current checkout
supplies the signed manifests.

```sh
.venv-experiment/bin/python -m flight_delay_prediction.reporting.learning \
  --source-root "$PWD" --output artifacts/development-17/learning-curves-repeat
```

From the separate Issue #17 worktree, use the existing package environment and
explicitly import the worktree's source.

```sh
PYTHONPATH="$PWD/src" ../flight-delay-prediction/.venv-experiment/bin/python \
  -m flight_delay_prediction.reporting.learning \
  --source-root ../flight-delay-prediction \
  --output artifacts/development-17/learning-curves-repeat
```

There are 15 development fits. Three seeded, nested subsets per series come
from eligible 2019–2021 rows at 10%, 25% and 50%. Each series uses its frozen
family, parameters, objective and seed with an encoder fitted on the subset.
Set C supplies all three tasks. Set D supplies the two delay tasks for
operated flights with a usable previous leg. The C and D delay validation
cohorts therefore differ. Within each series the code checks validation
flight IDs, dates and truth against the archived July–December 2022 cohort
and checks the full training row count against the freeze.

The open marker is the archived 100% observation. Classification uses AP on
uncalibrated positive-class probabilities at every size. The archived D
classifier used calibrated probability for its official decisions. Its curve
uses the saved raw column. Regression uses MAE on nonnegative clipped
predictions at every size. Calibration or threshold selection plays no role
in the curves. The analysis uses training and validation partitions only.
Precomputed Set C history and priors are held fixed across subsets, so the
curves describe estimator sample-size sensitivity with those inputs available.
A single seeded sample at each size gives a descriptive curve without
resampling intervals.

`inputs.json` records source hashes and runtime versions. The per-fit JSON
checkpoints contain row counts, the score, timing, configuration and source
metadata. Use the same command with `--resume` to reuse compatible completed
points. The complete run writes `learning_curves.json`, a five-page
`learning_curves.pdf` and five PNGs. Keep the restart checkpoints local.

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
