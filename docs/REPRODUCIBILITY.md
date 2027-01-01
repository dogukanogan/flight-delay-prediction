# Reproducing the flight delay experiments

The commands for the final models are in the [README](../README.md). This page keeps the input
checksums and the notes from the first (Set A to C) build. Start with the [README install steps](../README.md#1-install).
Use the same shell at the repository root for the blocks below. Record
`git rev-parse HEAD`, `python --version` and `python -m pip freeze` with your results.
Use a clean checkout for a freeze. All output directories must be new.

## Read-only replay after the freeze

For the approved A/B/C v2/D bundles, use the [frozen handoff](FROZEN_HANDOFF.md).
It covers the pinned environments, artifact checks, validation parity, replay,
and archived figures. The training and freeze commands below describe the
original build process.

## Run the complete acceptance suite

From the repository root use the replay environment so Streamlit tests run
alongside the synthetic modelling fixtures and frozen bundle checks.

```sh
.venv-replay/bin/python -m unittest discover -s tests -v
```

The approved local package enables the bundle-backed tests. A checkout with
no frozen archive and an environment with no Streamlit may report skips.
The test summary distinguishes skips from passes. Use the README smoke command
as a quick clean-checkout check. Run any synthetic fitting in an isolated
workspace with its own temporary directory. Keep the official package
read-only and compare its SHA-256 inventory before and after acceptance.

For technical figures, use [archive rendering and the development
learning curves](DIAGNOSTICS.md) and [native SHAP](EXPLAINABILITY.md).
Committed results and slices are the numerical sources for the official
report. The paper directory has maintainer-owned build instructions. Its
separate family-scoring script is outside the archive-only reproduction.

## Environment

CI installs the project and [exact runtime pins](../requirements.txt) together
on Python 3.14. [pyproject.toml](../pyproject.toml) declares direct dependencies
and minimum versions. The pins include transitive packages and platform markers
for Linux NCCL (XGBoost) and Windows colorama. CPU training is sufficient.
Use a machine with room for the ZIP, monthly Parquet partitions, predictions
and multiple in-memory copies of the training and validation frames.
The smoke test took about two seconds with warm imports on Apple Silicon.
First imports can take longer. The [Set A run](SET_A_BOOSTED.md) previously
took about 12 minutes and [Set B](FEATURE_SET_COMPARISON.md) about 30 minutes
on a 10-core laptop. These are historical estimates.

The pins match the Python 3.14 environment recorded in
[the reference freeze](../frozen/freeze_manifest.json). The model loader refuses
a frozen model when Python (major and minor), NumPy, scikit-learn, pandas or the
model's own library differs from that record, so install from the pins to load
frozen models. Model file bytes and timestamps can differ across builds or
platforms even when predictions match. Compare scores and cohort membership
across runs.

## Inputs and access

No project environment variables or API tokens are required. Sign in to Kaggle
if prompted and follow the dataset terms. Download version **7** of
[Patrick Zelazko's sample](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023)
as a ZIP containing only one CSV, `flights_sample_3m.csv`. Kaggle lists
“Other (specified in description)” and credits [BTS](https://transtats.bts.gov/).
See the [audit](KAGGLE_DATA_AUDIT.md). Keep credentials outside the checkout.
Keep raw inputs and generated artifacts under the ignored `data/` and
`artifacts/` paths. Do not redistribute the source files with the submission.

The public [Arimancy airport and weather tables](https://huggingface.co/datasets/Arimancy/bts-flights-weather)
use revision `417479c` and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit Arimancy and link the source and license in derived work. This pipeline
maps time zones and stations and joins observations at the prediction cutoff.

**Scope:** the original ZIP spans all splits. The following archival rebuild
stages and partitions every available month, including test rows. The Set A,
label and weather builders process all supplied partitions. For development
without access to the holdout, use the synthetic test or an authorized
2019–2022-only ZIP and corresponding development references. Skip full-source
checksum comparisons for subsets and record their own hashes. If supplied with
development partitions, set the path variables below to the corresponding
directories and skip the completed build steps. Never use test outcomes for model
selection. The commands below do not score the holdout.

```sh
mkdir -p data/raw/kaggle data/raw/arimancy
# Save the Kaggle download as data/raw/kaggle/flights_sample_3m-v7.zip
base=https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/417479c
curl -fL "$base/airports_reference.parquet" -o data/raw/arimancy/airports_reference.parquet
curl -fL "$base/airport_hourly_weather.parquet" -o data/raw/arimancy/airport_hourly_weather.parquet
shasum -a 256 data/raw/kaggle/flights_sample_3m-v7.zip data/raw/arimancy/*.parquet
unzip -p data/raw/kaggle/flights_sample_3m-v7.zip flights_sample_3m.csv | shasum -a 256
```

Compare SHA-256 before proceeding. ZIP packaging can change. Investigate
mismatches and verify the CSV itself before treating a download as equivalent.

| Input | Audited SHA-256 |
| --- | --- |
| Kaggle ZIP | `4f547366fb54979a70ccdcd31251b86e67ce875b4466bfcdfd7fbe79fc12064a` |
| CSV member | `66c338ff6c99db352ceee1af0d3e41329cf466c1c203abee52aec1dc56fe7dc4` |
| Airports | `a8110b7368a8f84637e10b839adfd1a88b1b4b6789e0c398cc496754ac9fe823` |
| Weather | `a5c1c0e6467fbb0f33045508297879a1eaa96010eb33beb819d903ba1e52ce57` |

## Prepare data and run Set A

```sh
staged=data/staged/kaggle-v7
airports=data/raw/arimancy/airports_reference.parquet
a=data/processed/set-a-v1
labels=data/processed/set-a-v2-labels
b=data/processed/set-b-v1-lag0
c=data/processed/set-c-v1
baseline=artifacts/baselines-set-a-v1
run_a=artifacts/boosted-set-a-v1
run_b=artifacts/boosted-set-b-v1-lag0
run_c=artifacts/boosted-set-c-v1
```

```sh
python -m flight_delay_prediction ingest-kaggle --archive data/raw/kaggle/flights_sample_3m-v7.zip --output "$staged"
python -m flight_delay_prediction build-set-a --staged "$staged" --airports "$airports" --output "$a"
python -m flight_delay_prediction build-labels --staged "$staged" --features "$a" --output "$labels"
```

Check `ingest_report.json`, `schedule_report.json` and the labels' `manifest.json`
in the respective output directories. The audited full sample had 3,000,000
rows, one ambiguous DST exclusion and 2,999,999 matched IDs. The development
counts before eligibility filtering are 1,848,655 train and 687,860 validation.
See [ingestion](KAGGLE_INGESTION.md), [schedule](SET_A_SCHEDULE.md) and
[labels](SET_A_LABELS.md).

```sh
python -m flight_delay_prediction train-baselines --features "$a" --labels "$labels" --output "$baseline"
python -m flight_delay_prediction train-boosted --features "$a" --labels "$labels" --baselines "$baseline" --output "$run_a" --trials 12 --tune-rows 300000 --seed 42
```

## Add airport weather and compare matched flights

```sh
python -m flight_delay_prediction build-set-b --features "$a" --airports "$airports" --weather data/raw/arimancy/airport_hourly_weather.parquet --report-lag-minutes 0 --output "$b"
python -m flight_delay_prediction train-boosted --features "$a" --labels "$labels" --weather-features "$b" --baselines "$baseline" --output "$run_b" --trials 12 --tune-rows 300000 --seed 42
python -m flight_delay_prediction compare-runs --a "$run_a" --b "$run_b" --output artifacts/compare-a-b-lag0 --bootstrap 100 --seed 42
```

Check [weather coverage](SET_B_WEATHER.md) in `weather_report.json` and require
zero point-in-time violations. To reproduce the lag sensitivity check, repeat
this block with a 30-minute lag and fresh paths for the weather, training and
comparison outputs. Observation timestamps do not prove publication time.

## Set C and validation freeze

```sh
python -m flight_delay_prediction build-set-c --features "$a" --labels "$labels" --output "$c" --seed 42
python -m flight_delay_prediction train-boosted --features "$a" --labels "$labels" --weather-features "$b" --set-c-features "$c" --baselines "$baseline" --output "$run_c" --trials 12 --tune-rows 300000 --seed 42
python -m flight_delay_prediction compare-runs --a "$run_b" --b "$run_c" --output artifacts/compare-b-c --bootstrap 100 --seed 42
python -m flight_delay_prediction train-boosted --features "$a" --labels "$labels" --weather-features "$b" --set-c-features "$c" --baselines "$baseline" --output "$run_c-abs" --trials 12 --tune-rows 300000 --seed 42 --tasks delay_minutes --regression-objective absolute
python -m flight_delay_prediction freeze-experiment --runs "$run_c" "$run_c-abs" --features "$a" --labels "$labels" --weather-features "$b" --set-c-features "$c" --output artifacts/frozen-v1 --seed 42
```

Inspect `set_c_report.json` for the rolling windows, priors and timing check.
Use the default development-only build. For the A and B ablation freezes,
repeat the last two commands using the matching run variable and a separate
freeze directory per set. Omit `--set-c-features` and its value for both and
also omit `--weather-features` and its value for A. Each freeze refits and
checks validation predictions, then writes `freeze_manifest.json`,
`models/<task>.joblib` and `scores_2022_<task>.parquet`. Review is still
required. See [calibration and freeze](CALIBRATION_AND_FREEZE.md).

## Reconstruct validation tables

- [Baselines](SET_A_BASELINES.md) use `metrics.json` → `tasks` → task → `models`
  for all of 2022. Each training directory contains
  `validation_predictions_<task>.parquet` with eligible IDs, targets and predictions.
- [Boosted models](SET_A_BOOSTED.md) use `tasks` → task → `families` → family →
  `metrics` by window. Fit on 2019–2021. Optuna TPE uses **12 trials per family
  and task**, up to **300,000** eligible training rows and **seed 42** for the
  sampling permutation, sampler and model initialization. Optimize January–June
  2022 AP (classification) or MAE (minutes), then refit on all eligible training
  rows. The supplied Kaggle sample's original sampling seed is unknown.
- [A versus B](FEATURE_SET_COMPARISON.md) and [B versus C](SET_C_FEATURES.md)
  use `comparison.json` → `rows`. The CLI prints each difference (second run
  minus first). July–December intervals use 100 service-day resamples, seed 42.
  Use runs with all three families and tasks for this command.
- Freeze metrics are in the manifest by task. July–September fits sigmoid
  calibrators. October–December selects scores by Brier and thresholds by F1.
  Keep these development numbers separate from final results. Compare like
  regression objectives when interpreting MAE.

## Scope and troubleshooting

- The implementation uses PyArrow, pandas and NumPy for data work, without
  DuckDB or Polars. Local JSON manifests and Parquet predictions replace
  MLflow tracking. The [full BTS history](FULL_HISTORY.md) supplies the real
  Set C v2 inputs and the linked Set D delay features.
- [Official results](HOLDOUT_RESULTS.md) cover the completed 2023 evaluation.
  Use [frozen replay](REPLAY.md), [archive diagnostics](DIAGNOSTICS.md) and
  [native SHAP](EXPLAINABILITY.md) to inspect the approved bundles. The final
  figures and evidence are indexed in [the handoff](FROZEN_HANDOFF.md).
- For an import failure, activate the environment, check `python -m pip check`
  and repeat the editable install from the repository root. On macOS, a
  missing `libomp.dylib` requires the OpenMP runtime.
- For existing outputs, choose fresh paths and propagate them downstream.
  For mismatched flight IDs, rebuild from the same input snapshot. For a
  failed freeze, check Git status, package versions, seed and feature paths
  against the original run before retrying.
