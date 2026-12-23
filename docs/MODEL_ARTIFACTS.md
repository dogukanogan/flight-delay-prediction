# Boosted model artifacts

## Save a development run

After preparing [Set A, labels and Set B](REPRODUCIBILITY.md), use a fresh
output directory. This example retains the standard tuning budget.

```sh
python -m flight_delay_prediction train-boosted \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 \
  --output artifacts/boosted-set-b-with-models \
  --seed 42 --trials 12 --tune-rows 300000 --save-models
shasum -a 256 artifacts/boosted-set-b-with-models/metrics.json
```

The equivalent Python argument is `run_boosted(..., save_models=True)`.
Only the final full-training fit for each requested task and family is saved.
Without this option training retains its original outputs. Existing metrics
and predictions cannot restore discarded estimators. Use a new run or an
existing matching freeze bundle. Outputs stay in the ignored artifacts directory.

```text
<development>/
  metrics.json
  validation_predictions_<task>.parquet
  models/<family>/<task>.joblib
<freeze>/
  freeze_manifest.json
  scores_2022_<task>.parquet
  models/<task>.joblib
```

## Load and score

Joblib deserialization can execute arbitrary code. Use only trusted producer
outputs. Record the manifest SHA-256 at creation or obtain it through an
independently trusted channel. Never use a checksum supplied alongside an
untrusted download as proof of origin. After review edits to a manifest,
verify the changes and distribute its updated digest.

```python
from pathlib import Path
from flight_delay_prediction.models.artifacts import load_model

def score(manifest, trusted_digest, task, feature_rows, family=None):
    saved = load_model(Path(manifest), task, family=family,
                       trusted_manifest_sha256=trusted_digest)
    scores = saved.predict(feature_rows)
    decisions = None if saved.threshold is None else scores >= saved.threshold
    return scores, decisions, saved.model_version
```

Pass `metrics.json` and a family for development. Pass `freeze_manifest.json`
and omit the family for a freeze. Task keys are `cancellation`, `delay_15` and
`delay_minutes`. Each task can select a different family. Supply a pandas
DataFrame of prepared features with schedule HHMM strings, then the required
weather and Set C columns identified by the manifest. Row order is preserved.
The encoder selects columns by name, converts HHMM to minutes and preserves
fitted category levels. Unknown categories use the CatBoost reserved level or
missing values for the other families. Numeric missing values stay NaN.
A missing required column is an error. Both delay outputs assume operation.

## Freeze integration

[freeze-experiment](CALIBRATION_AND_FREEZE.md) still selects and refits each
task, checks validation parity and writes its usual bundle. Development saving
is optional. The shared writer keeps the joblib keys `task`, `kind`, `family`,
`encoder`, `model`, `extra_columns` and `feature_set`. No training inputs or
fitting calls are required at load time.

- Schema 1 adds `artifact_schema_version`, `run_id` (original output directory
  name), ordered `allowlist.schedule` followed by `allowlist.added_numeric`,
  and serialization versions to the manifest. Use unique run names.
- Each development `tasks[task].families[family]` or freeze `tasks[task]`
  entry records `encoded_columns`, relative `model_file`, `model_sha256`
  and `model_version` (the same digest). This identifies exact bytes.
  Independently refitted models may have different hashes.
- The existing dataset, seed, training, windows, build/code and best parameter
  fields describe provenance. Freeze entries retain the source run name.
  Only `scores_used = calibrated` activates the stored sigmoid coefficients.
  Decisions use the stored threshold when present. Development supplies neither
  calibration nor thresholds. Loading does not constitute freeze sign-off.
- Use the producing Python minor and exact model library, NumPy, pandas,
  scikit-learn and joblib versions. Earlier unversioned freezes can use their
  source run and model checksum as IDs. They lack a joblib version and explicit
  encoded column list. A tracked manifest alone cannot be loaded without its
  matching local model files.

Run `python -m unittest discover -s tests -p test_artifacts.py -v` for
synthetic serialization, prediction parity and rejection checks.

## Single-flight inference

Use `InferenceService` for replay. Construct it once per trusted selection.
The example uses a Set B development run and a matching Set A freeze. Choose
families from the saved run. These example choices have no selection significance.
For a freeze, omit `families` and use its own trusted manifest digest.

```python
from dataclasses import asdict
from pathlib import Path
from flight_delay_prediction.models.inference import InferenceService

def load_replay(set_a_manifest, a_pin, set_b_manifest, b_pin):
    schedule_only = InferenceService(Path(set_a_manifest), trusted_manifest_sha256=a_pin)
    return InferenceService(
        Path(set_b_manifest),
        trusted_manifest_sha256=b_pin,
        families={"cancellation": "catboost", "delay_15": "xgboost", "delay_minutes": "lightgbm"},
        fallback=schedule_only,
    )

def replay(service, schedule_row, weather_row, context_row=None):
    return asdict(service.predict(schedule_row, weather=weather_row, context=context_row))
```

Supply one mapping per partition from trusted, matching feature builds. For
example, use `pyarrow.parquet.ParquetFile(path).read().to_pylist()` on a small
development fixture and select the same unique `flight_id` in each table.
The service accepts a single merged mapping too. Separate mappings allow
independent ID checks. Keep outcomes in a separate lookup for display.

- **Schedule** uses the [Set A feature row](SCHEDULE_DATA_CONTRACT.md), including
  the local date, IANA zone, flight ID and number, scheduled departure and
  cutoff. Use aware UTC datetimes or ISO UTC strings. The ID, departure and
  60-minute lead must agree, including at local midnight and DST transitions.
- **Weather** uses the original `weather.parquet` row. The training join drops
  both observation timestamps, which replay needs to check availability.
  The observation must precede or equal cutoff minus report lag. Age is
  measured at cutoff. Stale observations remain usable through the maximum age.
  Older manifests without a stale threshold assume the original 120 minutes.
  Rebuild artifacts for nondefault thresholds. Missing individual measurements
  remain null. Future observations, partial schemas and inconsistent flags
  raise errors.
- **Fallback** uses all three Set A models when the weather row is absent,
  either endpoint is marked missing, or an observation exceeds maximum age.
  The fallback must reference the same label manifest hash. Its own version,
  calibration and thresholds apply. Without compatible models, replay fails
  explicitly. Offline B/C metrics use the original model even for missing
  weather. Compare fallback predictions against A for those flights.
- **Context** for C or A+C comes from `set_c.parquet`. Use only results of
  the audited point-in-time builder. An aggregate alone cannot establish the
  timestamps of its underlying events. Weather timestamps are observation
  times, and the configured lag is an availability assumption.
- **Result** includes cancellation probability and two conditional outputs if
  the flight operates. The minutes model estimates a mean under squared loss
  or a median under absolute loss. The selected manifest SHA-256 identifies
  the bundle version. Keep the family map with it for development runs.
  Direct schedule-only inference reports weather status as `None`.

Run `python -m unittest discover -s tests -p test_inference.py -v` for
a reproducible synthetic replay with offline predictions as expected outputs.
