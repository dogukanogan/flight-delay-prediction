# Historical flight replay

This academic dashboard replays the forecast 60 minutes before scheduled departure.
It has no live feed. The included demonstration uses synthetic schedules, weather,
outcomes and fitted models. Its scores are unsuitable for reporting model quality.

## Launch locally

From the repository root, use Python 3.14 and a **separate environment**.
Streamlit 1.69 requires PyArrow below 27. The replay pins use 26.0.1 while
the experiment environment retains 27.0.0. The model libraries retain their
experiment versions. On macOS install libomp if the boosting libraries need it.

```sh
python3.14 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install -r app/requirements.txt -e '.[replay]'
python -m pip check
python tests/prepare_replay.py --output artifacts/replay-demo
export FLIGHT_REPLAY_CONFIG="$PWD/artifacts/replay-demo/replay.json"
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

The preparation command requires a new directory. Skip it if the trusted demo
already exists. It runs a small LightGBM fit and the repository freeze routine
on synthetic 2021–2022 data. Its one-trial demo runs are independent of the
official experiments. The app itself only loads models and scores. Stop it
with Ctrl+C. Use the local URL printed by Streamlit.

## Walkthrough

1. Choose **Examples**, paste a stable **Flight ID**, or select **Filters**.
   Filters require the origin-local service date. DOT carrier ID, flight number
   and three-character airport codes are optional. Results are capped at 50.
2. Read the route and the local and UTC forecast times. Compare the probability
   and saved threshold for each classifier. Both delay estimates assume operation.
   Cancellation risk is retrospective because announcement times are unavailable.
3. Inspect the original observation timestamps, stale status and model information.
   Missing or expired weather can select the schedule-only fallback. The
   fallback's own thresholds, calibration and version apply.
4. Enable **Reveal recorded outcome** to read the matching label after prediction.
   A canceled flight only shows its cancellation status.

Verified examples from the seeded demo on Python 3.14.0, Apple Silicon.
Times are individual warm `InferenceService.predict` calls measured in AppTest,
excluding lookup, model loading and rendering.

| Scenario | Synthetic flight ID | Recorded outcome | Path | Time |
| --- | --- | --- | --- | --- |
| Ordinary | `2022-11-15\|99001\|3001\|JFK\|LAX\|1300` | 5 minutes early | B | 28 ms |
| Delayed | `2022-11-15\|99001\|3000\|JFK\|LAX\|1000` | 40 minutes late | B | 28 ms |
| Canceled | `2022-11-15\|99001\|3009\|JFK\|LAX\|1700` | Canceled | B | 30 ms |
| Missing weather | `2022-11-15\|99001\|3006\|JFK\|BOS\|1200` | 40 minutes late | A fallback | 11 ms |

## Use a trusted development snapshot

Point `FLIGHT_REPLAY_CONFIG` to a local JSON file. Paths resolve relative to
that file. Use the same development snapshot for the feature directories,
optional labels and all bundles. Only use trusted joblib files. Obtain each
manifest SHA-256 independently from the producer. Keep the configuration under
your control, outside browser input. The generated replay.json is a working example.

```json
{
  "features": "features",
  "weather": "weather",
  "labels": "labels",
  "primary": {
    "manifest": "primary/freeze_manifest.json",
    "sha256": "<trusted primary manifest digest>"
  },
  "fallback": {
    "manifest": "fallback/freeze_manifest.json",
    "sha256": "<trusted Set A manifest digest>"
  }
}
```

- For a development `metrics.json` created with `--save-models`, add a
  `families` object within its bundle containing a saved family for each of
  `cancellation`, `delay_15` and `delay_minutes`. Frozen bundles select their
  own families. See [artifact loading](MODEL_ARTIFACTS.md).
- Supply `set_c` for C or A+C. Use only audited precomputed context.
  Supply the original weather partitions for B or C. Without weather, a
  compatible Set A fallback is required. Omit `labels` to disable outcome
  comparison. Optional `examples` is an array of stable development IDs.
  Set `synthetic` to true for synthetic data.
- Each directory contains `split=train` or `split=validation`, then
  `service_month=YYYY-MM`, then the appropriate `features.parquet`,
  `weather.parquet`, `set_c.parquet` or `labels.parquet`. The loader checks
  the study window before opening any partition. It constructs a single file
  path and applies Arrow predicates. There is no test-split switch.
- Search results and input rows are cached for up to five minutes. Restart
  after replacing any files. The app needs a new trusted digest after
  manifest changes. Local TreeSHAP output is available on demand in the explanation expander.

## Tests

```sh
python -m unittest discover -s tests -p test_replay.py -v
python -m unittest discover -s tests -v
```

The base environment runs the storage tests and skips Streamlit-specific tests.
The replay environment runs both, including prediction parity and delayed label access.
