# Historical flight replay

This academic dashboard replays the forecast 60 minutes before scheduled departure.
It has no live feed. The included demonstration uses synthetic schedules, weather,
outcomes and fitted models. Its scores are unsuitable for reporting model quality.

## Frozen replay for the final demo

Use the [frozen handoff](FROZEN_HANDOFF.md) to verify the package and create
a local configuration. The historical examples use validation dates. Select
**Examples** for six cases, **Flight ID** for the complete six-part key or
**Filters** to search a development date. Reveal the outcome only after the
forecast. The lookup can read train and validation partitions only.

The generated JSON uses `primary` for C v2, `delay` for D and `fallback` for A.
Each entry contains a fully qualified manifest path and the digest pinned by
the official archive. `set_c` and `set_d` identify development feature roots.
The pinned Set B bundle is checked separately for parity. Rebuild the JSON
after moving the repository. Restrict the config and joblib files to trusted
local inputs.

`ReplayStore.inputs(id, "C")` supplies schedule, weather and context.
`ReplayStore.prior_leg(id)` supplies the audited BTS row independently.
`PreviousLegService(base, manifest, trusted_manifest_sha256=pin)` receives
these with `predict(row, weather=wx, context=context, prior=prior)`. Read
`task_paths`, `task_runs`, `task_versions`, `families`, `thresholds` and
`calibrated` per task. The aggregate feature set describes the delay route.

| Weather at cutoff | Eligible previous leg | Cancellation | Both delays if operated |
|---|---|---|---|
| Available, including permitted stale readings | Linked | C v2 | D |
| Available | Unlinked or absent | C v2 | C v2 |
| Missing or expired | Either | A | A |

The previous-leg inputs are scheduled turn time, known departure and arrival
delays, and minutes overdue, all in minutes. Unavailable events stay null.
The link flag controls routing. The actual aircraft recorded by BTS may differ
from its assignment one hour before departure. Even a correct historical join
can give an optimistic estimate of operational performance.

## Launch the synthetic example locally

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
4. Open **Local explanation**, enable **Calculate native TreeSHAP**, and choose
   each prediction task. Inspect up to six positive and six negative contributions,
   the encoded feature values, task model digest and additive output scale.
   Classifiers explain log-odds before calibration. Regression explains minutes
   before clipping. The displayed prediction is the actual service score.
5. Enable **Reveal recorded outcome** after inspecting predictions. A canceled
   flight only shows its cancellation status. Both delay estimates remain
   hypothetical conditional predictions for a canceled flight.
6. Select the missing-weather example and repeat the explanation. Verify the
   warning, Set A feature path, fallback run and model digest. Try a malformed
   ID or a valid ID absent from the development partition.

Verified examples from the existing seeded synthetic demo (primary bundle
`6488cb66f874…`, fallback `81e909e010c7…`). These are software-demonstration
scores from the local saved bundles.

| Scenario | Synthetic flight ID | Recorded outcome | Path | Cancellation | Delay ≥15 if operated | Delay if operated |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Ordinary | `2022-11-15\|99001\|3001\|JFK\|LAX\|1300` | 5 min early | B | 14.5% | 35.4% | 36.9 min |
| Delayed | `2022-11-15\|99001\|3000\|JFK\|LAX\|1000` | 40 min late | B | 15.6% | 37.2% | 22.3 min |
| Canceled | `2022-11-15\|99001\|3009\|JFK\|LAX\|1700` | Canceled | B | 13.1% | 36.4% | 12.5 min |
| Missing weather | `2022-11-15\|99001\|3006\|JFK\|BOS\|1200` | 40 min late | A fallback | 14.3% | 44.5% | 8.5 min |

## Development verification and performance

Measured on 23 December 2026 using macOS 27.3 (arm64), CPython 3.14.0,
Streamlit 1.69.0, PyArrow 26.0.1, LightGBM 4.7.0, pandas 3.1.2 and NumPy 2.5.5.
The model bundles contain three LightGBM task estimators each. All timings
below are elapsed wall-clock milliseconds. They describe this small synthetic
fixture and can vary with system load.

```sh
python tests/benchmark_replay.py --config artifacts/replay-demo/replay.json \
  --cold 5 --predictions 20 --explanations 10
```

Cold loading constructs both services in a fresh Python process for each of
five measurements, after initial Python/project imports. Median 69.8 ms,
range 69.3–99.1 ms. Warm prediction includes validation and all three
estimator scores. Each SHAP measurement covers one task and includes its
validated preprocessing, native SHAP and prediction checks. The script warms
each call before timing, retrieves feature rows once and excludes browser
rendering, file lookup and Streamlit cache hits.

| Scenario | All predictions (20 each) | Cancellation SHAP (10 each) | Delay ≥15 SHAP (10 each) | Delay minutes SHAP (10 each) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 20.2 | 22.5 | 23.7 | 22.2 |
| Delayed | 19.9 | 25.0 | 23.3 | 22.2 |
| Canceled | 19.8 | 22.1 | 22.2 | 22.1 |
| Missing weather | 7.0 | 8.2 | 8.1 | 8.1 |

Table values are medians of 80 prediction measurements and 120 local explanation
measurements overall. The command also emits minimum and maximum durations
as JSON. The local explanation cache holds up to 128 entries for five minutes.
Both manifest/model identities, task and actual input mappings form its key.
AppTest verifies that switching back to a previously explained task or revealing
the outcome reuses the cached explanation.

System verification used the four seeded cases plus controlled weather/input
fixtures. A 121-minute-old observation stays on Set B with a stale warning.
A 361-minute-old observation falls back to Set A. Future observations,
outcome-derived fields, missing required features, unknown IDs, missing bundles
and mismatched checksums produce errors without a forecast. A failing SHAP
call preserves the forecast and displays an explanation-specific message.
The test suite checks prediction parity with the inference service and
single-flight SHAP parity with the explanation service.

Interactive verification in Safari on the local Streamlit server at
`http://127.0.0.1:8517` confirmed the ordinary flight's 12:00 EST (17:00 UTC)
cutoff, 13:00 EST scheduled departure and seven-minute-old weather, all three
task explanations, and the missing-weather flight's Set A fallback.
The initial side-by-side tables clipped the contribution column. The revised
column ordering and widths exposed signed contributions, readable labels
and encoded values together on the tested desktop viewport. The forecast
and explanation distinguish calibrated probability from raw log-odds and
unclipped minutes. The review was an agent-operated walkthrough, with no
human-participant study or usability ratings.

Once approved frozen artifacts arrive, repeat the same workflow on permitted
development records. Verify manifest digests, selected task families,
preprocessing, calibrated probabilities and thresholds against saved offline
scores, Set A fallback, all three native SHAP outputs, invalid-input and
error scenarios, and remeasure deployment-machine latency. Review desktop
and small-screen layouts. The final 2023 evaluation remains separate.
The app is an academic historical replay; it cannot determine whether a
cancellation announcement preceded the forecast cutoff and has no live feed.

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
The 23 December 2026 replay-environment verification passed all 105 repository
tests (97.6 seconds), including eight replay tests. The live browser check
used the same trusted synthetic replay configuration.
