# Full BTS history: Set C v2 and Set D

The study flights are still the Kaggle sample. What changed is the history their features are computed from: every flight in the BTS Reporting Carrier On-Time files for January 2019 to August 2023.

## Get the data

56 monthly ZIP files (about 1.4 GB) from the U.S. Bureau of Transportation Statistics:

```bash
mkdir -p data/raw/bts && cd data/raw/bts
for y in 2019 2020 2021 2022 2023; do for m in 1 2 3 4 5 6 7 8 9 10 11 12; do
  [ "$y" = 2023 ] && [ "$m" -gt 8 ] && continue
  curl -fO "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_${y}_${m}.zip"
done; done
```

The server is slow and sometimes resets; rerun the files that fail and check each with `unzip -tq`.

## Build

```bash
python -m flight_delay_prediction ingest-bts --archives data/raw/bts \
  --airports data/raw/arimancy/airports_reference.parquet --output data/processed/bts-history-v1
python -m flight_delay_prediction build-history-features \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --history data/processed/bts-history-v1 \
  --set-c-output data/processed/set-c-v2 --set-d-output data/processed/set-d-v1
```

Train with `train-boosted ... --set-c-features data/processed/set-c-v2`, and add `--set-d-features data/processed/set-d-v1` for Set D (delay tasks only). `freeze-experiment` takes the same options.

## Set C v2

The 23 Set C columns with the same definitions ([`SET_C_FEATURES.md`](SET_C_FEATURES.md)). Every study flight was found in BTS, with identical cancellation and departure-delay outcomes.

## Set D: the previous leg

| Column | Meaning |
| --- | --- |
| `prior_turn_minutes` | scheduled time between the previous arrival and this departure |
| `prior_dep_delay` | previous departure delay, if it had departed by the cutoff |
| `prior_arr_delay` | previous arrival delay, if it had landed by the cutoff |
| `prior_overdue_minutes` | minutes past the scheduled arrival at the cutoff, if it had not landed |

A previous leg is **linked** when the same tail number flew it, it was scheduled within 24 hours, it was due at this flight's origin, and due before this departure. The Set D models are trained and used only on linked flights; all others keep their Set C score. `prior_link` marks which is which and is not a model input.

The rule matters for leakage. In 2022 the unlinked chains (a few percent) were delayed about three times as often as linked ones, so a model that could see the broken chain would learn something that comes from how the records were written after the fact. Cancellation gets no previous-leg inputs for the same reason: canceled flights often have no tail number.

**Limit.** BTS records the aircraft that actually flew. The aircraft assigned 60 minutes before departure can differ, so Set D results are somewhat optimistic, by an amount these data cannot measure. Using information one hour older lowered the pilot's delay AP from 0.71 to 0.65.

## Frozen models

| Feature set | Manifest | Tasks |
| --- | --- | --- |
| A, B | `frozen/freeze_manifest_set_a.json`, `_set_b.json` (unchanged) | all three |
| C v2 | `frozen/freeze_manifest.json` | all three |
| D | `frozen/freeze_manifest_set_d.json` | delay_15, delay_minutes |

All four are signed and `frozen`. The 2023 history was then built with `--include-holdout` and scored once with:

```bash
python -m flight_delay_prediction score-holdout \
  --models artifacts/frozen-v1-set-a artifacts/frozen-v1-set-b artifacts/frozen-v2-set-c artifacts/frozen-v2-set-d \
  --signed frozen/freeze_manifest_set_a.json frozen/freeze_manifest_set_b.json \
           frozen/freeze_manifest.json frozen/freeze_manifest_set_d.json \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 \
  --set-c-features data/processed/set-c-v2-all --set-d-features data/processed/set-d-v1-all \
  --output artifacts/holdout-2023
```

## Rehearsal on 2022

These check the pipeline. They are **not results**: parts of 2022 chose settings and calibrated the models.

| Task (2022) | A | B | C v2 | D |
| --- | --- | --- | --- | --- |
| Cancellation, AP | 0.037 | 0.156 | 0.385 | not used |
| Delay ≥ 15 min, AP | 0.360 | 0.399 | 0.478 | 0.706 |
| Delay minutes, MAE | 15.26 | 15.22 | 14.64 | 11.73 |

94.7% of operated 2022 flights had a linked previous leg.

## Serving

`InferenceService` loads Set C v2 unchanged. For Set D, wrap it:

```python
service = PreviousLegService(set_c_service, set_d_manifest, trusted_manifest_sha256=digest)
service.predict(schedule, weather=weather, context=context, prior=store.prior_leg(flight_id))
```

`ReplayStore(..., set_d=directory)` reads the prior-leg row. The Streamlit app and the SHAP explanations use Set D for linked flights.
