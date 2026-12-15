# Set A Labels and Dataset Manifest

The label builder joins the monthly Kaggle staging files to the [Set A schedule features](SET_A_SCHEDULE.md) and applies the target rules in the [schedule data contract](SCHEDULE_DATA_CONTRACT.md). It reuses the schedule builder's key, duplicate, and conflict handling, so features and labels cover the same flights.

## Build

Run it after `build-set-a`. Use a new output directory for each build.

```sh
python -m flight_delay_prediction build-labels \
  --staged data/staged/kaggle-v7 \
  --features data/processed/set-a-v1 \
  --output data/processed/set-a-v2-labels
```

| Output | Contents |
| --- | --- |
| `split=NAME/service_month=YYYY-MM/labels.parquet` | One label row per feature flight ID, with the same split and month partitioning as the features |
| `labels_report.json` | Rows by split, source rows left unlabeled by reason, and task counts by split |
| `manifest.json` | Source archive and airport reference checksums, split ranges, model input allowlist, feature and label schemas, exclusions, task eligibility counts, build information, and a SHA-256 for every feature and label file |

The build fails and publishes nothing if a feature flight ID has no label row or if a month's feature and label IDs differ. A source flight with no retained feature row, such as the DST-ambiguous departure, stays unlabeled.

## Load

`flight_delay_prediction.data.dataset` joins features and labels per split by `flight_id`. Development loading reads only `train` and `validation`. The January–August 2023 `test` split raises `PermissionError` unless the caller passes `allow_holdout=True`, which only the frozen evaluation should do.

```python
from pathlib import Path
from flight_delay_prediction.data.dataset import load_development

table = load_development(Path("data/processed/set-a-v1"), Path("data/processed/set-a-v2-labels"))
```

Filter by `cancellation_eligible` or `delay_eligible` for each task before training or scoring.

## Audited snapshot (Kaggle v7)

| Split | Rows | Cancellation eligible | Cancelled | Delay eligible | Delay ≥ 15 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,848,655 | 1,848,655 | 52,883 | 1,795,772 | 284,393 |
| Validation | 687,860 | 687,860 | 18,448 | 669,412 | 142,683 |
| Test | 463,484 | 463,484 | 7,809 | 455,675 | 103,956 |

Features and labels match one-to-one at 2,999,999 rows. The 1,496 canceled flights with a recorded delay from the raw audit appear as 800 train, 427 validation, and 269 test rows. They stay eligible for cancellation only.
