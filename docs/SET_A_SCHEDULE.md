# Set A Schedule Features

The schedule builder consumes the [monthly Kaggle staging files](KAGGLE_INGESTION.md) and writes typed, label-free features using the [schedule data contract](SCHEDULE_DATA_CONTRACT.md).

## Airport time zones

Use `airports_reference.parquet` from [Arimancy's BTS Flights and Observed Airport Weather dataset](https://huggingface.co/datasets/Arimancy/bts-flights-weather), licensed under CC BY 4.0. The build uses the `iata_code` and `iana_timezone` columns of the reference crosswalk.

```sh
mkdir -p data/raw/arimancy
curl -fL 'https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/417479c/airports_reference.parquet' \
  -o data/raw/arimancy/airports_reference.parquet
```

The audited reference SHA-256 is `a8110b7368a8f84637e10b839adfd1a88b1b4b6789e0c398cc496754ac9fe823`. The schedule report records the SHA-256 of the reference used.

## Build

From the repository root with the project installed, run:

```sh
python -m flight_delay_prediction build-set-a \
  --staged data/staged/kaggle-v7 \
  --airports data/raw/arimancy/airports_reference.parquet \
  --output data/processed/set-a-v1
```

| Output | Contents |
| --- | --- |
| `split=NAME/service_month=YYYY-MM/features.parquet` | One scheduled flight per ID, with dates and UTC timestamps stored as typed Parquet columns |
| `schedule_report.json` | Input and output counts, exclusions by reason, rows by split and service month, and airport reference checksum |
| `excluded_rows.csv` | Input partition, one-based row position within that partition, flight ID when available, and exclusion reason |

The service date stays origin-local even when the UTC departure falls on another day. A local `2400` departure rolls forward for timestamp conversion while preserving its service date and flight ID. Schedules in a daylight-saving gap or overlap are excluded when the local time alone does not identify one valid UTC instant.

A duplicate is retained once only if the staged source rows are identical. All rows for conflicting keys are excluded, including conflicts in outcome fields, so the later label join has an unambiguous source row. The output feature tables contain the approved schedule inputs and metadata only. The test features are stored separately under `split=test`.
