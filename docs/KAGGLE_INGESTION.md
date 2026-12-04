# Kaggle Ingestion

The ingestion command stages the Kaggle flight archive for Set A. Use the version 7 ZIP described in the [dataset audit](KAGGLE_DATA_AUDIT.md). Keep the ZIP and the generated partitions under the ignored `data/` directory.

From the repository root, with the project installed, run:

```sh
python -m flight_delay_prediction ingest-kaggle \
  --archive data/raw/kaggle/flights_sample_3m-v7.zip \
  --output data/staged/kaggle-v7
```

The output directory must be new. The default chunk size is 100,000 CSV records. Use `--chunk-size` to reduce it, or `--config` to select a different study configuration. The command streams the single CSV member directly from the ZIP. It publishes the output only after successfully closing all partition files.

| Output | Contents |
| --- | --- |
| `service_month=YYYY-MM/flights.parquet` | One file per origin-local service month, with one row group per chunk that contains rows for that month |
| `ingest_report.json` | Archive name and SHA-256, CSV member, source columns, counts by month and rejection reason, and overall counts |
| `rejected_rows.csv` | Rejected source record numbers and reasons. Numbering starts at 1 after the header |

All source fields are retained as strings. Empty fields become null. Identifiers, outcome values, and times such as `0030` retain their raw representation. A wrong column count, invalid `FL_DATE`, or date outside the configured splits is a row rejection. An invalid header, broken CSV quoting, or archive error stops the build. Time-zone conversion, flight identity, deduplication, and model eligibility are handled in later stages.

For the audited archive, expect **3,000,000 input and output rows, 56 monthly partitions, and zero rejected rows**. Compare the report's monthly counts with the [coverage table](KAGGLE_DATA_AUDIT.md#coverage).
