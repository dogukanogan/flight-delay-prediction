import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq

from flight_delay_prediction.data.kaggle import ingest_kaggle
from flight_delay_prediction.data.study import load_study_config

ROOT = Path(__file__).resolve().parents[2]
HEADER = (
    "FL_DATE", "DOT_CODE", "FL_NUMBER", "ORIGIN", "DEST", "CRS_DEP_TIME",
    "CRS_ELAPSED_TIME", "DISTANCE", "CANCELLED", "DEP_DELAY", "DIVERTED", "ORIGIN_CITY",
)


class KaggleIngestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.archive = self.directory / "flights.zip"
        self.output = self.directory / "staged"
        self.study = load_study_config(ROOT / "configs/data/study.toml")

    def write_archive(self, contents):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("fixture.csv", contents)

    def test_reconciles_rows_across_chunks_and_preserves_raw_columns(self):
        records = [
            ("2021-12-31", "99001", "0001", "JFK", "BOS", "0030", "71", "187",
             "0.0", "-6.0", "0.0", "New York, NY"),
            ("2022-01-01", "99001", "9902", "JFK", "BOS", "2400", "71", "187",
             "1.0", "", "0.0", "New York, NY"),
            ("2021-12-31", "99001", "9903", "JFK", "BOS", "1330", "71", "187",
             "0.0", "15.0", "0.0", "New York, NY"),
            ("invalid-date",) + ("",) * 11,
            ("2023-09-01",) + ("",) * 11,
            ("2022-01-01",),
        ]
        buffer = io.StringIO()
        csv.writer(buffer).writerows([HEADER, *records])
        self.write_archive(buffer.getvalue())

        report = ingest_kaggle(self.archive, self.output, self.study, chunk_size=2)

        self.assertEqual(report["rows_read"], 6)
        self.assertEqual(report["rows_written"], 3)
        self.assertEqual(report["rows_rejected"], 3)
        self.assertEqual(report["months_written"], 2)
        self.assertEqual(report["rows_by_service_month"], {"2021-12": 2, "2022-01": 1})
        self.assertEqual(json.loads((self.output / "ingest_report.json").read_text()), report)
        with (self.output / "rejected_rows.csv").open(newline="") as rejected:
            self.assertEqual(list(csv.reader(rejected)), [
                ["source_record", "reason"],
                ["4", "invalid_service_date"],
                ["5", "outside_study_window"],
                ["6", "wrong_column_count"],
            ])

        december = pq.ParquetFile(self.output / "service_month=2021-12/flights.parquet")
        january = pq.ParquetFile(self.output / "service_month=2022-01/flights.parquet")
        self.assertEqual(december.metadata.num_row_groups, 2)
        self.assertEqual(december.schema_arrow.names, list(HEADER))
        self.assertEqual(december.read().to_pylist()[0], dict(zip(HEADER, records[0])))
        self.assertEqual(january.read().to_pylist()[0]["CRS_DEP_TIME"], "2400")
        self.assertIsNone(january.read().to_pylist()[0]["DEP_DELAY"])

    def test_invalid_header_does_not_publish_output(self):
        self.write_archive("FL_DATE,ORIGIN\n")
        with self.assertRaisesRegex(ValueError, "Missing required CSV columns"):
            ingest_kaggle(self.archive, self.output, self.study)
        self.assertFalse(self.output.exists())

    def test_malformed_csv_does_not_publish_partial_output(self):
        first = "2022-01-01,99001,1,JFK,BOS,0030,71,187,0,0,0,Boston"
        self.write_archive(",".join(HEADER) + "\n" + first + '\n"Unclosed value\n')
        with self.assertRaises(csv.Error):
            ingest_kaggle(self.archive, self.output, self.study, chunk_size=1)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.directory.iterdir()), [self.archive])

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "sentinel"
        sentinel.write_text("keep this", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "Output already exists"):
            ingest_kaggle(self.archive, self.output, self.study)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep this")
