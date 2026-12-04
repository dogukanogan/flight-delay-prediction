import csv
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.fixture import FEATURE_COLUMNS
from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config

ROOT = Path(__file__).resolve().parents[2]


def flight(service_date, number, departure="0830", **overrides):
    return {
        "FL_DATE": service_date, "DOT_CODE": "099001", "FL_NUMBER": number,
        "ORIGIN": "JFK", "DEST": "BOS", "CRS_DEP_TIME": departure,
        "CRS_ELAPSED_TIME": "75", "DISTANCE": "187",
        "CANCELLED": "0", "DEP_DELAY": "5", "DIVERTED": "0",
        **overrides,
    }


class SetAScheduleTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.staged = self.directory / "staged"
        self.output = self.directory / "set-a"
        self.airports = self.directory / "airports.parquet"
        pq.write_table(pa.table({
            "iata_code": ["JFK", "LAX"],
            "iana_timezone": ["America/New_York", "America/Los_Angeles"],
        }), self.airports)
        self.study = load_study_config(ROOT / "configs/data/study.toml")

    def stage(self, month, rows):
        partition = self.staged / f"service_month={month}"
        partition.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), partition / "flights.parquet")

    def build(self):
        return build_schedule_features(self.staged, self.airports, self.output, self.study)

    def read_features(self, split, month):
        path = self.output / f"split={split}" / f"service_month={month}" / "features.parquet"
        return pq.ParquetFile(path).read()

    def test_uses_service_date_for_splits_and_handles_midnight_rollover(self):
        self.stage("2021-12", [flight("2021-12-31", "0001", "2400")])
        self.stage("2022-01", [flight("2022-01-01", "2", "030", ORIGIN=" laX ", DEST="SFO")])
        self.stage("2023-08", [flight("2023-08-31", "3", "2345", DISTANCE=None)])
        report = self.build()
        self.assertEqual(report["rows_by_split"], {"train": 1, "validation": 1, "test": 1})

        training = self.read_features("train", "2021-12")
        self.assertEqual(set(training.column_names), FEATURE_COLUMNS)
        first = training.to_pylist()[0]
        self.assertEqual(first["flight_id"], "2021-12-31|99001|1|JFK|BOS|2400")
        self.assertEqual(first["service_date"], date(2021, 12, 31))
        self.assertEqual(first["scheduled_departure_utc"], datetime(2022, 1, 1, 5, tzinfo=timezone.utc))
        self.assertEqual(first["cutoff_utc"], datetime(2022, 1, 1, 4, tzinfo=timezone.utc))

        validation = self.read_features("validation", "2022-01").to_pylist()[0]
        self.assertEqual(validation["flight_id"], "2022-01-01|99001|2|LAX|SFO|0030")
        self.assertEqual(
            validation["cutoff_utc"], datetime(2022, 1, 1, 7, 30, tzinfo=timezone.utc)
        )
        holdout = self.read_features("test", "2023-08").to_pylist()[0]
        self.assertEqual(
            holdout["scheduled_departure_utc"], datetime(2023, 9, 1, 3, 45, tzinfo=timezone.utc)
        )
        self.assertIsNone(holdout["distance_miles"])

    def test_excludes_both_types_of_unresolved_dst_time(self):
        self.stage("2022-03", [
            flight("2022-03-13", "1", "0230"),
            flight("2022-03-13", "2", "0330"),
        ])
        self.stage("2022-11", [
            flight("2022-11-06", "3", "0130"),
            flight("2022-11-06", "4", "0230"),
        ])
        report = self.build()
        self.assertEqual(report["rows_read"], 4)
        self.assertEqual(report["rows_written"], 2)
        self.assertEqual(report["exclusions_by_reason"], {
            "ambiguous_local_departure": 1, "nonexistent_local_departure": 1,
        })
        spring = self.read_features("validation", "2022-03").to_pylist()[0]
        self.assertEqual(spring["cutoff_utc"], datetime(2022, 3, 13, 6, 30, tzinfo=timezone.utc))
        fall = self.read_features("validation", "2022-11").to_pylist()[0]
        self.assertEqual(fall["scheduled_departure_utc"], datetime(2022, 11, 6, 7, 30, tzinfo=timezone.utc))

    def test_deduplicates_identical_rows_and_quarantines_conflicting_keys(self):
        first = flight("2022-01-01", "1")
        self.stage("2022-01", [
            first, dict(first),
            flight("2022-01-01", "2"),
            flight("2022-01-01", "2", DEP_DELAY="15"),
            flight("2022-01-01", "3", ORIGIN="ZZZ"),
            flight("2022-01-01", "4", "2500"),
            flight("2022-02-01", "5"),
        ])
        report = self.build()
        self.assertEqual((report["rows_read"], report["rows_written"], report["rows_excluded"]), (7, 1, 6))
        self.assertEqual(report["exclusions_by_reason"], {
            "identical_duplicate": 1, "conflicting_flight_key": 2,
            "missing_origin_timezone": 1, "invalid_flight_key": 1, "wrong_service_month": 1,
        })
        with (self.output / "excluded_rows.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        conflicts = [row for row in rows if row["reason"] == "conflicting_flight_key"]
        self.assertEqual({row["source_row"] for row in conflicts}, {"3", "4"})
        self.assertEqual({row["flight_id"] for row in conflicts}, {"2022-01-01|99001|2|JFK|BOS|0830"})

    def test_conflicting_airport_reference_does_not_publish_output(self):
        self.stage("2022-01", [flight("2022-01-01", "1")])
        pq.write_table(pa.table({
            "iata_code": ["JFK", "JFK"],
            "iana_timezone": ["America/New_York", "America/Chicago"],
        }), self.airports)
        with self.assertRaisesRegex(ValueError, "Conflicting time zones for airport JFK"):
            self.build()
        self.assertFalse(self.output.exists())
