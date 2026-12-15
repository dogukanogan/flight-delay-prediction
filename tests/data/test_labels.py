import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.dataset import load_development, load_split, read_manifest
from flight_delay_prediction.data.labels import LABEL_SCHEMA, build_labels, label_row
from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config

from .test_schedule import flight

ROOT = Path(__file__).resolve().parents[2]


class LabelRuleTests(unittest.TestCase):
    def label(self, **source):
        return label_row("id", {"CANCELLED": "0", "DEP_DELAY": "5", "DIVERTED": "0", **source})

    def test_threshold_boundary(self):
        self.assertEqual(self.label(DEP_DELAY="14")["delay_15_target"], 0)
        self.assertEqual(self.label(DEP_DELAY="14.0")["delay_15_target"], 0)
        self.assertEqual(self.label(DEP_DELAY="15")["delay_15_target"], 1)
        self.assertEqual(self.label(DEP_DELAY="15.0")["nonnegative_delay_target_minutes"], 15.0)

    def test_early_departure_keeps_signed_delay_and_clips_target(self):
        row = self.label(DEP_DELAY="-7")
        self.assertEqual(row["departure_delay_minutes"], -7.0)
        self.assertEqual(row["nonnegative_delay_target_minutes"], 0.0)
        self.assertEqual(row["delay_15_target"], 0)
        self.assertTrue(row["delay_eligible"])

    def test_cancelled_flight_with_recorded_delay_is_cancellation_only(self):
        row = self.label(CANCELLED="1.0", DEP_DELAY="30")
        self.assertEqual(row["cancelled"], 1)
        self.assertEqual(row["departure_delay_minutes"], 30.0)
        self.assertTrue(row["cancellation_eligible"])
        self.assertFalse(row["delay_eligible"])
        self.assertIsNone(row["delay_15_target"])
        self.assertIsNone(row["nonnegative_delay_target_minutes"])

    def test_diverted_operated_flight_remains_delay_eligible(self):
        row = self.label(DIVERTED="1", DEP_DELAY="20")
        self.assertEqual(row["diverted"], 1)
        self.assertTrue(row["delay_eligible"])
        self.assertEqual(row["delay_15_target"], 1)

    def test_missing_and_invalid_values_stay_null(self):
        row = self.label(DEP_DELAY=None)
        self.assertTrue(row["cancellation_eligible"])
        self.assertFalse(row["delay_eligible"])
        self.assertIsNone(row["departure_delay_minutes"])
        for bad in ("nan", "inf", "abc", ""):
            self.assertIsNone(self.label(DEP_DELAY=bad)["departure_delay_minutes"], bad)
        unknown = self.label(CANCELLED=None, DEP_DELAY="40")
        self.assertIsNone(unknown["cancelled"])
        self.assertFalse(unknown["cancellation_eligible"])
        self.assertFalse(unknown["delay_eligible"])
        self.assertIsNone(self.label(CANCELLED="2")["cancelled"])
        self.assertIsNone(self.label(DIVERTED="x")["diverted"])


class BuildLabelsTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.staged = self.directory / "staged"
        self.features = self.directory / "features"
        self.labels = self.directory / "labels"
        airports = self.directory / "airports.parquet"
        pq.write_table(pa.table({
            "iata_code": ["JFK"], "iana_timezone": ["America/New_York"],
        }), airports)
        self.study = load_study_config(ROOT / "configs/data/study.toml")
        (self.staged).mkdir()
        (self.staged / "ingest_report.json").write_text(json.dumps({
            "archive_name": "fixture.zip", "archive_sha256": "abc", "csv_member": "f.csv",
            "rows_read": 9, "rows_rejected": 0,
        }))
        self.airports = airports

    def stage(self, month, rows):
        partition = self.staged / f"service_month={month}"
        partition.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), partition / "flights.parquet")

    def build(self):
        build_schedule_features(self.staged, self.airports, self.features, self.study)
        return build_labels(self.staged, self.features, self.labels, self.study)

    def stage_default(self):
        self.stage("2021-12", [
            flight("2021-12-31", "1", CANCELLED="1", DEP_DELAY="45"),
            flight("2021-12-31", "2", DEP_DELAY="14"),
            flight("2021-12-31", "3", DEP_DELAY="15", DIVERTED="1"),
            flight("2021-12-31", "4", DEP_DELAY=None),
            flight("2021-12-31", "5", CANCELLED=None, DEP_DELAY="-3"),
        ])
        self.stage("2022-03", [
            flight("2022-03-13", "6", "0230"),          # nonexistent local time
            flight("2022-03-13", "7", "0900"),
            flight("2022-03-13", "8", "0900", DEP_DELAY="1"),
            flight("2022-03-13", "8", "0900", DEP_DELAY="2"),  # conflicting
        ])
        self.stage("2023-08", [flight("2023-08-31", "9", DEP_DELAY="60")])

    def test_labels_match_features_one_to_one_and_counts_task_eligibility(self):
        self.stage_default()
        report = self.build()
        self.assertEqual(report["rows_by_split"], {"train": 5, "validation": 1, "test": 1})
        counts = report["task_counts_by_split"]["train"]
        self.assertEqual(counts["cancellation"], 4)
        self.assertEqual(counts["delay_15"], 2)
        self.assertEqual(counts["cancelled_with_recorded_delay"], 1)
        self.assertEqual(counts["delay_15_positive"], 1)
        self.assertEqual(counts["diverted"], 1)
        # Excluded feature rows stay unlabeled: DST gap row and conflicting key (2 rows).
        self.assertEqual(report["source_rows_not_labeled"]["no_retained_feature_row"], 1)
        self.assertEqual(report["source_rows_not_labeled"]["conflicting_flight_key"], 2)

        table = load_split(self.features, self.labels, "train")
        self.assertEqual(table.num_rows, 5)
        self.assertEqual(len(set(table.column("flight_id").to_pylist())), 5)
        self.assertTrue({"split", "cancelled", "delay_15_target"} <= set(table.column_names))
        self.assertEqual(
            pq.read_schema(next(self.labels.glob("split=*/service_month=*/labels.parquet"))), LABEL_SCHEMA
        )

    def test_manifest_records_source_schema_counts_and_checksums(self):
        self.stage_default()
        self.build()
        manifest = read_manifest(self.labels)
        self.assertEqual(manifest["source"]["archive_sha256"], "abc")
        self.assertEqual(manifest["feature_rows_by_split"], manifest["label_rows_by_split"])
        self.assertEqual(manifest["model_input_allowlist"][0], "carrier_dot_id")
        self.assertEqual(manifest["feature_exclusions_by_reason"]["nonexistent_local_departure"], 1)
        self.assertEqual(len([k for k in manifest["file_sha256"] if k.startswith("labels/")]), 3)
        self.assertEqual(len([k for k in manifest["file_sha256"] if k.startswith("features/")]), 3)

    def test_holdout_requires_explicit_opt_in(self):
        self.stage_default()
        self.build()
        with self.assertRaises(PermissionError):
            load_split(self.features, self.labels, "test")
        self.assertEqual(load_split(self.features, self.labels, "test", allow_holdout=True).num_rows, 1)
        self.assertEqual(load_development(self.features, self.labels).num_rows, 6)

    def test_missing_label_for_feature_row_fails_without_publishing(self):
        self.stage_default()
        build_schedule_features(self.staged, self.airports, self.features, self.study)
        # Source loses a flight that the features still contain.
        pq.write_table(pa.Table.from_pylist([flight("2023-08-30", "10")]), self.staged / "service_month=2023-08" / "flights.parquet")
        with self.assertRaisesRegex(ValueError, "no label row"):
            build_labels(self.staged, self.features, self.labels, self.study)
        self.assertFalse(self.labels.exists())

    def test_refuses_to_overwrite_output(self):
        self.stage_default()
        self.build()
        with self.assertRaises(FileExistsError):
            build_labels(self.staged, self.features, self.labels, self.study)


if __name__ == "__main__":
    unittest.main()
