import json
import tempfile
import unittest
from pathlib import Path

from flight_delay_prediction.data.fixture import load_schedule_fixture
from flight_delay_prediction.data.study import load_study_config

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/data_contract"


class ScheduleFixtureTests(unittest.TestCase):
    def setUp(self):
        self.study = load_study_config(ROOT / "configs/data/study.toml")

    def test_join_by_flight_id_and_verify_expected_cases(self):
        flights = load_schedule_fixture(
            FIXTURE / "features.json", FIXTURE / "labels.json", self.study
        )
        expected = {
            9901: ("train", 0, True, True, 0, 14),
            9902: ("validation", 0, True, True, 1, 15),
            9903: ("validation", 1, True, False, None, None),
            9904: ("validation", 0, True, False, None, None),
            9905: ("validation", 0, True, True, 0, 0),
            9906: ("test", 0, True, True, 1, 31),
            9907: ("test", None, False, False, None, None),
        }
        self.assertEqual([row.features["flight_number"] for row in flights], list(expected))
        for flight in flights:
            number = flight.features["flight_number"]
            label = flight.labels
            with self.subTest(flight_number=number):
                self.assertEqual(flight.features["flight_id"], label["flight_id"])
                self.assertEqual(
                    (
                        flight.features["split"], label["cancelled"],
                        label["cancellation_eligible"], label["delay_eligible"],
                        label["delay_15_target"], label["nonnegative_delay_target_minutes"],
                    ),
                    expected[number],
                )
        self.assertEqual(
            set(flights[0].model_inputs),
            {"carrier_dot_id", "origin", "destination", "scheduled_departure_hhmm",
             "scheduled_elapsed_minutes", "distance_miles"},
        )

    def test_reject_duplicate_and_unmatched_ids(self):
        labels = json.loads((FIXTURE / "labels.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps(labels + [labels[0]]))
            with self.assertRaisesRegex(ValueError, "duplicate flight_id"):
                load_schedule_fixture(FIXTURE / "features.json", path, self.study)

            path.write_text(json.dumps(labels[1:]))
            with self.assertRaisesRegex(ValueError, "Missing labels"):
                load_schedule_fixture(FIXTURE / "features.json", path, self.study)

    def test_reject_targets_that_conflict_with_labels(self):
        cases = (
            (9903, "delay_eligible", True, "Delay eligibility"),  # Canceled flight.
            (9904, "nonnegative_delay_target_minutes", 0, "regression target"),  # Missing delay.
            (9902, "delay_15_target", 0, "classification target"),  # Exactly 15 minutes.
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            for number, field, value, error in cases:
                labels = json.loads((FIXTURE / "labels.json").read_text())
                label = next(row for row in labels if row["flight_id"].split("|")[2] == str(number))
                label[field] = value
                path.write_text(json.dumps(labels))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                    load_schedule_fixture(FIXTURE / "features.json", path, self.study)

    def test_reject_wrong_split_and_cutoff(self):
        cases = (
            ("split", "validation", "origin-local service date"),
            ("cutoff_utc", "2022-01-01T04:15:00Z", "prediction lead time"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.json"
            for field, value, error in cases:
                features = json.loads((FIXTURE / "features.json").read_text())
                features[0][field] = value
                path.write_text(json.dumps(features))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                    load_schedule_fixture(path, FIXTURE / "labels.json", self.study)
