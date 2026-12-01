import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from flight_delay_prediction.data.study import load_study_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/data/study.toml"


class StudyConfigTests(unittest.TestCase):
    def setUp(self):
        self.study = load_study_config(CONFIG_PATH)

    def test_split_boundaries_use_inclusive_service_dates(self):
        cases = {
            date(2018, 12, 31): None,
            date(2019, 1, 1): "train",
            date(2021, 12, 31): "train",
            date(2022, 1, 1): "validation",
            date(2022, 12, 31): "validation",
            date(2023, 1, 1): "test",
            date(2023, 8, 31): "test",
            date(2023, 9, 1): None,
        }
        for service_date, split in cases.items():
            with self.subTest(service_date=service_date):
                self.assertEqual(self.study.split_for(service_date), split)

    def test_cutoff_uses_elapsed_time_across_fall_dst_change(self):
        departure = datetime(2022, 11, 6, 2, 15, tzinfo=ZoneInfo("America/New_York"))
        self.assertEqual(
            self.study.prediction_cutoff(departure),
            datetime(2022, 11, 6, 6, 15, tzinfo=timezone.utc),
        )

    def test_cutoff_requires_time_zone(self):
        with self.assertRaisesRegex(ValueError, "time zone"):
            self.study.prediction_cutoff(datetime(2022, 1, 1, 12))

    def test_rejects_overlapping_splits(self):
        original = CONFIG_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            invalid_config = Path(directory) / "study.toml"
            invalid_config.write_text(
                original.replace("start = 2022-01-01", "start = 2021-12-31"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_study_config(invalid_config)
