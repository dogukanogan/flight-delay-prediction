import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.data.weather import WEATHER_COLUMNS, build_weather_features

from .test_schedule import flight

ROOT = Path(__file__).resolve().parents[2]


def utc(hour, minute):
    return datetime(2022, 1, 15, hour, minute, tzinfo=timezone.utc)


def observation(station, when, temp, missing=False):
    row = {"isd_station_id": station, "obs_time_utc": when, "obs_missing": missing}
    for source in WEATHER_COLUMNS:
        row[source] = None
    row.update(temp_c=temp, wx_fog=False, speci_count_1h=0, ceiling_unlimited=False)
    return row


class SetBWeatherTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        staged = self.directory / "staged" / "service_month=2022-01"
        staged.mkdir(parents=True)
        # JFK 08:30 local is 13:30Z, so the cutoff is 12:30Z. LAX 08:30 local is 16:30Z, cutoff 15:30Z.
        rows = [
            flight("2022-01-15", "1", "0830"),                                  # JFK -> BOS (no reference)
            flight("2022-01-15", "2", "0830", ORIGIN="LAX", DEST="JFK"),
            flight("2022-01-15", "3", "0830", ORIGIN="SEA", DEST="JFK"),        # SEA has no station
        ]
        pq.write_table(pa.Table.from_pylist(rows), staged / "flights.parquet")
        self.airports = self.directory / "airports.parquet"
        pq.write_table(pa.table({
            "iata_code": ["JFK", "LAX", "SEA"],
            "iana_timezone": ["America/New_York", "America/Los_Angeles", "America/Los_Angeles"],
            "isd_station_id": ["S_JFK", "S_LAX", None],
            "latitude": [40.6, 33.9, 47.4], "longitude": [-73.8, -118.4, -122.3],
            "elevation_m": [4.0, 38.0, 131.0],
        }), self.airports)
        study = load_study_config(ROOT / "configs/data/study.toml")
        self.features = self.directory / "features"
        build_schedule_features(self.directory / "staged", self.airports, self.features, study)
        self.weather = self.directory / "weather.parquet"
        observations = [
            observation("S_JFK", utc(11, 53), 1.0),
            observation("S_JFK", utc(12, 30), 2.0),             # exactly at the cutoff
            observation("S_JFK", utc(12, 53), 3.0),             # after the cutoff
            observation("S_JFK", utc(12, 10), 99.0, missing=True),
            observation("S_LAX", utc(9, 50), 5.0),              # 5 h 40 min before the cutoff
            observation("S_LAX", utc(15, 53), 6.0),             # after the cutoff
        ]
        table = pa.Table.from_pylist(observations)
        table = table.set_column(
            table.schema.get_field_index("obs_time_utc"), "obs_time_utc",
            table["obs_time_utc"].cast(pa.timestamp("us", tz="UTC")),
        )
        pq.write_table(table, self.weather)

    def build(self, name="set-b", **options):
        return build_weather_features(self.features, self.airports, self.weather, self.directory / name, **options)

    def read(self, name="set-b"):
        table = pq.read_table(next((self.directory / name).glob("split=*/service_month=*/weather.parquet")))
        return {row["flight_id"].split("|")[2]: row for row in table.to_pylist()}

    def test_uses_latest_observation_at_or_before_cutoff_not_the_hour_bucket(self):
        self.build()
        rows = self.read()
        jfk = rows["1"]
        self.assertEqual(jfk["origin_wx_temp_c"], 2.0)       # the 12:30 report, not 12:53 or the missing one
        self.assertEqual(jfk["origin_wx_age_minutes"], 0.0)
        self.assertFalse(jfk["origin_wx_missing"])
        self.assertEqual(jfk["origin_wx_obs_time_utc"], utc(12, 30))
        self.assertEqual(jfk["origin_elevation_m"], 4.0)

    def test_report_lag_pushes_the_join_earlier(self):
        self.build(report_lag_minutes=15)
        jfk = self.read()["1"]
        self.assertEqual(jfk["origin_wx_temp_c"], 1.0)
        self.assertEqual(jfk["origin_wx_age_minutes"], 37.0)

    def test_missing_station_unknown_airport_and_too_old_observation_are_flagged(self):
        report = self.build()
        rows = self.read()
        self.assertTrue(rows["1"]["destination_wx_missing"])       # BOS is not in the reference
        self.assertIsNone(rows["1"]["destination_wx_temp_c"])
        self.assertTrue(rows["3"]["origin_wx_missing"])            # SEA has no station
        # The LAX report 340 minutes old is kept but stale, the next one is after the cutoff.
        self.assertEqual(rows["2"]["origin_wx_temp_c"], 5.0)
        self.assertEqual(rows["2"]["origin_wx_age_minutes"], 340.0)
        self.assertTrue(rows["2"]["origin_wx_stale"])
        self.assertFalse(rows["1"]["origin_wx_stale"])
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["origin_matched"], 2)
        far = self.build("set-b-strict", max_age_minutes=300)
        self.assertEqual(far["origin_matched"], 1)
        self.assertTrue(self.read("set-b-strict")["2"]["origin_wx_missing"])

    def test_preserves_every_feature_row_and_writes_coverage_files(self):
        report = self.build()
        features = pq.read_table(next(self.features.glob("split=*/service_month=*/features.parquet")))
        weather = pq.read_table(next((self.directory / "set-b").glob("split=*/service_month=*/weather.parquet")))
        self.assertEqual(features["flight_id"].to_pylist(), weather["flight_id"].to_pylist())
        saved = json.loads((self.directory / "set-b" / "weather_report.json").read_text())
        self.assertEqual(saved["join_rule"], "latest observation with obs_time_utc <= cutoff_utc - report_lag_minutes")
        self.assertEqual(len(saved["weather_sha256"]), 64)
        with (self.directory / "set-b" / "coverage_by_origin.csv").open(newline="") as stream:
            self.assertEqual({row["origin"] for row in csv.DictReader(stream)}, {"JFK", "LAX", "SEA"})
        self.assertNotIn("origin_wx_obs_time_utc", report["model_inputs"])

    def test_refuses_overwrite_and_bad_parameters(self):
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        with self.assertRaises(ValueError):
            self.build("other", report_lag_minutes=-1)


if __name__ == "__main__":
    unittest.main()
