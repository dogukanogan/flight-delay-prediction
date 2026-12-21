import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flight_delay_prediction.data.set_c import (
    build_set_c, calendar_columns, compute_columns, federal_holidays, observed_date, window_sums,
)
from flight_delay_prediction.models.train_boosted import run_boosted

from models.synthetic import build_dataset

MONTHS = (("2021-12", 400, 1), ("2022-02", 150, 1000), ("2022-08", 150, 2000), ("2023-02", 50, 3000))
ZERO_PRIOR = {"cancel_rate": 0.0, "delay15_rate": 0.0, "mean_delay_minutes": 0.0}


class HolidayTests(unittest.TestCase):
    def test_known_dates(self):
        self.assertEqual(federal_holidays(2022)[date(2022, 11, 24)], "Thanksgiving Day")
        self.assertIn(date(2019, 5, 27), federal_holidays(2019))
        self.assertIn(date(2023, 9, 4), federal_holidays(2023))
        self.assertIn(date(2022, 1, 17), federal_holidays(2022))
        self.assertNotIn(date(2020, 6, 19), federal_holidays(2020))
        self.assertIn(date(2021, 6, 19), federal_holidays(2021))

    def test_weekend_holidays_are_observed_on_the_nearest_weekday(self):
        self.assertEqual(observed_date(date(2022, 1, 1)), date(2021, 12, 31))   # Saturday
        self.assertEqual(observed_date(date(2022, 12, 25)), date(2022, 12, 26))  # Sunday
        self.assertEqual(observed_date(date(2020, 7, 4)), date(2020, 7, 3))
        self.assertEqual(observed_date(date(2022, 7, 4)), date(2022, 7, 4))

    def test_calendar_columns_separate_actual_and_observed_dates(self):
        days = pd.Series([date(2021, 12, 31), date(2022, 1, 1), date(2022, 1, 2), date(2022, 6, 1)])
        columns = calendar_columns(days)
        self.assertEqual(list(columns["cal_is_holiday_actual"]), [0, 1, 0, 0])
        self.assertEqual(list(columns["cal_is_holiday_observed"]), [1, 0, 0, 0])
        self.assertEqual(list(columns["cal_days_to_next_holiday"][:3]), [0, 0, 14])
        self.assertEqual(columns["cal_days_since_holiday"][1], 0)
        self.assertEqual(columns["cal_days_since_holiday"][2], 1)
        self.assertEqual(columns["cal_day_of_week"][1], 5)  # Saturday
        self.assertEqual(columns["cal_month"][3], 6)


class WindowTests(unittest.TestCase):
    def test_window_sums_match_a_brute_force_count(self):
        rng = np.random.default_rng(0)
        keys = rng.integers(0, 5, 400)
        minutes = rng.integers(10_000, 20_000, 400)
        values = rng.integers(0, 3, (400, 2)).astype(float)
        low, high = minutes - 300, minutes + 20
        result = window_sums(keys, minutes, values, keys, low, high, "right", "right")
        for i in range(0, 400, 17):
            used = (keys == keys[i]) & (minutes > low[i]) & (minutes <= high[i])
            np.testing.assert_allclose(result[i], values[used].sum(axis=0))


def flight_frame():
    base = datetime(2022, 3, 1, tzinfo=timezone.utc)
    rows = []
    # name, scheduled UTC hours:minutes, cancelled, delay
    for name, hour, minute, cancelled, delay in (
        ("A", 8, 0, 0, 10), ("B", 10, 30, 0, 45), ("C", 11, 30, 0, 20),
        ("D", 10, 45, 1, None), ("Q", 12, 30, 0, 0), ("E", 12, 45, 0, 0),
    ):
        scheduled = base + timedelta(hours=hour, minutes=minute)
        operated = cancelled == 0
        rows.append({
            "name": name, "scheduled_departure_utc": scheduled, "cutoff_utc": scheduled - timedelta(minutes=60),
            "origin": "JFK", "destination": "BOS", "carrier_dot_id": 1, "scheduled_elapsed_minutes": 60.0,
            "service_date": date(2022, 3, 1), "cancelled": float(cancelled),
            "departure_delay_minutes": float(delay) if delay is not None else np.nan,
            "cancellation_eligible": True, "delay_eligible": operated,
            "delay_15_target": float(delay >= 15) if operated else np.nan,
            "nonnegative_delay_target_minutes": float(max(delay, 0)) if operated else np.nan,
        })
    return pd.DataFrame(rows)


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.frame = flight_frame()
        self.columns = compute_columns(self.frame, ZERO_PRIOR, 1e-9)
        self.q = int(self.frame.index[self.frame["name"] == "Q"][0])

    def test_only_flights_known_by_the_cutoff_count(self):
        # Cutoff 11:30. Known: A at 08:10, D (canceled) at 10:45, B at 11:15. C is known at 11:50.
        self.assertEqual(self.columns["origin_24h_flights"][self.q], 3)
        self.assertAlmostEqual(self.columns["origin_24h_cancel_rate"][self.q], 1 / 3, places=6)
        self.assertAlmostEqual(self.columns["origin_24h_delay15_rate"][self.q], 1 / 2, places=6)
        self.assertAlmostEqual(self.columns["origin_24h_mean_delay_minutes"][self.q], (10 + 45) / 2, places=5)

    def test_an_outcome_lag_hides_recent_flights(self):
        lagged = compute_columns(self.frame, ZERO_PRIOR, 1e-9, lag_minutes=30)
        # B (known 11:15) and D (10:45) now become known at 11:45 and 11:15; only A and D remain
        self.assertEqual(lagged["origin_24h_flights"][self.q], 2)

    def test_short_window_drops_old_flights(self):
        self.assertEqual(self.columns["origin_3h_flights"][self.q], 2)  # A fell out of the window
        self.assertAlmostEqual(self.columns["origin_3h_delay15_rate"][self.q], 1.0, places=6)

    def test_a_flight_never_counts_itself(self):
        first = int(self.frame.index[self.frame["name"] == "A"][0])
        self.assertEqual(self.columns["origin_24h_flights"][first], 0)
        self.assertEqual(self.columns["route_28d_flights"][first], 0)

    def test_scheduled_traffic_excludes_the_flight_itself(self):
        self.assertEqual(self.columns["traffic_origin_deps_pm30"][self.q], 1)   # E at 12:45
        self.assertEqual(self.columns["traffic_dest_arrs_pm30"][self.q], 1)     # E arrives 13:45

    def test_sparse_windows_shrink_toward_the_prior(self):
        prior = {"cancel_rate": 0.1, "delay15_rate": 0.3, "mean_delay_minutes": 12.0}
        columns = compute_columns(self.frame, prior, 10.0)
        first = int(self.frame.index[self.frame["name"] == "A"][0])
        self.assertAlmostEqual(columns["origin_24h_delay15_rate"][first], 0.3)
        self.assertAlmostEqual(columns["origin_24h_mean_delay_minutes"][first], 12.0)
        self.assertAlmostEqual(columns["origin_24h_delay15_rate"][self.q], (1 + 10 * 0.3) / (2 + 10))


class BuildTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.features, self.labels, self.weather = build_dataset(self.directory, MONTHS, with_weather=True)

    def test_build_skips_the_holdout_and_keeps_flight_membership(self):
        output = self.directory / "set-c"
        report = build_set_c(self.features, self.labels, output, verify_rows=100)
        self.assertFalse(report["holdout_included"])
        self.assertEqual(set(report["rows_by_split"]), {"train", "validation"})
        self.assertFalse(list(output.glob("split=test")))
        self.assertEqual(report["point_in_time_violations"], 0)
        for split in ("train", "validation"):
            built = {p.parent.name: pq.read_table(p) for p in output.glob(f"split={split}/*/set_c.parquet")}
            source = {p.parent.name: pq.read_table(p) for p in self.features.glob(f"split={split}/*/features.parquet")}
            self.assertEqual(built.keys(), source.keys())
            for month, table in built.items():
                self.assertEqual(sorted(table["flight_id"].to_pylist()), sorted(source[month]["flight_id"].to_pylist()))
        with self.assertRaises(FileExistsError):
            build_set_c(self.features, self.labels, output)

    def test_holdout_outcomes_do_not_change_development_columns(self):
        without = build_set_c(self.features, self.labels, self.directory / "dev")
        with_test = build_set_c(self.features, self.labels, self.directory / "all", include_holdout=True)
        self.assertEqual(set(with_test["rows_by_split"]), {"train", "validation", "test"})
        for month in ("2021-12", "2022-02", "2022-08"):
            split = "train" if month == "2021-12" else "validation"
            a = pq.read_table(self.directory / f"dev/split={split}/service_month={month}/set_c.parquet").to_pandas()
            b = pq.read_table(self.directory / f"all/split={split}/service_month={month}/set_c.parquet").to_pandas()
            pd.testing.assert_frame_equal(a.sort_values("flight_id").reset_index(drop=True),
                                          b.sort_values("flight_id").reset_index(drop=True))
        del without

    def test_boosted_run_labels_the_feature_set_and_refuses_a_holdout_build(self):
        set_c = self.directory / "set-c"
        build_set_c(self.features, self.labels, set_c, verify_rows=50)
        manifest = run_boosted(self.features, self.labels, self.directory / "run-ac", trials=1,
                               tune_rows=150, seed=3, set_c=set_c)
        self.assertEqual(manifest["feature_set"], "A+C")
        self.assertEqual(manifest["set_c"]["model_input_count"], 23)
        manifest = run_boosted(self.features, self.labels, self.directory / "run-c", trials=1, tune_rows=150,
                               seed=3, weather=self.weather, set_c=set_c)
        self.assertEqual(manifest["feature_set"], "C")
        full = self.directory / "set-c-all"
        build_set_c(self.features, self.labels, full, include_holdout=True)
        with self.assertRaisesRegex(ValueError, "holdout"):
            run_boosted(self.features, self.labels, self.directory / "run-bad", trials=1, set_c=full)


if __name__ == "__main__":
    unittest.main()
