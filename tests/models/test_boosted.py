import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from flight_delay_prediction.models.boosted import FAMILIES, BoostedEncoder
from flight_delay_prediction.evaluation.compare import compare_runs
from flight_delay_prediction.models.train_baselines import run_baselines
from flight_delay_prediction.models.train_boosted import run_boosted

from .synthetic import build_dataset

MONTHS = (("2021-12", 400, 1), ("2022-02", 150, 1000), ("2022-08", 150, 2000), ("2023-02", 50, 3000))


class EncoderTests(unittest.TestCase):
    def frame(self, carriers, airports, hhmm):
        return pd.DataFrame({
            "carrier_dot_id": carriers, "origin": airports, "destination": airports,
            "scheduled_departure_hhmm": hhmm, "scheduled_elapsed_minutes": [60.0] * len(hhmm),
            "distance_miles": [100.0] * len(hhmm),
        })

    def test_unseen_levels_and_minute_of_day(self):
        encoder = BoostedEncoder().fit(self.frame(["1", "2"], ["JFK", "LAX"], ["0830", "2400"]))
        new = self.frame(["9"], ["ZZZ"], ["2400"])
        light = encoder.transform(new, "lightgbm")
        self.assertTrue(light["carrier_dot_id"].isna().all())
        self.assertEqual(list(light["carrier_dot_id"].cat.categories), ["1", "2"])
        self.assertEqual(light["minute_of_day"].iloc[0], 1440)
        self.assertEqual(encoder.transform(new, "catboost")["origin"].iloc[0], "__unseen__")
        self.assertEqual(encoder.transform(self.frame(["1"], ["JFK"], ["0830"]), "xgboost")["minute_of_day"].iloc[0], 510)


class RunBoostedTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.features, self.labels = build_dataset(self.directory, MONTHS)

    def test_all_families_and_tasks_run_without_the_holdout(self):
        baselines = self.directory / "baselines"
        run_baselines(self.features, self.labels, baselines)
        output = self.directory / "boosted"
        manifest = run_boosted(
            self.features, self.labels, output, trials=2, tune_rows=200, seed=1, baselines=baselines,
        )
        self.assertFalse(manifest["holdout_used"])
        self.assertEqual(set(manifest["tasks"]), {"cancellation", "delay_15", "delay_minutes"})
        for name, task in manifest["tasks"].items():
            self.assertEqual(set(task["families"]), set(FAMILIES), name)
            self.assertEqual(task["tuning_rows"], 200)
            for family in task["families"].values():
                self.assertEqual(len(family["trial_scores"]), 2)
                self.assertIn("aside_2022_jul_dec", family["metrics"])
            self.assertIn("prevalence" if task["kind"] == "classification" else "median", task["baselines"])

        table = pq.read_table(output / "validation_predictions_delay_minutes.parquet").to_pandas()
        self.assertGreaterEqual(table[list(FAMILIES)].to_numpy().min(), 0.0)
        probabilities = pq.read_table(output / "validation_predictions_cancellation.parquet").to_pandas()
        self.assertTrue(probabilities[list(FAMILIES)].to_numpy().max() <= 1.0)
        self.assertEqual({str(d)[:7] for d in table["service_date"]}, {"2022-02", "2022-08"})
        saved = json.loads((output / "metrics.json").read_text())
        self.assertEqual(saved["tuning"]["trials_per_family"], 2)

        with self.assertRaises(FileExistsError):
            run_boosted(self.features, self.labels, output, trials=1)


class AbsoluteObjectiveTests(unittest.TestCase):
    def test_one_task_with_the_absolute_error_objective(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            features, labels = build_dataset(directory, MONTHS)
            manifest = run_boosted(features, labels, directory / "abs", trials=1, tune_rows=200, seed=2,
                                   regression_objective="absolute", only_tasks=("delay_minutes",))
            self.assertEqual(list(manifest["tasks"]), ["delay_minutes"])
            self.assertEqual(manifest["regression_objective"], "absolute")
            table = pq.read_table(directory / "abs" / "validation_predictions_delay_minutes.parquet").to_pandas()
            self.assertGreaterEqual(table[list(FAMILIES)].to_numpy().min(), 0.0)
            with self.assertRaisesRegex(ValueError, "objective"):
                from flight_delay_prediction.models.boosted import make_model
                make_model("lightgbm", "regression", {}, 1, "huber")


class FeatureSetComparisonTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.features, self.labels, self.weather = build_dataset(self.directory, MONTHS, with_weather=True)

    def test_set_b_run_matches_set_a_flights_and_compares(self):
        a = self.directory / "run-a"
        b = self.directory / "run-b"
        run_boosted(self.features, self.labels, a, trials=1, tune_rows=150, seed=3)
        manifest = run_boosted(self.features, self.labels, b, trials=1, tune_rows=150, seed=3, weather=self.weather)
        self.assertEqual(manifest["feature_set"], "B")
        self.assertEqual(manifest["weather"]["report_lag_minutes"], 0)
        self.assertGreater(manifest["weather"]["model_input_count"], 20)
        self.assertEqual(json.loads((a / "metrics.json").read_text())["feature_set"], "A")

        result = compare_runs(a, b, self.directory / "comparison", bootstrap=5, seed=1)
        self.assertEqual((result["feature_set_a"], result["feature_set_b"]), ("A", "B"))
        aside = [row for row in result["rows"] if row["window"] == "aside_2022_jul_dec"]
        self.assertEqual(len(aside), 9)
        self.assertTrue(all("ci_low" in row and row["ci_low"] <= row["ci_high"] for row in aside))
        first = next(row for row in result["rows"] if row["task"] == "delay_15")
        self.assertAlmostEqual(first["difference"], first["b"] - first["a"])
        with self.assertRaises(FileExistsError):
            compare_runs(a, b, self.directory / "comparison")

    def test_weather_that_does_not_match_the_features_is_rejected(self):
        from flight_delay_prediction.data.dataset import attach_weather, load_split

        table = load_split(self.features, self.labels, "train")
        with self.assertRaisesRegex(ValueError, "No validation weather|do not match"):
            attach_weather(table.slice(1), self.weather, "train")


if __name__ == "__main__":
    unittest.main()
