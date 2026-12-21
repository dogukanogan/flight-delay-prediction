import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flight_delay_prediction.models.freeze import (
    MANIFEST_NAME, apply_sigmoid, choose_threshold, fit_sigmoid, freeze_experiment,
)
from flight_delay_prediction.models.train_boosted import run_boosted

from .synthetic import build_dataset

MONTHS = (("2021-12", 500, 1), ("2022-02", 300, 1000), ("2022-08", 500, 2000),
          ("2022-11", 500, 3000), ("2023-02", 50, 4000))


class ThresholdTests(unittest.TestCase):
    def test_picks_the_highest_f1_threshold(self):
        scores = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2])
        y = np.array([1, 1, 0, 1, 0, 0])
        threshold, f1 = choose_threshold(scores, y)
        # Predicting the top four gives 3 TP, 1 FP, 0 FN: F1 = 6 / 7. The top two gives 4 / 5.
        self.assertEqual(threshold, 0.4)
        self.assertAlmostEqual(f1, 6 / 7)

    def test_ties_go_to_the_higher_threshold(self):
        # Top one: F1 = 2 / 3. All four: 4 / 6 = 2 / 3 as well.
        scores = np.array([0.9, 0.5, 0.4, 0.3])
        y = np.array([1, 0, 0, 1])
        threshold, f1 = choose_threshold(scores, y)
        self.assertAlmostEqual(f1, 2 / 3)
        self.assertEqual(threshold, 0.9)

    def test_tied_scores_are_not_split(self):
        scores = np.array([0.5, 0.5, 0.5, 0.1])
        y = np.array([1, 0, 0, 0])
        threshold, _ = choose_threshold(scores, y)
        self.assertEqual(threshold, 0.5)
        self.assertEqual(int((scores >= threshold).sum()), 3)

    def test_a_missing_class_has_no_threshold(self):
        self.assertIsNone(choose_threshold(np.array([0.1, 0.2]), np.array([0, 0])))
        self.assertIsNone(choose_threshold(np.array([0.1, 0.2]), np.array([1, 1])))


class SigmoidTests(unittest.TestCase):
    def test_recovers_a_known_miscalibration(self):
        rng = np.random.default_rng(0)
        true_p = rng.uniform(0.02, 0.6, 40_000)
        y = (rng.random(40_000) < true_p).astype(int)
        overconfident = 1 / (1 + np.exp(-2.0 * np.log(true_p / (1 - true_p))))
        calibrator = fit_sigmoid(overconfident, y)
        error = np.abs(apply_sigmoid(calibrator, overconfident) - true_p).mean()
        self.assertLess(error, 0.02)

    def test_too_few_examples_in_a_class_gives_no_calibrator(self):
        scores = np.linspace(0.01, 0.99, 400)
        y = np.zeros(400, dtype=int)
        y[:10] = 1
        self.assertIsNone(fit_sigmoid(scores, y))


class FreezeTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.features, self.labels, self.weather = build_dataset(self.directory, MONTHS, with_weather=True)
        self.run = self.directory / "run"
        run_boosted(self.features, self.labels, self.run, trials=1, tune_rows=300, seed=5, weather=self.weather)

    def test_freeze_writes_models_calibration_thresholds_and_a_manifest(self):
        output = self.directory / "frozen"
        manifest = freeze_experiment([self.run], self.features, self.labels, output, weather=self.weather, seed=5, allow_dirty=True)
        self.assertEqual(manifest["status"], "pending_review")
        self.assertFalse(manifest["holdout_used"])
        self.assertEqual(manifest["sign_offs"], {"author": None, "reviewer": None})
        self.assertEqual(manifest["feature_set"], "B")
        self.assertEqual(json.loads((output / MANIFEST_NAME).read_text()), manifest)
        self.assertEqual(set(manifest["tasks"]), {"cancellation", "delay_15", "delay_minutes"})
        for name in ("cancellation", "delay_15"):
            entry = manifest["tasks"][name]
            self.assertIn(entry["scores_used"], ("raw", "calibrated"))
            self.assertTrue(0.0 <= entry["threshold"] <= 1.0)
            window = entry["counts"]["calibration_2022_jul_sep"]
            self.assertGreater(window["positive"] + window["negative"], 0)
            self.assertIn("f1", entry["metrics"]["threshold_2022_oct_dec"]["at_threshold"])
            self.assertLess(entry["max_difference_from_run"], 1e-3)
        regression = manifest["tasks"]["delay_minutes"]
        self.assertIn("train_median", regression["metrics"]["threshold_2022_oct_dec"])

        saved = joblib.load(output / "models" / "delay_15.joblib")
        self.assertEqual(saved["feature_set"], "B")
        scores = pd.read_parquet(output / "scores_2022_delay_15.parquet")
        self.assertTrue({"raw", "calibrated", "decision"} <= set(scores.columns))
        self.assertEqual(sorted({str(d)[:7] for d in scores["service_date"]}), ["2022-02", "2022-08", "2022-11"])
        with self.assertRaises(FileExistsError):
            freeze_experiment([self.run], self.features, self.labels, output, weather=self.weather, seed=5, allow_dirty=True)

    def test_a_dirty_working_tree_is_refused_by_default(self):
        from unittest import mock

        with mock.patch("flight_delay_prediction.models.freeze._git", return_value=" M file.py"):
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                freeze_experiment([self.run], self.features, self.labels, self.directory / "y",
                                  weather=self.weather, seed=5)

    def test_a_run_with_a_different_feature_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "feature set"):
            freeze_experiment([self.run], self.features, self.labels, self.directory / "x", seed=5, allow_dirty=True)


if __name__ == "__main__":
    unittest.main()
