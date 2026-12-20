import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from flight_delay_prediction.evaluation.metrics import classification_metrics, regression_metrics
from flight_delay_prediction.models.baselines import ConstantClassifier, MedianRegressor
from flight_delay_prediction.models.train_baselines import run_baselines

from .synthetic import build_dataset



class MetricTests(unittest.TestCase):
    def test_classification_metrics_and_confusion_matrix(self):
        result = classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], threshold=0.5)
        self.assertEqual(result["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual((result["precision"], result["recall"], result["f1"]), (0.5, 0.5, 0.5))
        self.assertEqual(result["positive_prevalence"], 0.5)
        self.assertAlmostEqual(result["roc_auc"], 0.75)

    def test_single_class_marks_ranking_metrics_unavailable(self):
        result = classification_metrics([0, 0, 0], [0.2, 0.3, 0.1], threshold=0.5)
        self.assertIsNone(result["average_precision"])
        self.assertIsNone(result["roc_auc"])
        self.assertIsNone(result["recall"])
        self.assertEqual(result["eligible_count"], 3)

    def test_regression_metrics_and_severity_slices(self):
        result = regression_metrics([0, 10, 20, 70], [0, 0, 30, 50])
        self.assertAlmostEqual(result["mae_minutes"], (0 + 10 + 10 + 20) / 4)
        slices = result["by_observed_delay"]
        self.assertEqual([slices[n]["count"] for n in ("no_delay", "under_15", "15_to_59", "60_plus")], [1, 1, 1, 1])
        self.assertEqual(slices["under_15"]["mean_signed_residual_minutes"], -10.0)
        self.assertEqual(slices["60_plus"]["mean_signed_residual_minutes"], -20.0)


class ConstantTests(unittest.TestCase):
    def test_majority_tie_goes_to_class_zero(self):
        self.assertEqual(ConstantClassifier().fit([0, 1, 0, 1]).majority_class_, 0)
        self.assertEqual(ConstantClassifier().fit([1, 1, 0]).majority_class_, 1)
        self.assertEqual(ConstantClassifier().fit([0, 1, 1, 1]).prevalence_, 0.75)

    def test_median(self):
        self.assertEqual(MedianRegressor().fit([0, 0, 5, 40]).median_, 2.5)


class RunBaselinesTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.features, self.labels = build_dataset(self.directory)

    def test_end_to_end_run_scores_validation_only(self):
        output = self.directory / "run"
        manifest = run_baselines(self.features, self.labels, output)
        self.assertFalse(manifest["holdout_used"])
        self.assertEqual(manifest["evaluation_split"], "validation")
        self.assertEqual(set(manifest["tasks"]), {"cancellation", "delay_15", "delay_minutes"})

        saved = json.loads((output / "metrics.json").read_text())
        self.assertEqual(saved["tasks"]["cancellation"]["train_eligible_count"], 300)
        cancellation = saved["tasks"]["cancellation"]["models"]
        self.assertEqual(cancellation["logistic_regression"]["eligible_count"], 150)
        self.assertIn("average_precision", cancellation["logistic_regression"])
        self.assertEqual(saved["tasks"]["delay_minutes"]["models"]["median"]["eligible_count"],
                         saved["tasks"]["delay_15"]["models"]["prevalence"]["eligible_count"])

        table = pq.read_table(output / "validation_predictions_delay_minutes.parquet")
        self.assertGreaterEqual(float(np.min(table.column("ols_linear_regression").to_numpy())), 0.0)
        scored = set(table.column("flight_id").to_pylist())
        self.assertTrue(all(flight_id.startswith("2022-01-15") for flight_id in scored))

    def test_refuses_existing_output(self):
        output = self.directory / "run"
        run_baselines(self.features, self.labels, output)
        with self.assertRaises(FileExistsError):
            run_baselines(self.features, self.labels, output)


if __name__ == "__main__":
    unittest.main()
