import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.labels import build_labels
from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.evaluation.metrics import classification_metrics, regression_metrics
from flight_delay_prediction.models.baselines import ConstantClassifier, MedianRegressor
from flight_delay_prediction.models.train_baselines import run_baselines

from data.test_schedule import flight

ROOT = Path(__file__).resolve().parents[2]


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
        self.staged = self.directory / "staged"
        self.staged.mkdir()
        (self.staged / "ingest_report.json").write_text(json.dumps({"archive_sha256": "abc"}))
        airports = self.directory / "airports.parquet"
        pq.write_table(pa.table({
            "iata_code": ["JFK", "LAX"],
            "iana_timezone": ["America/New_York", "America/Los_Angeles"],
        }), airports)
        rng = random.Random(7)

        def month(label, day, count, start):
            rows = []
            for number in range(start, start + count):
                cancelled = rng.random() < 0.15
                rows.append(flight(
                    f"{label}-{day}", str(number), f"{rng.randrange(6, 22):02d}00",
                    ORIGIN=rng.choice(["JFK", "LAX"]), DEST=rng.choice(["BOS", "SFO", "ORD"]),
                    CANCELLED="1" if cancelled else "0",
                    DEP_DELAY=None if cancelled and rng.random() < 0.5 else str(rng.choice([-5, 0, 3, 14, 15, 40, 90])),
                    DISTANCE=str(rng.choice([187, 2475, 740])),
                ))
            partition = self.staged / f"service_month={label}"
            partition.mkdir()
            pq.write_table(pa.Table.from_pylist(rows), partition / "flights.parquet")

        month("2021-12", "15", 300, 1)
        month("2022-01", "15", 150, 1000)
        month("2023-02", "15", 50, 2000)
        study = load_study_config(ROOT / "configs/data/study.toml")
        self.features = self.directory / "features"
        self.labels = self.directory / "labels"
        build_schedule_features(self.staged, airports, self.features, study)
        build_labels(self.staged, self.features, self.labels, study)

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
