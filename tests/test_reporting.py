"""All archives in these tests are temporary, synthetic development runs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.train_boosted import run_boosted
from flight_delay_prediction.reporting.__main__ import main
from flight_delay_prediction.reporting.analysis import group_metrics, intervals, learning_curve, learning_data
from flight_delay_prediction.reporting.archives import Archive, match, validation_rows
from flight_delay_prediction.reporting.__main__ import parser
from models.synthetic import build_dataset


class ReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.raw_dir = cls.root / "boosted"
        cls.freeze = cls.root / "selected"
        cls.features, cls.labels = build_dataset(cls.root, (
            ("2021-08", 400, 1), ("2022-02", 80, 500), ("2022-08", 200, 700), ("2022-12", 150, 950)))
        run_boosted(cls.features, cls.labels, cls.raw_dir, families=("lightgbm",), trials=1, tune_rows=250)
        freeze_experiment([cls.raw_dir], cls.features, cls.labels, cls.freeze, allow_dirty=True)

    def test_shap_report_from_trusted_archive(self):
        from flight_delay_prediction.reporting.archives import digest
        from flight_delay_prediction.reporting.shap_report import main as shap_main

        manifest = self.freeze / "freeze_manifest.json"
        output = self.root / "shap-report"
        shap_main(["--manifest", str(manifest), "--sha256", digest(manifest),
                   "--features", str(self.features), "--sample-size", "8",
                   "--synthetic", "--output", str(output)])
        report = json.loads((output / "shap_metadata.json").read_text())
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["split"], "validation")
        self.assertEqual(report["global"]["cancellation"]["sample_size"], 8)
        self.assertIn("log-odds", report["global"]["cancellation"]["scale"])
        self.assertTrue((output / "shap.pdf").is_file())
        for name, info in report["figures"].items():
            self.assertEqual(digest(output / name), info["sha256"])
        with self.assertRaises(SystemExit):
            shap_main(["--manifest", str(manifest), "--sha256", "0" * 64,
                       "--features", str(self.features), "--output", str(self.root / "bad")])

    def test_window_and_raw_policy(self):
        run = Archive(self.raw_dir / "metrics.json")
        frame = run.read("cancellation")
        self.assertEqual(len(frame), 350)
        self.assertEqual(set(frame.service_date.dt.month), {8, 12})
        self.assertIsNone(run.selection("cancellation", None)["threshold"])

    def test_invalid_predictions(self):
        run = Archive(self.raw_dir)
        valid = pd.read_parquet(self.raw_dir / "validation_predictions_cancellation.parquet")
        for bad in (valid.drop(columns="lightgbm"), valid.assign(lightgbm=-.1),
                    valid.assign(lightgbm=np.nan), valid.assign(y_true=2), valid.drop(columns="flight_id"),
                    valid.assign(flight_id=valid.flight_id.iloc[0]), valid.assign(service_date="2022-01-01")):
            with patch("pandas.read_parquet", return_value=bad), self.assertRaises(ValueError):
                run.read("cancellation")
        with self.assertRaises(ValueError):
            validation_rows(valid.assign(y_true=-1), "delay_minutes")

    def test_metadata_and_saved_decision(self):
        manifest = json.loads((self.freeze / "freeze_manifest.json").read_text())
        with patch("json.loads", return_value={**manifest, "holdout_used": True}), self.assertRaises(ValueError):
            Archive(self.freeze)
        run = Archive(self.freeze)
        frame = pd.read_parquet(self.freeze / "scores_2022_cancellation.parquet")
        with patch("pandas.read_parquet", return_value=frame.assign(decision=1 - frame.decision)):
            with self.assertRaisesRegex(ValueError, "threshold"):
                run.read("cancellation")
        run.meta["tasks"]["delay_15"]["threshold"] = 2
        with self.assertRaisesRegex(ValueError, "probability policy"):
            run.read("delay_15")

    def test_same_ids_dates_and_truth_required(self):
        frame = Archive(self.raw_dir).read("cancellation")
        match(frame, frame.iloc[::-1].sort_index())
        for other in (frame.iloc[1:], frame.assign(y_true=1-frame.y_true),
                      frame.assign(service_date=frame.service_date + pd.Timedelta(days=1))):
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                match(frame, other)

    def test_empty_and_single_class_slices(self):
        frame = Archive(self.raw_dir).read("cancellation").assign(y_true=0)
        rows = group_metrics("cancellation", frame, frame.lightgbm.to_numpy(), ["JFK", "ZZZ"], None)
        self.assertTrue(all(row["average_precision"] is None and row["low_sample"] for row in rows))
        empty = next(r for r in rows if r["label"] == "ZZZ")
        self.assertEqual(empty["eligible_count"], 0)
        self.assertIsNone(empty["positive_prevalence"])
        self.assertTrue(any(r["positive_prevalence"] == 0 for r in rows))

    def test_interval_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "run IDs"):
            intervals("delay_15", None, {}, [], [{"feature_set_a": "A", "feature_set_b": "B",
                                                  "run_a": "wrong", "run_b": "unknown"}])

    def test_fixed_refits_repeat(self):
        run = Archive(self.freeze)
        args = parser().parse_args(["--run", str(self.freeze), "--learn", "--features", str(self.features),
                                    "--labels", str(self.labels)])
        data = learning_data(run, args)
        task = "delay_minutes"
        reference = run.read(task)
        settings = (task, reference, run.selection(task, None), data, run.meta["seed"], [.5, 1])
        points = learning_curve(*settings)
        self.assertEqual(points, learning_curve(*settings))
        self.assertEqual(points[-1]["size"], run.meta["tasks"][task]["train_rows"])
        self.assertAlmostEqual(points[-1]["score"], np.abs(reference.raw - reference.y_true).mean())

    def test_render_fixture(self):
        out = self.root / "report"
        argv = ["--run", str(self.freeze), "--also", str(self.raw_dir), "--synthetic", "--output", str(out)]
        main(argv)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["unavailable_sets"], ["B", "C"])
        self.assertEqual(len(report["figures"]), 9)
        self.assertTrue((out / "diagnostics.pdf").read_bytes().startswith(b"%PDF"))
        for file in report["figures"]:
            self.assertTrue((out / file).read_bytes().startswith(b"\x89PNG"))
        for task in ("cancellation", "delay_15"):
            self.assertEqual(report["tasks"][task]["metrics"]["threshold"],
                             Archive(self.freeze).meta["tasks"][task]["threshold"])
