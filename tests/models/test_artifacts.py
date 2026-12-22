import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from flight_delay_prediction.data.dataset import attach_set_c, attach_weather, load_split
from flight_delay_prediction.data.set_c import build_set_c
from flight_delay_prediction.models.artifacts import load_model
from flight_delay_prediction.models.baselines import TASKS
from flight_delay_prediction.models.boosted import FAMILIES
from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.train_boosted import run_boosted

from .synthetic import build_dataset


def load(path, task, family=None):
    # All test inputs are created locally by this fixture.
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    return load_model(path, task, family=family, trusted_manifest_sha256=pin)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.root = Path(workspace.name)
        months = (("2021-12", 400, 1), ("2022-02", 150, 1000),
                  ("2022-08", 500, 2000), ("2022-11", 150, 3000))
        cls.features, cls.labels, cls.weather = build_dataset(cls.root, months, with_weather=True)
        cls.run_dir = cls.root / "development"
        cls.path = cls.run_dir / "metrics.json"
        cls.manifest = run_boosted(cls.features, cls.labels, cls.run_dir, trials=1, tune_rows=250,
                                   weather=cls.weather, save_models=True)
        table = load_split(cls.features, cls.labels, "validation")
        cls.rows = attach_weather(table, cls.weather, "validation")[0].to_pandas().set_index("flight_id")

    def test_all_tasks_and_families_match_offline_scores(self):
        self.assertEqual(self.manifest["run_id"], self.run_dir.name)
        self.assertEqual(self.manifest["training"]["end"], "2021-12-31")
        for task in TASKS:
            scores = pd.read_parquet(self.run_dir / f"validation_predictions_{task}.parquet")
            rows = self.rows.loc[scores.flight_id].iloc[:, ::-1]
            for family in FAMILIES:
                with self.subTest(task=task, family=family):
                    saved = load(self.path, task, family)
                    self.assertEqual(saved.feature_set, "B")
                    self.assertIsNone(saved.threshold)
                    self.assertIsNone(saved.calibrator)
                    np.testing.assert_allclose(saved.predict(rows), scores[family], atol=1e-10, rtol=1e-10)
                    unseen = rows.iloc[:1].assign(origin="ZZZ")
                    self.assertTrue(np.isfinite(saved.predict(unseen)).all())
        with self.assertRaises(FileExistsError):
            run_boosted(self.features, self.labels, self.run_dir, save_models=True)

    def test_freeze_other_feature_sets_without_development_saving(self):
        set_c = self.root / "set-c"
        build_set_c(self.features, self.labels, set_c)
        for feature_set, kwargs in (("A", {}), ("C", {"weather": self.weather, "set_c": set_c})):
            with self.subTest(feature_set=feature_set):
                run = self.root / f"run-{feature_set}"
                output = self.root / f"freeze-{feature_set}"
                run_boosted(self.features, self.labels, run, trials=1, tune_rows=250,
                            families=(FAMILIES[0],), regression_objective="absolute", **kwargs)
                self.assertFalse((run / "models").exists())
                freeze_experiment([run], self.features, self.labels, output, allow_dirty=True, **kwargs)
                table = load_split(self.features, self.labels, "validation")
                if feature_set == "C":
                    table = attach_weather(table, self.weather, "validation")[0]
                    table = attach_set_c(table, set_c, "validation")[0]
                rows = table.to_pandas().set_index("flight_id")
                for task in TASKS:
                    saved = load(output / "freeze_manifest.json", task)
                    self.assertEqual(saved.feature_set, feature_set)
                    scores = pd.read_parquet(output / f"scores_2022_{task}.parquet")
                    expected = scores["calibrated" if saved.calibrator else "raw"]
                    np.testing.assert_allclose(saved.predict(rows.loc[scores.flight_id]), expected)

    def test_freeze_and_legacy_contract(self):
        output = self.root / "freeze"
        manifest = freeze_experiment([self.run_dir], self.features, self.labels, output,
                                     weather=self.weather, allow_dirty=True)
        path = output / "freeze_manifest.json"
        for task in TASKS:
            saved = load(path, task)
            entry = manifest["tasks"][task]
            self.assertEqual(saved.family, entry["family"])
            self.assertEqual(saved.threshold, entry.get("threshold"))
            scores = pd.read_parquet(output / f"scores_2022_{task}.parquet")
            actual = saved.predict(self.rows.loc[scores.flight_id])
            expected = scores[entry.get("scores_used", "raw")]
            np.testing.assert_allclose(actual, expected)
            if saved.threshold is not None:
                np.testing.assert_array_equal(actual >= saved.threshold, scores.decision)
        for key in ("artifact_schema_version", "run_id", "serialization"):
            del manifest[key]
        for entry in manifest["tasks"].values():
            del entry["model_version"]
            del entry["encoded_columns"]
        path.write_text(json.dumps(manifest))
        self.assertEqual(load(path, "delay_15").run_id, self.run_dir.name)

    @patch("flight_delay_prediction.models.artifacts.joblib.load")
    def test_rejects_invalid_metadata_before_deserialization(self, deserialize):
        path = self.run_dir / "invalid.json"
        task, family = "delay_15", FAMILIES[0]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_model(self.path, task, family=family, trusted_manifest_sha256="0" * 64)
        for key, value in (("artifact_schema_version", 999), ("allowlist", {}),
                           ("dataset", None), ("serialization", {}), ("seed", None)):
            with self.subTest(key=key):
                path.write_text(json.dumps({**self.manifest, key: value}))
                with self.assertRaises(ValueError):
                    load(path, task, family)
        manifest = json.loads(self.path.read_text())
        manifest["build"][family] = "incompatible"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            load(path, task, family)
        manifest = json.loads(self.path.read_text())
        entry = manifest["tasks"][task]["families"][family]
        for name, error in (("../outside", ValueError), ("missing", FileNotFoundError),
                            ("metrics.json", ValueError)):
            entry["model_file"] = name
            path.write_text(json.dumps(manifest))
            with self.assertRaises(error):
                load(path, task, family)
        for fields in ({"threshold": 1.5}, {"scores_used": "calibrated", "calibrator": None}):
            manifest = json.loads(self.path.read_text())
            manifest["tasks"][task]["families"][family].update(fields)
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load(path, task, family)
        deserialize.assert_not_called()

    def test_encoder_order_must_match_manifest(self):
        manifest = json.loads(self.path.read_text())
        manifest["allowlist"]["added_numeric"].reverse()
        path = self.run_dir / "reordered.json"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "differs"):
            load(path, "cancellation", FAMILIES[0])
