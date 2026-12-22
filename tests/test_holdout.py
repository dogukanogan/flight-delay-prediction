import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from flight_delay_prediction.data.set_c import build_set_c
from flight_delay_prediction.evaluation.holdout import calibration_error, score_holdout
from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.train_boosted import run_boosted

from models.synthetic import build_dataset

MONTHS = (("2021-12", 500, 1), ("2022-02", 300, 1000), ("2022-08", 500, 2000),
          ("2022-11", 500, 3000), ("2023-02", 300, 4000))


class CalibrationErrorTests(unittest.TestCase):
    def test_is_zero_when_bins_match_and_one_when_wrong(self):
        self.assertAlmostEqual(calibration_error([0, 1] * 50, [0.5] * 100, bins=1), 0.0)
        self.assertAlmostEqual(calibration_error([0] * 100, [1.0] * 100), 1.0)


class HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        root = cls.root = Path(workspace.name)
        cls.features, cls.labels, cls.weather = build_dataset(root, MONTHS, with_weather=True)
        cls.set_c_dev, cls.set_c_all = root / "set-c", root / "set-c-all"
        build_set_c(cls.features, cls.labels, cls.set_c_dev)
        build_set_c(cls.features, cls.labels, cls.set_c_all, include_holdout=True)
        cls.models, cls.signed = [], []
        for name, extra in (("a", {}), ("b", {"weather": cls.weather}),
                            ("c", {"weather": cls.weather, "set_c": cls.set_c_dev})):
            run, frozen = root / f"run-{name}", root / f"frozen-{name}"
            run_boosted(cls.features, cls.labels, run, trials=1, tune_rows=250,
                        families=("lightgbm",), seed=5, **extra)
            freeze_experiment([run], cls.features, cls.labels, frozen, seed=5, allow_dirty=True, **extra)
            copy = root / f"reviewed-{name}.json"
            shutil.copy(frozen / "freeze_manifest.json", copy)
            cls.models.append(frozen)
            cls.signed.append(copy)

    def sign(self, names=("author", "reviewer")):
        signed = []
        for path in self.signed:
            manifest = json.loads(path.read_text())
            manifest["status"] = "frozen"
            manifest["sign_offs"] = {key: f"{key} 2026-01-01" if key in names else None
                                     for key in ("author", "reviewer")}
            copy = path.with_name("signed-" + path.name)
            copy.write_text(json.dumps(manifest))
            signed.append(copy)
        return signed

    def score(self, output, signed=None, set_c=None, rehearsal=False, bootstrap=5):
        return score_holdout(self.models, signed or self.signed, self.features, self.labels, self.weather,
                             set_c or self.set_c_all, self.root / output, rehearsal, bootstrap, 1)

    def test_2023_is_refused_without_both_sign_offs(self):
        for signed in (self.signed, self.sign(("author",))):
            with self.assertRaisesRegex(PermissionError, "sign-offs"):
                self.score("refused", signed=signed)
        self.assertFalse((self.root / "refused").exists())

    def test_a_manifest_that_differs_from_the_models_is_refused(self):
        signed = self.sign()
        manifest = json.loads(signed[0].read_text())
        manifest["tasks"]["delay_15"]["threshold"] = 0.01
        signed[0].write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "does not describe"):
            self.score("changed", signed=signed)

    def test_development_set_c_is_refused_for_2023(self):
        with self.assertRaisesRegex(ValueError, "include-holdout"):
            self.score("dev-set-c", signed=self.sign(), set_c=self.set_c_dev)

    def test_rehearsal_reads_2022_only(self):
        result = self.score("rehearsal", set_c=self.set_c_dev, rehearsal=True)
        self.assertFalse(result["holdout_used"])
        table = pd.read_parquet(self.root / "rehearsal" / "predictions_delay_15.parquet")
        self.assertEqual({str(d)[:4] for d in table["service_date"]}, {"2022"})
        saved = pd.read_parquet(self.models[2] / "scores_2022_delay_15.parquet").set_index("flight_id")
        column = "calibrated" if json.loads(self.signed[2].read_text())["tasks"]["delay_15"]["scores_used"] == "calibrated" else "raw"
        np.testing.assert_allclose(table["C"], saved.loc[table["flight_id"], column])

    def test_signed_run_scores_2023_once(self):
        signed = self.sign()
        result = self.score("final", signed=signed)
        self.assertTrue(result["holdout_used"])
        self.assertEqual(result["run"], "holdout_2023")
        task = result["tasks"]["cancellation"]
        self.assertEqual(set(task["methods"]), {"A", "B", "C", "logistic", "prevalence"})
        self.assertIn("ci_low", task["differences"]["C_minus_B"])
        self.assertEqual(set(result["tasks"]["delay_minutes"]["methods"]), {"A", "B", "C", "linear", "median"})
        self.assertEqual(set(result["claims"]["2_information_helps"]),
                         {"cancellation", "delay_15", "delay_minutes"})
        table = pd.read_parquet(self.root / "final" / "predictions_delay_minutes.parquet")
        self.assertEqual({str(d)[:4] for d in table["service_date"]}, {"2023"})
        slices = pd.read_csv(self.root / "final" / "slices.csv")
        self.assertEqual(set(slices["slice"]), {"airport", "season", "month", "missing_weather"})
        self.assertEqual(int(slices.query("task == 'delay_15' and slice == 'month' and feature_set == 'C'")["flights"].sum()),
                         result["tasks"]["delay_15"]["eligible"])
        with self.assertRaises(FileExistsError):
            self.score("final", signed=signed)


if __name__ == "__main__":
    unittest.main()
