import hashlib
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from flight_delay_prediction.data.set_c import build_set_c
from flight_delay_prediction.models.baselines import TASKS
from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.inference import InferenceService
from flight_delay_prediction.models.train_boosted import run_boosted

from .synthetic import build_dataset

FAMILIES = {"cancellation": "catboost", "delay_15": "xgboost", "delay_minutes": "lightgbm"}


def service(path, **kwargs):
    # Pin only manifests created by this test in its own temporary workspace.
    return InferenceService(path, trusted_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **kwargs)


def by_id(path):
    return {row["flight_id"]: row for row in pq.ParquetFile(path).read().to_pylist()}


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        root = Path(workspace.name)
        months = (("2021-12", 400, 1), ("2022-02", 120, 1000),
                  ("2022-08", 500, 2000), ("2022-11", 150, 3000))
        features, labels, weather = build_dataset(root, months, with_weather=True, destinations=("LAX", "BOS"))
        cls.features, cls.labels, cls.weather_dir = features, labels, weather
        a, b = root / "train-a", root / "train-b"
        run_boosted(features, labels, a, trials=1, tune_rows=250, families=("lightgbm",))
        run_boosted(features, labels, b, trials=1, tune_rows=250, weather=weather, save_models=True)
        frozen = root / "frozen-a"
        freeze_experiment([a], features, labels, frozen, allow_dirty=True)
        cls.a = service(frozen / "freeze_manifest.json")
        cls.path = b / "metrics.json"
        cls.b = service(cls.path, families=FAMILIES, fallback=cls.a)
        partition = "split=validation/service_month=2022-02"
        schedule = by_id(features / partition / "features.parquet")
        observations = by_id(weather / partition / "weather.parquet")
        cls.offline = {task: by_id(b / f"validation_predictions_{task}.parquet") for task in TASKS}
        cls.frozen = {task: by_id(frozen / f"scores_2022_{task}.parquet") for task in TASKS}
        rows = [{**schedule[key], **observations[key]} for key in cls.offline["delay_15"] if key in schedule]
        cls.normal = next(row for row in rows if not row["destination_wx_missing"])
        cls.schedule = schedule[cls.normal["flight_id"]]
        cls.weather = observations[cls.normal["flight_id"]]
        cls.missing = next(row for row in rows if row["destination_wx_missing"])

    def test_mixed_families_match_offline_and_repeat(self):
        result = self.b.predict(self.normal)
        self.assertEqual(result, self.b.predict(dict(reversed(self.normal.items()))))
        self.assertEqual(result.families, FAMILIES)
        self.assertEqual(result.feature_set, "B")
        self.assertFalse(result.fallback_used)
        self.assertFalse(result.missing_weather)
        self.assertFalse(any(result.calibrated.values()))
        self.assertEqual(result.thresholds, {"cancellation": None, "delay_15": None})
        self.assertTrue(0 <= result.cancellation_probability <= 1)
        self.assertTrue(0 <= result.delay_15_probability_if_operated <= 1)
        self.assertGreaterEqual(result.delay_minutes_if_operated, 0)
        expected = [self.offline[t][result.flight_id][family] for t, family in FAMILIES.items()]
        np.testing.assert_allclose([result.cancellation_probability, result.delay_15_probability_if_operated,
                                    result.delay_minutes_if_operated], expected, atol=1e-8, rtol=1e-7)

    def test_missing_weather_uses_frozen_schedule_policy(self):
        result = self.b.predict(self.missing)
        self.assertTrue(result.fallback_used and result.missing_weather)
        self.assertEqual(result.feature_path, "schedule_fallback")
        self.assertEqual(result.feature_set, "A")
        self.assertEqual(result.run_id, "frozen-a")
        self.assertEqual(result.model_version, self.a.version)
        for task, score in (("cancellation", result.cancellation_probability),
                            ("delay_15", result.delay_15_probability_if_operated)):
            model = self.a.models[task]
            self.assertEqual(result.thresholds[task], model.threshold)
            self.assertIsNotNone(model.threshold)
            self.assertEqual(result.calibrated[task], model.calibrator is not None)
            offline = self.frozen[task][result.flight_id]
            self.assertAlmostEqual(score, offline["calibrated" if model.calibrator else "raw"])
            self.assertEqual(score >= model.threshold, offline["decision"])
        self.assertAlmostEqual(result.delay_minutes_if_operated, self.frozen["delay_minutes"][result.flight_id]["raw"])
        with self.assertRaisesRegex(ValueError, "fallback"):
            service(self.path, families=FAMILIES).predict(self.missing)

    def test_shap_matches_inference_route_and_rejects_leakage(self):
        from flight_delay_prediction.models.explain import explain_flight

        for row in (self.normal, self.missing):
            prediction = self.b.predict(row)
            for task, score in zip(TASKS, (prediction.cancellation_probability,
                                          prediction.delay_15_probability_if_operated,
                                          prediction.delay_minutes_if_operated)):
                result = explain_flight(self.b, task, row)
                self.assertEqual(result.feature_set, prediction.feature_set)
                self.assertEqual(result.fallback_used, prediction.fallback_used)
                self.assertEqual(result.family, prediction.families[task])
                self.assertEqual(result.calibrated, prediction.calibrated.get(task, False))
                self.assertAlmostEqual(result.prediction[0], score)
        with self.assertRaisesRegex(ValueError, "Unexpected fields"):
            explain_flight(self.b, "cancellation", dict(self.normal, cancelled=1))
        with self.assertRaisesRegex(ValueError, "fallback"):
            explain_flight(service(self.path, families=FAMILIES), "cancellation", self.missing)

    def test_separate_partitions_and_report_lag(self):
        self.assertEqual(self.b.predict(self.schedule, weather=self.weather), self.b.predict(self.normal))
        with self.assertRaisesRegex(ValueError, "flight_id"):
            self.b.predict(self.schedule, weather=dict(self.weather, flight_id="other"))
        self.assertTrue(self.b.predict(self.schedule).fallback_used)
        path = self.path.parent / "lag.json"
        manifest = json.loads(self.path.read_text())
        manifest["weather"]["report_lag_minutes"] = 30
        path.write_text(json.dumps(manifest))
        delayed = service(path, families=FAMILIES, fallback=self.a)
        with self.assertRaisesRegex(ValueError, "report lag"):
            delayed.predict(self.normal)

    def test_set_c_with_frozen_models(self):
        root = self.path.parents[1]
        context, run, frozen = root / "set-c", root / "run-c", root / "freeze-c"
        build_set_c(self.features, self.labels, context)
        run_boosted(self.features, self.labels, run, trials=1, tune_rows=250,
                    families=("catboost",), weather=self.weather_dir, set_c=context)
        freeze_experiment([run], self.features, self.labels, frozen, self.weather_dir, context, allow_dirty=True)
        replay = service(frozen / "freeze_manifest.json", fallback=self.a)
        features = by_id(context / "split=validation/service_month=2022-02/set_c.parquet")
        with self.assertRaisesRegex(ValueError, "Missing required"):
            replay.predict(self.normal)
        result = replay.predict(self.schedule, weather=self.weather, context=features[self.normal["flight_id"]])
        self.assertEqual(result.feature_set, "C")
        expected = by_id(frozen / "scores_2022_delay_minutes.parquet")[result.flight_id]["raw"]
        self.assertAlmostEqual(result.delay_minutes_if_operated, expected)
        self.assertTrue(replay.predict(self.missing).fallback_used)

    def test_staleness_and_expiry(self):
        for age in (120, 121, 360, 361):
            with self.subTest(age=age):
                row = dict(self.normal, origin_wx_obs_time_utc=self.normal["cutoff_utc"] - timedelta(minutes=age),
                           origin_wx_age_minutes=age, origin_wx_stale=age > 120)
                result = self.b.predict(row)
                self.assertEqual(result.fallback_used, age > 360)
                self.assertEqual(result.stale_weather, 120 < age <= 360)

    def test_invalid_or_leaking_input(self):
        for key in ("origin", "distance_miles", "cutoff_utc", "origin_wx_obs_time_utc", "origin_wx_temp_c"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.b.predict({k: v for k, v in self.normal.items() if k != key})
        cutoff = self.normal["cutoff_utc"]
        for key, value in (("carrier_dot_id", "1"), ("scheduled_departure_hhmm", "2500"),
                           ("distance_miles", float("inf")), ("origin_wx_temp_c", "warm"),
                           ("flight_id", "wrong"), ("cutoff_utc", cutoff + timedelta(seconds=1)),
                           ("cutoff_utc", cutoff.replace(tzinfo=None)), ("origin_wx_age_minutes", -1),
                           ("origin_wx_obs_time_utc", cutoff + timedelta(minutes=1)),
                           ("origin_wx_stale", True), ("DEP_TIME", 1234), ("ARR_TIME", 1515),
                           ("cancelled", 1), ("departure_delay_minutes", 15), ("WEATHER_DELAY", 7)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.b.predict({**self.normal, key: value})

    def test_unseen_category_and_nullable_input(self):
        parts = self.normal["flight_id"].split("|")
        parts[1] = "987654"
        result = self.b.predict(dict(self.normal, carrier_dot_id=987654, flight_id="|".join(parts),
                                     scheduled_elapsed_minutes=None))
        self.assertTrue(np.isfinite(result.delay_minutes_if_operated))

    def test_invalid_outputs_rejected(self):
        for value in (np.nan, np.inf, -0.1, 1.1):
            with patch("flight_delay_prediction.models.artifacts.LoadedModel.predict", return_value=[value]):
                with self.assertRaisesRegex(ValueError, "Invalid prediction"):
                    self.b.predict(self.normal)

    def test_invalid_artifacts(self):
        with self.assertRaises(FileNotFoundError):
            InferenceService(self.path.parent / "missing.json", trusted_manifest_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            InferenceService(self.path, trusted_manifest_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Set A"):
            service(self.path, families=FAMILIES, fallback=self.b)
        bad = self.path.parent / "bad.json"
        manifest = json.loads(self.path.read_text())
        manifest["dataset"]["label_manifest_sha256"] = "0" * 64
        bad.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "same label"):
            service(bad, families=FAMILIES, fallback=self.a)
        manifest["tasks"]["cancellation"]["families"]["catboost"]["model_file"] = "missing.joblib"
        bad.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "cancellation.*missing.joblib"):
            service(bad, families=FAMILIES)
        manifest["artifact_schema_version"] = -1
        bad.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "schema"):
            service(bad, families=FAMILIES)
