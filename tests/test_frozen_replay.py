"""Opt-in real artifact regressions. No model fitting or holdout scoring."""
from datetime import timedelta
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from flight_delay_prediction.__main__ import DEFAULT_CONFIG
from flight_delay_prediction.data.full_history import SET_D_INPUTS
from flight_delay_prediction.data.replay import ReplayStore
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.models.explain import explain_flight, explain_model
from flight_delay_prediction.reporting.final import audit, generate
from flight_delay_prediction.reporting.frozen import ARCHIVE, DIRECTORIES, services, verify
from flight_delay_prediction.reporting.replay_check import examples, values, parity


class ArchiveGuards(unittest.TestCase):
    def test_refuse_replacement(self):
        with self.assertRaises(FileExistsError):
            generate(Path("reports"))

    def test_routed_policy_requires_exact_c_for_unlinked(self):
        frame = pd.DataFrame(dict(y_true=[0, 1], C=[.2, .5], D=[.3, .8]))
        with self.assertRaisesRegex(ValueError, "Unlinked"):
            audit("delay_minutes", {"methods": {"D": {}}}, frame,
                  pd.DataFrame({"prior_link": [0, 1]}), {})


@unittest.skipUnless((ARCHIVE / "results.json").is_file(), "Local frozen package required")
class FrozenReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles = verify()
        cls.models = services(cls.bundles)
        cls.service = cls.models["D"]
        cls.store = ReplayStore(load_study_config(DEFAULT_CONFIG), **DIRECTORIES)
        cls.cases = examples()

    def inputs(self, name):
        key = self.cases[name]
        row, wx, context = self.store.inputs(key, "C")
        return row, dict(weather=wx, context=context, prior=self.store.prior_leg(key))

    def test_validation(self):
        checks = parity(self.bundles, self.models, self.store, self.cases)
        self.assertEqual(len(checks), 11)
        for count, error in checks.values():
            self.assertGreater(count, 0)
            self.assertLess(error, 1e-6)

    def test_actual_task_routing_and_explanations(self):
        for case, paths in (("ordinary", "CDD"), ("unlinked", "CCC"), ("missing", "AAA"), ("stale", "CDD")):
            row, inputs = self.inputs(case)
            result = self.service.predict(row, **inputs)
            self.assertEqual(result.stale_weather, case == "stale")
            self.assertEqual(result.fallback_used, case == "missing")
            for (task, score), key in zip(values(result).items(), paths, strict=True):
                with self.subTest(case=case, task=task):
                    model = self.models[key].models[task]
                    self.assertEqual(result.task_versions[task], model.model_version)
                    self.assertEqual(result.task_runs[task], model.run_id)
                    self.assertEqual(result.families[task], model.family)
                    self.assertEqual(result.task_paths[task], "schedule_fallback" if key == "A" else "set_" + key.lower())
                    self.assertEqual(result.thresholds.get(task), model.threshold)
                    self.assertEqual(result.calibrated.get(task, False), model.calibrator is not None)
                    explanation = explain_flight(self.service, task, row, **inputs)
                    self.assertEqual(explanation.model_version, model.model_version)
                    self.assertEqual(explanation.feature_set, key)
                    self.assertEqual(set(SET_D_INPUTS) & set(explanation.features), set(SET_D_INPUTS) if key == "D" else set())
                    self.assertAlmostEqual(explanation.prediction[0], score)
                    self.assertTrue(np.isfinite(score) and score >= 0)
                    if task != "delay_minutes":
                        self.assertLessEqual(score, 1)

    def test_validation_and_absent_leg(self):
        row, options = self.inputs("ordinary")
        base = self.service.base.predict(row, weather=options["weather"], context=options["context"])
        self.assertEqual(self.service.predict(row, **dict(options, prior=None)), base)
        self.assertEqual(self.service.predict(row, **dict(options, weather=None)).feature_set, "A")
        self.assertEqual(self.service.predict(dict(row, distance_miles=None), **options).feature_set, "D")
        for change in (dict(cancelled=True), dict(cutoff_utc=row["cutoff_utc"] + timedelta(minutes=1))):
            with self.assertRaises(ValueError):
                self.service.predict(dict(row, **change), **options)
        for change in (dict(flight_id="other"), dict(prior_link=2), dict(cancelled=1),
                       {SET_D_INPUTS[0]: float("inf")}):
            with self.assertRaises(ValueError):
                self.service.predict(row, **dict(options, prior=dict(options["prior"], **change)))
        with self.assertRaises(ValueError):
            self.service.predict(row, **dict(options, weather=dict(options["weather"],
                                  origin_wx_obs_time_utc=row["cutoff_utc"] + timedelta(minutes=1))))
        with self.assertRaises(ValueError):
            self.store.inputs("2023-01-01|1|1|JFK|LAX|1100", "C")

    def test_unknown_carrier_and_archived_contribution_check(self):
        row, inputs = self.inputs("ordinary")
        parts = row["flight_id"].split("|")
        parts[1] = "999999"
        key = "|".join(parts)
        changed = dict(row, flight_id=key, carrier_dot_id=999999)
        options = {k: dict(v, flight_id=key) for k, v in inputs.items()}
        result = self.service.predict(changed, **options)
        self.assertTrue(np.isfinite(list(values(result).values())).all())
        model, frame, *_ = self.service.prepare_task("delay_15", changed, **options)
        prediction = values(result)["delay_15"]
        explain_model(model, frame, archived=[prediction])
        with self.assertRaisesRegex(ValueError, "archived"):
            explain_model(model, frame, archived=[prediction + .1])
