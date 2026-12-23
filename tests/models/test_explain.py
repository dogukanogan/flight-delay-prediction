"""Native TreeSHAP tests on all nine family/task combinations."""

import unittest

import numpy as np
import pandas as pd

from flight_delay_prediction.models.artifacts import LoadedModel
from flight_delay_prediction.models.baselines import TASKS
from flight_delay_prediction.models.boosted import BoostedEncoder, FAMILIES, make_model
from flight_delay_prediction.models.explain import explain_model, ATOL, RTOL


class NativeShapTests(unittest.TestCase):
    def test_all_families_and_tasks(self):
        rng = np.random.default_rng(42)
        n = 60
        data = pd.DataFrame({
            "carrier_dot_id": rng.choice([10, 20], n),
            "origin": rng.choice(["JFK", "LAX"], n),
            "destination": rng.choice(["BOS", "ORD"], n),
            "scheduled_departure_hhmm": rng.choice(["0600", "1800"], n),
            "scheduled_elapsed_minutes": rng.uniform(60, 120, n),
            "distance_miles": rng.uniform(100, 1000, n),
        })
        encoder = BoostedEncoder().fit(data)
        sample = data.iloc[:5].copy()
        sample.loc[sample.index[0], "origin"] = "ZZZ"
        sample.loc[sample.index[1], "distance_miles"] = np.nan
        params = dict(n_estimators=8, learning_rate=.2, depth=3, l2=1.,
                      num_leaves=7, min_child_samples=2, max_depth=3, min_child_weight=1.)
        for family in FAMILIES:
            for task, spec in TASKS.items():
                with self.subTest(family=family, task=task):
                    classifier = spec["kind"] == "classification"
                    y = (data.distance_miles > 550).astype(int) if classifier else data.distance_miles / 20
                    estimator = make_model(family, spec["kind"], params, 42)
                    estimator.fit(encoder.transform(data, family), y)
                    loaded = LoadedModel("fixture", "version", task, family, "A", encoder, estimator, None, None)
                    e = explain_model(loaded, sample)
                    self.assertEqual(e.scale, "log-odds" if classifier else "unclipped delay minutes")
                    self.assertEqual(e.contributions.shape, (5, 6))
                    self.assertTrue(np.isfinite(e.contributions).all())
                    np.testing.assert_allclose(e.expected + e.contributions.sum(axis=1), e.raw_output,
                                               atol=ATOL, rtol=RTOL)
                    np.testing.assert_allclose(e.prediction, loaded.predict(sample))
                    with self.assertRaisesRegex(ValueError, "schema"):
                        explain_model(loaded, sample.drop(columns="origin"))
                    with self.assertRaisesRegex(ValueError, "schema"):
                        explain_model(loaded, sample.assign(cancelled=0))
