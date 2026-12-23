import importlib.util
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from flight_delay_prediction.data.replay import RESULT_LIMIT, ReplayStore, flight_date, outcome_text
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.models.inference import InferenceService
from models.synthetic import ROOT, build_dataset

STUDY = load_study_config(ROOT / "configs/data/study.toml")


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        features, labels = build_dataset(Path(temp.name), (("2021-12", 20, 1), ("2022-02", 100, 1000)))
        cls.store = ReplayStore(STUDY, features, labels=labels)
        cls.day = date(2022, 2, 15)
        cls.key = cls.store.search(cls.day)[0]

    def test_bounded_search_and_all_filters(self):
        self.assertEqual(len(self.store.search(self.day)), RESULT_LIMIT + 1)
        _, dot, number, origin, destination, _ = self.key.split("|")
        self.assertEqual(self.store.search(self.day, dot, number, origin.lower(), destination), [self.key])
        self.assertEqual(self.store.search(self.day, origin="ZZZ"), [])
        self.assertEqual(self.store.search(date(2022, 3, 15)), [])
        row, weather, context = self.store.inputs(self.key, "B")
        self.assertEqual(row["flight_id"], self.key)
        self.assertNotIn("cancelled", row)
        self.assertIsNone(weather)
        self.assertIsNone(context)
        self.assertIn("cancelled", self.store.outcome(self.key))

    def test_invalid_and_unavailable(self):
        for key in ("", "x|1|2|JFK|LAX|1000", "2022-02-15|1|2|JFK|LAX|2500"):
            with self.assertRaises(ValueError):
                flight_date(key)
        for filters in ({"carrier": "AA"}, {"number": "-1"}, {"origin": "JF"}, {"destination": "D/S"}):
            with self.assertRaises(ValueError):
                self.store.search(self.day, **filters)
        with self.assertRaisesRegex(LookupError, "not found"):
            self.store.inputs("2022-02-15|1|2|JFK|LAX|1000", "A")
        with self.assertRaises(FileNotFoundError):
            self.store.inputs("2022-03-15|1|2|JFK|LAX|1000", "A")
        self.assertEqual(outcome_text({"cancelled": 1, "departure_delay_minutes": 42}), "Canceled")
        self.assertIn("No recorded", outcome_text(None))

    @patch("flight_delay_prediction.data.replay.ds.dataset")
    def test_non_development_dates_blocked_before_read(self, read):
        day = STUDY.splits["test"].start
        key = f"{day}|1|2|JFK|LAX|1000"
        with self.assertRaises(ValueError):
            self.store.search(day)
        with self.assertRaises(ValueError):
            self.store.inputs(key, "B")
        with self.assertRaises(ValueError):
            self.store.outcome(key)
        read.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install the replay extra for Streamlit tests")
class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from prepare_replay import prepare

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name) / "demo"
        cls.config = prepare(cls.root)
        cls.store = ReplayStore(STUDY, cls.root / "features", cls.root / "weather", labels=cls.root / "labels")

    def app(self):
        from streamlit.testing.v1 import AppTest

        env = patch.dict(os.environ, FLIGHT_REPLAY_CONFIG=str(self.root / "replay.json"))
        env.start()
        self.addCleanup(env.stop)
        return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()

    def test_four_cases_match_direct_service_and_outcomes_stay_separate(self):
        def load(spec, fallback=None):
            return InferenceService(self.root / spec["manifest"], trusted_manifest_sha256=spec["sha256"],
                                    fallback=fallback)

        service = load(self.config["primary"], load(self.config["fallback"]))
        with patch.object(ReplayStore, "outcome", side_effect=AssertionError("premature label read")):
            app = self.app()
            for i, key in enumerate(self.config["examples"]):
                app.selectbox[0].select_index(i).run()
                self.assertFalse(app.exception or app.error)
                row, wx, _ = self.store.inputs(key, service.feature_set)
                expected = service.predict(row, weather=wx)
                self.assertEqual([m.value for m in app.metric], [
                    f"{expected.cancellation_probability:.1%}",
                    f"{expected.delay_15_probability_if_operated:.1%}",
                    f"{expected.delay_minutes_if_operated:.1f} min",
                ])
                self.assertEqual(bool(app.warning), i == 3)
        app.checkbox[0].set_value(True).run()
        self.assertFalse(app.exception or app.error)
        self.assertTrue(any("Set A" in c.value and "log-odds" in c.value for c in app.caption))
        app.checkbox[0].set_value(False).run()
        app.selectbox[0].select_index(2).run()
        app.toggle[0].set_value(True).run()
        self.assertEqual(app.info[-1].value, "Canceled")

    def test_filters_id_and_bad_input(self):
        app = self.app()
        app.radio[0].set_value("Filters").run()
        app.button[0].click().run()
        self.assertEqual(len(app.metric), 3)
        app.radio[0].set_value("Flight ID").run()
        app.text_input[0].set_value(self.config["examples"][0]).run()
        self.assertEqual(len(app.metric), 3)
        app.text_input[0].set_value("not an ID").run()
        self.assertTrue(app.error)
        self.assertFalse(app.metric or app.exception)
        app.text_input[0].set_value("2022-11-15|1|1|JFK|LAX|1000").run()
        self.assertIn("not found", app.error[0].value)
