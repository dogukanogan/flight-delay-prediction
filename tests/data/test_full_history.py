import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.bts import SOURCE_COLUMNS, ingest_bts
from flight_delay_prediction.data.full_history import SET_D_INPUTS, build_history_features, prior_leg_columns
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.evaluation.holdout import score_holdout
from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.inference import InferenceService
from flight_delay_prediction.models.previous_leg import PreviousLegService
from flight_delay_prediction.models.train_boosted import run_boosted

from models.synthetic import ROOT, build_dataset

MONTHS = (("2021-12", 500, 1), ("2022-02", 300, 1000), ("2022-08", 500, 2000),
          ("2022-11", 500, 3000), ("2023-02", 300, 4000))


def legs(*rows):
    """Flights of one day: tail, origin, destination, departure hour, departure delay, arrival delay."""
    base = datetime(2022, 3, 1, tzinfo=timezone.utc)
    frame = []
    for tail, origin, destination, hour, delay, arrival in rows:
        scheduled = base + timedelta(hours=hour)
        frame.append({
            "tail": tail, "origin": origin, "destination": destination, "scheduled_departure_utc": scheduled,
            "cutoff_utc": scheduled - timedelta(minutes=60), "scheduled_elapsed_minutes": 60.0,
            "cancelled": 0.0, "departure_delay_minutes": float(delay), "arrival_delay_minutes": float(arrival),
        })
    return pd.DataFrame(frame)


class PriorLegTests(unittest.TestCase):
    def test_uses_only_what_happened_by_the_cutoff(self):
        # N1 arrives 09:00 + 5 min; N2 is due at 09:00 but lands at 11:00; both leave again at 11:00.
        frame = legs(("N1", "JFK", "BOS", 8, 0, 5), ("N1", "BOS", "JFK", 11, 0, 0),
                     ("N2", "JFK", "BOS", 8, 110, 120), ("N2", "BOS", "JFK", 11, 0, 0))
        out = prior_leg_columns(frame)
        self.assertEqual(list(out["prior_link"]), [0, 1, 0, 1])
        self.assertEqual(out["prior_arr_delay"][1], 5)
        self.assertEqual(out["prior_dep_delay"][1], 0)
        self.assertTrue(np.isnan(out["prior_overdue_minutes"][1]))
        self.assertTrue(np.isnan(out["prior_arr_delay"][3]))  # still in the air at 10:00
        self.assertEqual(out["prior_dep_delay"][3], 110)      # it left at 09:50
        self.assertEqual(out["prior_overdue_minutes"][3], 60)

    def test_a_broken_chain_is_not_linked(self):
        frame = legs(("N1", "JFK", "BOS", 8, 0, 0), ("N1", "ORD", "JFK", 11, 0, 0),  # other airport
                     ("N2", "JFK", "BOS", 8, 0, 0), ("N2", "BOS", "JFK", 8.5, 0, 0),  # leaves before arrival
                     (None, "JFK", "BOS", 9, 0, 0), (None, "BOS", "JFK", 12, 0, 0))
        out = prior_leg_columns(frame)
        self.assertEqual(out["prior_link"].sum(), 0)
        self.assertTrue(out[list(SET_D_INPUTS)].isna().all().all())


def write_archives(features: Path, labels: Path, archives: Path) -> None:
    """A BTS-shaped copy of the synthetic study flights, each preceded by its aircraft's inbound leg."""
    archives.mkdir()
    for path in sorted(features.glob("split=*/service_month=*/features.parquet")):
        month = path.parent.name.removeprefix("service_month=")
        schedule = pq.read_table(path).to_pandas()
        label = pq.read_table(labels / path.relative_to(features).with_name("labels.parquet")).to_pandas()
        table = schedule.merge(label, on="flight_id")
        rows = []
        for number, row in enumerate(table.itertuples()):
            common = {"FlightDate": str(row.service_date), "DOT_ID_Reporting_Airline": row.carrier_dot_id,
                      "Tail_Number": f"N{number}", "CRSElapsedTime": 60.0}
            hhmm = int(row.scheduled_departure_hhmm)
            rows.append({**common, "Flight_Number_Reporting_Airline": row.flight_number + 100000,
                         "Origin": row.destination, "Dest": row.origin, "CRSDepTime": f"{hhmm - 500:04d}",
                         "Cancelled": 0.0, "DepDelay": float(number % 40), "ArrDelay": float(number % 40)})
            rows.append({**common, "Flight_Number_Reporting_Airline": row.flight_number,
                         "Origin": row.origin, "Dest": row.destination, "CRSDepTime": row.scheduled_departure_hhmm,
                         "Cancelled": float(row.cancelled), "DepDelay": row.departure_delay_minutes,
                         "ArrDelay": row.departure_delay_minutes})
        frame = pd.DataFrame(rows)[list(SOURCE_COLUMNS)]
        year, number = month.split("-")
        with zipfile.ZipFile(archives / f"On_Time_{year}_{int(number)}.zip", "w") as archive:
            archive.writestr("flights.csv", frame.to_csv(index=False))


class FullHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        root = cls.root = Path(workspace.name)
        cls.features, cls.labels, cls.weather = build_dataset(
            root, MONTHS, with_weather=True, origins=("JFK", "LAX"), destinations=("JFK", "LAX"))
        write_archives(cls.features, cls.labels, root / "zips")
        cls.study = load_study_config(ROOT / "configs/data/study.toml")
        cls.history = root / "history"
        # The synthetic destinations need time zones too, or their inbound legs are excluded.
        airports = root / "all-airports.parquet"
        pq.write_table(pa.table({
            "iata_code": ["JFK", "LAX", "BOS", "SFO", "ORD"],
            "iana_timezone": ["America/New_York", "America/Los_Angeles", "America/New_York",
                              "America/Los_Angeles", "America/New_York"],
        }), airports)
        ingest_bts(root / "zips", airports, cls.history, cls.study)
        cls.set_c, cls.set_d = root / "set-c-v2", root / "set-d"
        cls.report = build_history_features(cls.features, cls.labels, cls.history, cls.set_c, cls.set_d,
                                            verify_rows=100)

    def test_build_keeps_development_flights_and_leaves_the_holdout_out(self):
        self.assertFalse(self.report["set_c"]["holdout_included"])
        self.assertEqual(set(self.report["set_c"]["rows_by_split"]), {"train", "validation"})
        self.assertFalse(list(self.set_c.glob("split=test")))
        self.assertEqual(self.report["set_c"]["version"], "set-c-v2")
        self.assertEqual(len(self.report["set_c"]["model_inputs"]), 23)
        self.assertGreater(self.report["set_d"]["linked_share"], 0.9)
        for path in self.features.glob("split=train/*/features.parquet"):
            built = self.set_d / path.relative_to(self.features).with_name("set_d.parquet")
            self.assertEqual(sorted(pq.read_table(built)["flight_id"].to_pylist()),
                             sorted(pq.read_table(path)["flight_id"].to_pylist()))

    def test_holdout_outcomes_do_not_change_development_columns(self):
        build_history_features(self.features, self.labels, self.history, self.root / "c-all", self.root / "d-all",
                               include_holdout=True, verify_rows=50)
        for built, everything, stem in ((self.set_c, self.root / "c-all", "set_c"),
                                        (self.set_d, self.root / "d-all", "set_d")):
            for path in built.glob(f"split=*/*/{stem}.parquet"):
                a = pq.read_table(path).to_pandas().sort_values("flight_id").reset_index(drop=True)
                b = pq.read_table(everything / path.relative_to(built)).to_pandas()
                pd.testing.assert_frame_equal(a, b.sort_values("flight_id").reset_index(drop=True))

    def test_a_missing_study_flight_stops_the_build(self):
        short = self.root / "short-history"
        shutil.copytree(self.history, short)
        path = short / "service_month=2022-02/flights.parquet"
        table = pq.read_table(path)
        pq.write_table(table.slice(0, table.num_rows - 10), path)
        with self.assertRaisesRegex(ValueError, "missing from the BTS history"):
            build_history_features(self.features, self.labels, short, self.root / "c-bad", self.root / "d-bad")

    def test_train_freeze_score_and_serve_set_d(self):
        root = self.root
        with self.assertRaisesRegex(ValueError, "delay tasks only"):
            run_boosted(self.features, self.labels, root / "bad", trials=1, weather=self.weather,
                        set_c=self.set_c, set_d=self.set_d, only_tasks=("cancellation",))
        models, signed = [], []
        for name, extra in (("a", {}), ("b", {"weather": self.weather}),
                            ("c", {"weather": self.weather, "set_c": self.set_c}),
                            ("d", {"weather": self.weather, "set_c": self.set_c, "set_d": self.set_d})):
            run, frozen = root / f"run-{name}", root / f"frozen-{name}"
            run_boosted(self.features, self.labels, run, trials=1, tune_rows=250,
                        families=("lightgbm",), seed=5, **extra)
            freeze_experiment([run], self.features, self.labels, frozen, seed=5, allow_dirty=True, **extra)
            models.append(frozen)
            signed.append(root / f"reviewed-{name}.json")
            shutil.copy(frozen / "freeze_manifest.json", signed[-1])
        manifest = json.loads((models[3] / "freeze_manifest.json").read_text())
        self.assertEqual((manifest["feature_set"], set(manifest["tasks"])), ("D", {"delay_15", "delay_minutes"}))

        result = score_holdout(models, signed, self.features, self.labels, self.weather, self.set_c,
                               root / "rehearsal", rehearsal=True, bootstrap=5, set_d=self.set_d)
        entry = result["tasks"]["delay_15"]
        self.assertIn("D_minus_C", entry["differences"])
        self.assertGreater(entry["linked"]["share"], 0.9)
        self.assertNotIn("D", result["tasks"]["cancellation"]["methods"])
        self.assertIn("5_previous_leg_helps", result["claims"])

        def service(path):
            manifest = path / "freeze_manifest.json"
            return manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()

        base_path, base_sha = service(models[2])
        base = InferenceService(base_path, trusted_manifest_sha256=base_sha)
        leg_path, leg_sha = service(models[3])
        served = PreviousLegService(base, leg_path, trusted_manifest_sha256=leg_sha)
        # A validation flight with weather on both ends and a linked previous leg.
        for features in sorted(self.features.glob("split=validation/*/features.parquet")):
            month = features.parent.relative_to(self.features)

            def table(directory, name):
                return {item["flight_id"]: item for item in pq.read_table(directory / month / name).to_pylist()}

            weather = table(self.weather, "weather.parquet")
            context, priors = table(self.set_c, "set_c.parquet"), table(self.set_d, "set_d.parquet")
            usable = [row for row in pq.read_table(features).to_pylist()
                      if priors[row["flight_id"]]["prior_link"] == 1
                      and not weather[row["flight_id"]]["origin_wx_missing"]
                      and not weather[row["flight_id"]]["destination_wx_missing"]]
            if usable:
                break
        row = usable[0]
        inputs = {"weather": weather[row["flight_id"]], "context": context[row["flight_id"]]}
        without = served.predict(row, **inputs)
        with_leg = served.predict(row, **inputs, prior=priors[row["flight_id"]])
        self.assertEqual((without.feature_set, with_leg.feature_path), ("C", "set_d"))
        self.assertEqual(with_leg.cancellation_probability, without.cancellation_probability)
        unlinked = dict(priors[row["flight_id"]], prior_link=0.0)
        self.assertEqual(served.predict(row, **inputs, prior=unlinked), without)


if __name__ == "__main__":
    unittest.main()
