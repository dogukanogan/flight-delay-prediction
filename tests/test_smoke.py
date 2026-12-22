"""Exercise the public CLI from a synthetic ZIP to saved validation metrics."""

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.test_schedule import flight
from flight_delay_prediction.__main__ import main


class ReproductionSmokeTest(unittest.TestCase):
    def cli(self, *args):
        with patch.object(sys, "argv", ["flight_delay_prediction", *map(str, args)]):
            self.assertEqual(main(), 0)

    def test_zip_to_validation_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, airports = root / "sample.zip", root / "airports.parquet"
            staged, features = root / "staged", root / "features"
            labels, run = root / "labels", root / "baseline"
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(flight("2021-12-01", "1")))
            writer.writeheader()
            for day in ("2021-12-01", "2022-02-01", "2022-08-01"):
                for number, delay in enumerate((None, -5, 14, 15, 40), 1):
                    writer.writerow(flight(day, str(number), f"{number + 6:02}00",
                                           CANCELLED=str(int(delay is None)), DEP_DELAY=delay))
            with ZipFile(archive, "w") as output:
                output.writestr("flights.csv", buffer.getvalue())
            pq.write_table(pa.table({"iata_code": ["JFK"], "iana_timezone": ["America/New_York"]}), airports)

            self.cli("ingest-kaggle", "--archive", archive, "--output", staged)
            self.cli("build-set-a", "--staged", staged, "--airports", airports, "--output", features)
            self.cli("build-labels", "--staged", staged, "--features", features, "--output", labels)
            self.cli("train-baselines", "--features", features, "--labels", labels, "--output", run)

            metrics = json.loads((run / "metrics.json").read_text())
            self.assertFalse(metrics["holdout_used"])
            for task, count in (("cancellation", 10), ("delay_15", 8), ("delay_minutes", 8)):
                table = pq.read_table(run / f"validation_predictions_{task}.parquet")
                self.assertEqual(table.num_rows, count)
                self.assertTrue(all(key.startswith("2022-") for key in table["flight_id"].to_pylist()))
                models = metrics["tasks"][task]["models"]
                y = table["y_true"].to_numpy()
                if task == "delay_minutes":
                    p = table["ols_linear_regression"].to_numpy()
                    self.assertTrue(np.all(p >= 0))
                    self.assertAlmostEqual(models["ols_linear_regression"]["mae_minutes"], np.abs(y - p).mean())
                else:
                    p = table["logistic_regression"].to_numpy()
                    self.assertTrue(np.all((0 <= p) & (p <= 1)))
                    self.assertAlmostEqual(models["logistic_regression"]["brier"], ((y - p) ** 2).mean())
