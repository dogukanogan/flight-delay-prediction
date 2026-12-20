"""Build a small Set A feature and label dataset from synthetic flights."""

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.labels import build_labels
from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config

from data.test_schedule import flight

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONTHS = (("2021-12", 300, 1), ("2022-01", 150, 1000), ("2023-02", 50, 2000))


def build_dataset(directory: Path, months=DEFAULT_MONTHS) -> tuple[Path, Path]:
    """Return (features, labels) directories for random flights, one service day per month."""
    staged = directory / "staged"
    staged.mkdir()
    (staged / "ingest_report.json").write_text(json.dumps({"archive_sha256": "abc"}))
    airports = directory / "airports.parquet"
    pq.write_table(pa.table({
        "iata_code": ["JFK", "LAX"],
        "iana_timezone": ["America/New_York", "America/Los_Angeles"],
    }), airports)
    rng = random.Random(7)
    for label, count, start in months:
        rows = []
        for number in range(start, start + count):
            cancelled = rng.random() < 0.15
            rows.append(flight(
                f"{label}-15", str(number), f"{rng.randrange(6, 22):02d}00",
                ORIGIN=rng.choice(["JFK", "LAX"]), DEST=rng.choice(["BOS", "SFO", "ORD"]),
                CANCELLED="1" if cancelled else "0",
                DEP_DELAY=None if cancelled and rng.random() < 0.5
                else str(rng.choice([-5, 0, 3, 14, 15, 40, 90])),
                DISTANCE=str(rng.choice([187, 2475, 740])),
            ))
        partition = staged / f"service_month={label}"
        partition.mkdir()
        pq.write_table(pa.Table.from_pylist(rows), partition / "flights.parquet")
    study = load_study_config(ROOT / "configs/data/study.toml")
    features, labels = directory / "features", directory / "labels"
    build_schedule_features(staged, airports, features, study)
    build_labels(staged, features, labels, study)
    return features, labels
