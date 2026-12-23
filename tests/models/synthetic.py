"""Build a small Set A feature and label dataset from synthetic flights."""

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from flight_delay_prediction.data.labels import build_labels
from flight_delay_prediction.data.schedule import build_schedule_features
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.data.weather import WEATHER_COLUMNS, build_weather_features

from data.test_schedule import flight

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONTHS = (("2021-12", 300, 1), ("2022-01", 150, 1000), ("2023-02", 50, 2000))


def build_dataset(directory: Path, months=DEFAULT_MONTHS, with_weather: bool = False,
                  destinations=("BOS", "SFO", "ORD"), origins=("JFK", "LAX")):
    """Return (features, labels) directories for random flights, one service day per month.

    With with_weather, also build Set B from hourly synthetic observations and return
    (features, labels, weather).
    """
    staged = directory / "staged"
    staged.mkdir()
    (staged / "ingest_report.json").write_text(json.dumps({"archive_sha256": "abc"}))
    airports = directory / "airports.parquet"
    pq.write_table(pa.table({
        "iata_code": ["JFK", "LAX"],
        "iana_timezone": ["America/New_York", "America/Los_Angeles"],
        "isd_station_id": ["S_JFK", "S_LAX"],
        "latitude": [40.6, 33.9], "longitude": [-73.8, -118.4], "elevation_m": [4.0, 38.0],
    }), airports)
    rng = random.Random(7)
    for label, count, start in months:
        rows = []
        for number in range(start, start + count):
            cancelled = rng.random() < 0.15
            rows.append(flight(
                f"{label}-15", str(number), f"{rng.randrange(6, 22):02d}00",
                ORIGIN=rng.choice(origins), DEST=rng.choice(destinations),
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
    if not with_weather:
        return features, labels
    observations = []
    for label, _, _ in months:
        year, month = (int(part) for part in label.split("-"))
        start = datetime(year, month, 14, tzinfo=timezone.utc)
        for hour in range(72):
            for station in ("S_JFK", "S_LAX"):
                row = {"isd_station_id": station, "obs_time_utc": start + timedelta(hours=hour, minutes=53),
                       "obs_missing": False}
                row.update({source: None for source in WEATHER_COLUMNS})
                row.update(temp_c=rng.uniform(-10, 30), visibility_m=rng.choice([1600.0, 8000.0, 10000.0]),
                           wx_fog=False, speci_count_1h=0, ceiling_unlimited=False)
                observations.append(row)
    table = pa.Table.from_pylist(observations)
    index = table.schema.get_field_index("obs_time_utc")
    table = table.set_column(index, "obs_time_utc", table["obs_time_utc"].cast(pa.timestamp("us", tz="UTC")))
    panel = directory / "weather.parquet"
    pq.write_table(table, panel)
    weather = directory / "weather"
    build_weather_features(features, airports, panel, weather)
    return features, labels, weather
