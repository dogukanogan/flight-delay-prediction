"""Read one development month at a time. Outcomes have a separate, opt-in read."""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pyarrow.dataset as ds

from .dataset import DEVELOPMENT_SPLITS
from .schedule import normalize_flight_key
from .study import StudyConfig

RESULT_LIMIT = 50


def flight_date(flight_id: str) -> date:
    parts = flight_id.split("|")
    fields = ("FL_DATE", "DOT_CODE", "FL_NUMBER", "ORIGIN", "DEST", "CRS_DEP_TIME")
    if len(parts) != len(fields):
        raise ValueError("Use the six-part flight ID, including the date and scheduled HHMM.")
    key = normalize_flight_key(dict(zip(fields, parts)))
    if key.flight_id != flight_id:
        raise ValueError("Use a normalized flight ID with uppercase airports and four-digit HHMM.")
    return key.service_date


def _filters(carrier, number, origin, destination):
    for name, text in (("carrier_dot_id", carrier), ("flight_number", number)):
        if text.strip():
            if not re.fullmatch(r"[0-9]{1,18}", text.strip()):
                raise ValueError("DOT carrier ID and flight number must contain only digits.")
            yield ds.field(name) == int(text)
    for name, text in (("origin", origin), ("destination", destination)):
        if text.strip():
            code = text.strip().upper()
            if not re.fullmatch(r"[A-Z0-9]{3}", code):
                raise ValueError("Enter a three-character airport code.")
            yield ds.field(name) == code


@dataclass(frozen=True)
class ReplayStore:
    study: StudyConfig
    features: Path
    weather: Path | None = None
    set_c: Path | None = None
    labels: Path | None = None
    set_d: Path | None = None

    def _partition(self, day):
        split = self.study.split_for(day)
        if split not in DEVELOPMENT_SPLITS:
            raise ValueError("Only training and validation service dates are available for replay.")
        return Path(f"split={split}") / f"service_month={day:%Y-%m}"

    def search(self, day: date, carrier="", number="", origin="", destination=""):
        """Return at most one extra ID so the UI can signal truncation."""
        path = self.features / self._partition(day) / "features.parquet"
        condition = ds.field("service_date") == day
        for clause in _filters(carrier, number, origin, destination):
            condition = condition & clause
        if not path.is_file():
            return []
        table = ds.dataset(path, format="parquet").head(
            RESULT_LIMIT + 1, columns=["flight_id"], filter=condition)
        return table["flight_id"].to_pylist()

    def _one(self, flight_id, directory, filename, *, optional=False, columns=None):
        partition = self._partition(flight_date(flight_id))
        if directory is None or not (directory / partition / filename).is_file():
            if optional:
                return None
            raise FileNotFoundError(f"No {filename} for {partition}. Check the development data paths.")
        source = ds.dataset(directory / partition / filename, format="parquet")
        rows = source.head(2, columns=columns, filter=ds.field("flight_id") == flight_id).to_pylist()
        if not rows and optional:
            return None
        if not rows:
            raise LookupError(f"Flight ID not found in {filename}. Check the ID and service date.")
        if len(rows) != 1:
            raise ValueError(f"Duplicate flight ID in {filename}. Check the data build.")
        return rows[0]

    def inputs(self, flight_id: str, feature_set: str):
        schedule = self._one(flight_id, self.features, "features.parquet")
        weather = context = None
        if feature_set in ("B", "C"):
            weather = self._one(flight_id, self.weather, "weather.parquet", optional=True)
        if feature_set in ("C", "A+C"):
            context = self._one(flight_id, self.set_c, "set_c.parquet", optional=True)
        return schedule, weather, context

    def prior_leg(self, flight_id: str):
        return self._one(flight_id, self.set_d, "set_d.parquet", optional=True)

    def outcome(self, flight_id: str):
        return self._one(flight_id, self.labels, "labels.parquet", optional=True,
                         columns=["cancelled", "delay_eligible", "departure_delay_minutes"])


def outcome_text(label):
    if not label or label["cancelled"] is None:
        return "No recorded outcome is available."
    if label["cancelled"]:
        return "Canceled"
    delay = label["departure_delay_minutes"]
    if not label["delay_eligible"] or delay is None:
        return "Operated · Departure delay unavailable"
    if delay == 0:
        return "Operated · Departed on schedule"
    return f"Operated · Departed {abs(delay):g} minutes {'early' if delay < 0 else 'late'}"
