"""Prediction cutoff and chronological split definitions."""

import tomllib
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class DateWindow:
    start: date
    end: date


@dataclass(frozen=True)
class StudyConfig:
    cutoff_minutes: int
    splits: dict[str, DateWindow]

    def prediction_cutoff(self, scheduled_departure: datetime) -> datetime:
        """Return the cutoff in UTC, using elapsed time across DST changes."""
        if scheduled_departure.utcoffset() is None:
            raise ValueError("Scheduled departure must include a time zone.")
        departure_utc = scheduled_departure.astimezone(timezone.utc)
        return departure_utc - timedelta(minutes=self.cutoff_minutes)

    def split_for(self, service_date: date) -> str | None:
        """Assign an origin-local service date to the study split."""
        for name, window in self.splits.items():
            if window.start <= service_date <= window.end:
                return name
        return None


def load_study_config(path: Path) -> StudyConfig:
    with path.open("rb") as config_file:
        config = tomllib.load(config_file)

    cutoff = config.get("prediction_cutoff_minutes")
    if type(cutoff) is not int or cutoff <= 0:
        raise ValueError("prediction_cutoff_minutes must be a positive integer.")

    raw_splits = config.get("splits")
    if not isinstance(raw_splits, dict) or set(raw_splits) != set(SPLIT_NAMES):
        raise ValueError("The configuration must define train, validation, and test splits.")

    splits = {}
    previous_end = None
    for name in SPLIT_NAMES:
        raw_window = raw_splits[name]
        if not isinstance(raw_window, dict):
            raise ValueError(f"The {name} split must be a table.")
        start, end = raw_window.get("start"), raw_window.get("end")
        if type(start) is not date or type(end) is not date or start > end:
            raise ValueError(f"The {name} split must have valid start and end dates.")
        if previous_end is not None and start <= previous_end:
            raise ValueError(f"The {name} split overlaps or precedes the previous split.")
        splits[name] = DateWindow(start, end)
        previous_end = end

    return StudyConfig(cutoff, splits)
