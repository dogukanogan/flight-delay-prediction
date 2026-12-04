"""Read and check the schedule-only JSON fixture for the modeling handoff."""

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .study import StudyConfig

SET_A_COLUMNS = (
    "carrier_dot_id",
    "origin",
    "destination",
    "scheduled_departure_hhmm",
    "scheduled_elapsed_minutes",
    "distance_miles",
)
FEATURE_COLUMNS = set(SET_A_COLUMNS) | {
    "flight_id", "service_date", "flight_number", "origin_timezone",
    "scheduled_departure_utc", "cutoff_utc", "split",
}
LABEL_COLUMNS = {
    "flight_id", "cancelled", "departure_delay_minutes", "diverted",
    "cancellation_eligible", "delay_eligible", "delay_15_target",
    "nonnegative_delay_target_minutes",
}


@dataclass(frozen=True)
class FixtureFlight:
    features: dict
    labels: dict

    @property
    def model_inputs(self) -> dict:
        """Return only the schedule fields allowed as model inputs."""
        return {name: self.features[name] for name in SET_A_COLUMNS}


def load_schedule_fixture(
    features_path: Path, labels_path: Path, study: StudyConfig
) -> list[FixtureFlight]:
    """Validate the fixture contract and join one-to-one in feature order."""
    features = _load_rows(features_path, FEATURE_COLUMNS)
    labels = _load_rows(labels_path, LABEL_COLUMNS)
    if features.keys() != labels.keys():
        missing = sorted(features.keys() - labels.keys())
        extra = sorted(labels.keys() - features.keys())
        raise ValueError(f"Flight IDs do not match. Missing labels: {missing}. Extra labels: {extra}.")

    flights = []
    for flight_id, row in features.items():
        label = labels[flight_id]
        try:
            _validate_schedule(row, study)
            _validate_labels(label)
        except (ValueError, TypeError, ZoneInfoNotFoundError) as error:
            raise ValueError(f"{flight_id}: {error}") from error
        flights.append(FixtureFlight(row, label))
    return flights


def _load_rows(path: Path, columns: set[str]) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array of rows.")

    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != columns:
            raise ValueError(f"{path}: row columns do not match the schedule data contract.")
        flight_id = row["flight_id"]
        if not isinstance(flight_id, str) or not flight_id:
            raise ValueError(f"{path}: flight_id must be a nonempty string.")
        if flight_id in indexed:
            raise ValueError(f"{path}: duplicate flight_id {flight_id}.")
        indexed[flight_id] = row
    return indexed


def _validate_schedule(row: dict, study: StudyConfig) -> None:
    for name in ("carrier_dot_id", "flight_number"):
        if type(row[name]) is not int or row[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    for name in ("origin", "destination"):
        code = row[name]
        if not isinstance(code, str) or len(code) != 3 or not (
            code.isascii() and code.isalnum() and code == code.upper()
        ):
            raise ValueError(f"{name} must be a three-character uppercase airport code.")
    for name in ("scheduled_elapsed_minutes", "distance_miles"):
        _validate_optional_number(row[name], name)

    service_date = date.fromisoformat(row["service_date"])
    departure = datetime.fromisoformat(row["scheduled_departure_utc"])
    cutoff = datetime.fromisoformat(row["cutoff_utc"])
    if departure.utcoffset() != timedelta(0) or cutoff.utcoffset() != timedelta(0):
        raise ValueError("Scheduled departure and cutoff must be expressed in UTC.")
    if cutoff != study.prediction_cutoff(departure):
        raise ValueError("Cutoff does not match the configured prediction lead time.")
    split = study.split_for(service_date)
    if split is None or row["split"] != split:
        raise ValueError("Split does not match the origin-local service date.")

    local_departure = departure.astimezone(ZoneInfo(row["origin_timezone"]))
    hhmm = row["scheduled_departure_hhmm"]
    local_date = service_date
    local_time = hhmm
    if hhmm == "2400":
        local_date += timedelta(days=1)
        local_time = "0000"
    if local_departure.date() != local_date or local_departure.strftime("%H%M") != local_time:
        raise ValueError("Scheduled departure does not match the origin-local date and HHMM.")
    expected_id = "|".join(str(part) for part in (
        service_date, row["carrier_dot_id"], row["flight_number"],
        row["origin"], row["destination"], hhmm,
    ))
    if row["flight_id"] != expected_id:
        raise ValueError("flight_id does not match the normalized schedule key.")


def _validate_optional_number(value: object, field: str) -> None:
    if value is not None and not (
        type(value) is int or (type(value) is float and isfinite(value))
    ):
        raise ValueError(f"{field} must be a finite number or null.")


def _validate_labels(row: dict) -> None:
    for name in ("cancelled", "diverted", "delay_15_target"):
        value = row[name]
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ValueError(f"{name} must be 0, 1, or null.")
    delay = row["departure_delay_minutes"]
    _validate_optional_number(delay, "departure_delay_minutes")
    _validate_optional_number(
        row["nonnegative_delay_target_minutes"], "nonnegative_delay_target_minutes"
    )

    cancelled = row["cancelled"]
    if row["cancellation_eligible"] is not (cancelled is not None):
        raise ValueError("Cancellation eligibility does not match the cancellation flag.")
    delay_eligible = cancelled == 0 and delay is not None
    if row["delay_eligible"] is not delay_eligible:
        raise ValueError("Delay eligibility does not match cancellation and delay labels.")
    expected_class = int(delay >= 15) if delay_eligible else None
    expected_minutes = max(0, delay) if delay_eligible else None
    if row["delay_15_target"] != expected_class:
        raise ValueError("Delay classification target does not match the 15-minute rule.")
    if row["nonnegative_delay_target_minutes"] != expected_minutes:
        raise ValueError("Delay regression target does not match the nonnegative delay rule.")
