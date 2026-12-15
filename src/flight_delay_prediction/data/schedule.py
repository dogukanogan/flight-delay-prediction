"""Build the canonical schedule-only features from monthly raw flight data."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pyarrow as pa
import pyarrow.parquet as pq

from .kaggle import REQUIRED_COLUMNS
from .study import StudyConfig

FEATURE_SCHEMA = pa.schema([
    pa.field("flight_id", pa.string(), nullable=False),
    pa.field("service_date", pa.date32(), nullable=False),
    pa.field("carrier_dot_id", pa.int64(), nullable=False),
    pa.field("flight_number", pa.int64(), nullable=False),
    pa.field("origin", pa.string(), nullable=False),
    pa.field("destination", pa.string(), nullable=False),
    pa.field("scheduled_departure_hhmm", pa.string(), nullable=False),
    pa.field("origin_timezone", pa.string(), nullable=False),
    pa.field("scheduled_departure_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("cutoff_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("scheduled_elapsed_minutes", pa.float64()),
    pa.field("distance_miles", pa.float64()),
])


@dataclass(frozen=True)
class FlightKey:
    service_date: date
    carrier_dot_id: int
    flight_number: int
    origin: str
    destination: str
    hhmm: str

    @property
    def flight_id(self) -> str:
        return (
            f"{self.service_date}|{self.carrier_dot_id}|{self.flight_number}|"
            f"{self.origin}|{self.destination}|{self.hhmm}"
        )


def normalize_flight_key(row: dict) -> FlightKey:
    """Normalize the six raw components shared by features and labels."""
    service_date = date.fromisoformat(row["FL_DATE"])
    if service_date.isoformat() != row["FL_DATE"]:
        raise ValueError("Expected an ISO service date.")
    carrier, number = row["DOT_CODE"], row["FL_NUMBER"]
    if not all(re.fullmatch(r"[0-9]{1,18}", value or "") for value in (carrier, number)):
        raise ValueError("Expected numeric DOT carrier ID and flight number.")
    origin, destination = (str(row[column] or "").strip().upper() for column in ("ORIGIN", "DEST"))
    if not all(re.fullmatch(r"[A-Z0-9]{3}", code) for code in (origin, destination)):
        raise ValueError("Expected three-character airport codes.")
    hhmm = row["CRS_DEP_TIME"] or ""
    if not re.fullmatch(r"[0-9]{1,4}", hhmm):
        raise ValueError("Expected a scheduled departure in HHMM format.")
    hhmm = hhmm.zfill(4)
    hours, minutes = int(hhmm[:2]), int(hhmm[2:])
    if hhmm != "2400" and (hours >= 24 or minutes >= 60):
        raise ValueError("Scheduled departure is outside the HHMM range.")
    return FlightKey(service_date, int(carrier), int(number), origin, destination, hhmm)


def scheduled_departure_utc(key: FlightKey, zone: ZoneInfo) -> datetime:
    """Resolve a local schedule with no silent choice at a DST transition."""
    local_day = key.service_date
    if key.hhmm == "2400":
        local_day += timedelta(days=1)
        local = datetime.combine(local_day, time.min)
    else:
        local = datetime.combine(local_day, time(int(key.hhmm[:2]), int(key.hhmm[2:])))

    candidates = set()
    for fold in (0, 1):
        utc = local.replace(tzinfo=zone, fold=fold).astimezone(timezone.utc)
        if utc.astimezone(zone).replace(tzinfo=None) == local:
            candidates.add(utc)
    if not candidates:
        raise ValueError("nonexistent_local_departure")
    if len(candidates) > 1:
        raise ValueError("ambiguous_local_departure")
    return candidates.pop()


def build_schedule_features(
    staged: Path, airports: Path, output: Path, study: StudyConfig
) -> dict:
    """Validate monthly raw partitions and publish typed, label-free features."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    partitions = sorted(staged.glob("service_month=*/flights.parquet"))
    if not partitions:
        raise ValueError(f"No monthly flights.parquet files found in {staged}.")

    with airports.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        zones = _airport_timezones(source)

    rows_read = 0
    split_counts = Counter()
    monthly_counts = Counter()
    excluded = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        with (result / "excluded_rows.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["service_month", "source_row", "flight_id", "reason"])
            for partition in partitions:
                month = partition.parent.name.removeprefix("service_month=")
                parquet = pq.ParquetFile(partition)
                missing = REQUIRED_COLUMNS.difference(parquet.schema_arrow.names)
                if missing:
                    raise ValueError(f"{partition}: missing columns: {', '.join(sorted(missing))}.")
                raw = parquet.read().to_pylist()
                rows_read += len(raw)

                def record_exclusion(source_row, flight_id, reason):
                    excluded[reason] += 1
                    writer.writerow([month, source_row, flight_id, reason])

                features = _build_month(raw, month, zones, study, record_exclusion)
                for split, rows in features.items():
                    directory = result / f"split={split}" / f"service_month={month}"
                    directory.mkdir(parents=True)
                    pq.write_table(
                        pa.Table.from_pylist(rows, schema=FEATURE_SCHEMA), directory / "features.parquet"
                    )
                    split_counts[split] += len(rows)
                    monthly_counts[month] += len(rows)
                del raw, features

        report = {
            "airport_reference": airports.name,
            "airport_reference_sha256": checksum,
            "input_partitions": len(partitions),
            "prediction_cutoff_minutes": study.cutoff_minutes,
            "rows_read": rows_read,
            "rows_written": sum(split_counts.values()),
            "rows_excluded": sum(excluded.values()),
            "exclusions_by_reason": dict(excluded),
            "rows_by_service_month": dict(monthly_counts),
            "rows_by_split": dict(split_counts),
        }
        (result / "schedule_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result.rename(output)
    return report


def _airport_timezones(source) -> dict[str, ZoneInfo]:
    rows = pq.ParquetFile(source).read(columns=["iata_code", "iana_timezone"]).to_pylist()
    choices = defaultdict(set)
    for row in rows:
        if row["iata_code"] and row["iana_timezone"]:
            choices[row["iata_code"].strip().upper()].add(row["iana_timezone"].strip())
    zones = {}
    for airport, names in choices.items():
        if len(names) > 1:
            raise ValueError(f"Conflicting time zones for airport {airport}: {', '.join(sorted(names))}.")
        name = names.pop()
        try:
            zones[airport] = ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError(f"Invalid time zone {name!r} for airport {airport}.") from error
    return zones


def resolve_source_rows(raw, month, exclude):
    """Yield one (key, source_index, row) per valid, unconflicted flight key.

    Shared by the feature and label builders so both tables apply identical
    key, duplicate, and conflict rules. Rows for a conflicting key (including
    conflicts in outcome fields) are all excluded.
    """
    groups = defaultdict(list)
    for index, row in enumerate(raw, 1):
        try:
            key = normalize_flight_key(row)
        except (TypeError, ValueError):
            exclude(index, "", "invalid_flight_key")
            continue
        if key.service_date.isoformat()[:7] != month:
            exclude(index, key.flight_id, "wrong_service_month")
            continue
        groups[key].append(index)

    for key, indexes in groups.items():
        first, *repeated = indexes
        row = raw[first - 1]
        if any(raw[index - 1] != row for index in repeated):
            for index in indexes:
                exclude(index, key.flight_id, "conflicting_flight_key")
            continue
        for index in repeated:
            exclude(index, key.flight_id, "identical_duplicate")
        yield key, first, row


def _build_month(raw, month, zones, study, exclude):
    features = defaultdict(list)
    for key, first, row in resolve_source_rows(raw, month, exclude):
        flight_id = key.flight_id
        split = study.split_for(key.service_date)
        if split is None:
            exclude(first, flight_id, "outside_study_window")
            continue
        zone = zones.get(key.origin)
        if zone is None:
            exclude(first, flight_id, "missing_origin_timezone")
            continue
        try:
            departure = scheduled_departure_utc(key, zone)
        except ValueError as error:
            exclude(first, flight_id, str(error))
            continue

        features[split].append({
            "flight_id": flight_id,
            "service_date": key.service_date,
            "carrier_dot_id": key.carrier_dot_id,
            "flight_number": key.flight_number,
            "origin": key.origin,
            "destination": key.destination,
            "scheduled_departure_hhmm": key.hhmm,
            "origin_timezone": zone.key,
            "scheduled_departure_utc": departure,
            "cutoff_utc": study.prediction_cutoff(departure),
            "split": split,
            "scheduled_elapsed_minutes": _optional_number(row["CRS_ELAPSED_TIME"]),
            "distance_miles": _optional_number(row["DISTANCE"]),
        })
    return features


def _optional_number(value: str | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
