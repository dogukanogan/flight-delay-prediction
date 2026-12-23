"""Stage the full BTS Reporting Carrier On-Time files as typed monthly Parquet.

The result is the history that full-data rolling statistics and previous-leg
features are computed from. It holds outcomes, including 2023 ones, so readers
must mask the holdout themselves (see full_history).
"""

import hashlib
import json
import re
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .schedule import _airport_timezones
from .study import StudyConfig

ARCHIVE_PATTERN = re.compile(r"_(\d{4})_(\d{1,2})\.zip$")
SOURCE_COLUMNS = {
    "FlightDate": "str", "DOT_ID_Reporting_Airline": "int64", "Flight_Number_Reporting_Airline": "int64",
    "Tail_Number": "str", "Origin": "str", "Dest": "str", "CRSDepTime": "str", "CRSElapsedTime": "float64",
    "Cancelled": "float64", "DepDelay": "float64", "ArrDelay": "float64",
}
HISTORY_SCHEMA = pa.schema([
    ("flight_id", pa.string()),
    ("service_date", pa.date32()),
    ("carrier_dot_id", pa.int64()),
    ("origin", pa.string()),
    ("destination", pa.string()),
    ("tail", pa.string()),
    ("scheduled_departure_utc", pa.timestamp("us", tz="UTC")),
    ("cutoff_utc", pa.timestamp("us", tz="UTC")),
    ("scheduled_elapsed_minutes", pa.float64()),
    ("cancelled", pa.float64()),
    ("departure_delay_minutes", pa.float64()),
    ("arrival_delay_minutes", pa.float64()),
    ("cancellation_eligible", pa.bool_()),
    ("delay_eligible", pa.bool_()),
    ("delay_15_target", pa.float64()),
    ("nonnegative_delay_target_minutes", pa.float64()),
])


def normalize_month(raw: pd.DataFrame, zones: dict, cutoff_minutes: int) -> tuple[pd.DataFrame, dict]:
    """Type one BTS month, using the same flight key and time rules as Set A."""
    raw = raw.reset_index(drop=True)
    hhmm = raw["CRSDepTime"].str.zfill(4)
    if not hhmm.str.fullmatch(r"[0-9]{4}").all():
        raise ValueError("Scheduled departure is not in HHMM form.")
    origin, destination = raw["Origin"].str.strip().str.upper(), raw["Dest"].str.strip().str.upper()
    day = pd.to_datetime(raw["FlightDate"], format="%Y-%m-%d")
    local = day + pd.to_timedelta(hhmm.str[:2].astype(int), unit="h") + pd.to_timedelta(
        hhmm.str[2:].astype(int), unit="m")

    utc = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[us, UTC]")
    zone_names = origin.map({code: zone.key for code, zone in zones.items()})
    for zone, index in raw.groupby(zone_names).groups.items():
        # As in Set A, a nonexistent or ambiguous local time is excluded, never guessed.
        utc.loc[index] = (local.loc[index].dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
                          .dt.tz_convert("UTC").astype("datetime64[us, UTC]"))

    carrier, number = raw["DOT_ID_Reporting_Airline"], raw["Flight_Number_Reporting_Airline"]
    cancelled, delay = raw["Cancelled"], raw["DepDelay"]
    eligible = (cancelled == 0) & delay.notna()
    frame = pd.DataFrame({
        "flight_id": raw["FlightDate"] + "|" + carrier.astype(str) + "|" + number.astype(str) + "|"
                     + origin + "|" + destination + "|" + hhmm,
        "service_date": day.dt.date,
        "carrier_dot_id": carrier,
        "origin": origin,
        "destination": destination,
        "tail": raw["Tail_Number"].str.strip().str.upper(),
        "scheduled_departure_utc": utc,
        "cutoff_utc": utc - pd.Timedelta(minutes=cutoff_minutes),
        "scheduled_elapsed_minutes": raw["CRSElapsedTime"],
        "cancelled": cancelled,
        "departure_delay_minutes": delay,
        "arrival_delay_minutes": raw["ArrDelay"],
        "cancellation_eligible": cancelled.isin((0, 1)),
        "delay_eligible": eligible,
        "delay_15_target": np.where(eligible, (delay >= 15).astype(float), np.nan),
        "nonnegative_delay_target_minutes": np.where(eligible, delay.clip(lower=0), np.nan),
    })
    excluded = {"no_usable_departure_time": int(utc.isna().sum())}
    frame = frame[utc.notna()]
    duplicated = frame["flight_id"].duplicated(keep=False)
    excluded["duplicate_flight_key"] = int(duplicated.sum())
    return frame[~duplicated].reset_index(drop=True), excluded


def ingest_bts(archives: Path, airports: Path, output: Path, study: StudyConfig) -> dict:
    """Write service_month=YYYY-MM/flights.parquet for every monthly archive."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    found = {}
    for path in sorted(archives.glob("*.zip")):
        match = ARCHIVE_PATTERN.search(path.name)
        if not match:
            raise ValueError(f"{path.name}: expected a name ending in _YYYY_M.zip.")
        found[f"{match[1]}-{int(match[2]):02d}"] = path
    if not found:
        raise ValueError(f"No monthly BTS archives found in {archives}.")
    with airports.open("rb") as source:
        zones = _airport_timezones(source)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        months = {}
        for month, path in sorted(found.items()):
            frame, excluded = normalize_month(_read_archive(path), zones, study.cutoff_minutes)
            if set(pd.to_datetime(frame["service_date"]).dt.strftime("%Y-%m")) != {month}:
                raise ValueError(f"{path.name}: rows outside service month {month}.")
            directory = result / f"service_month={month}"
            directory.mkdir(parents=True)
            pq.write_table(pa.Table.from_pandas(frame, schema=HISTORY_SCHEMA, preserve_index=False),
                           directory / "flights.parquet")
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            months[month] = {"archive": path.name, "archive_sha256": checksum, "rows": len(frame), **excluded}
            print(f"{month}: {len(frame):,} flights", flush=True)
        report = {
            "months": months,
            "rows": sum(item["rows"] for item in months.values()),
            "history_sha256": hashlib.sha256(
                "".join(item["archive_sha256"] for _, item in sorted(months.items())).encode()).hexdigest(),
        }
        (result / "bts_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result.rename(output)
    return report


def _read_archive(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path.name}: expected exactly one CSV member.")
        with archive.open(members[0]) as stream:
            return pd.read_csv(stream, usecols=list(SOURCE_COLUMNS), dtype=SOURCE_COLUMNS, encoding="latin-1")
