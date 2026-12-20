"""Join cutoff-safe weather at both route ends to the Set A features."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MICROS_PER_MINUTE = 60_000_000
TIME_BITS = 48  # five years of microseconds fit under 2**48

# Source column -> feature suffix. Observed weather only.
WEATHER_COLUMNS = {
    "temp_c": "temp_c", "dewpoint_c": "dewpoint_c",
    "relative_humidity_pct": "relative_humidity_pct", "wind_speed_ms": "wind_speed_ms",
    "wind_gust_ms": "wind_gust_ms", "wind_dir_deg": "wind_dir_deg",
    "visibility_m": "visibility_m", "ceiling_m": "ceiling_m",
    "ceiling_unlimited": "ceiling_unlimited",
    "sea_level_pressure_hpa": "sea_level_pressure_hpa", "precip_1h_mm": "precip_1h_mm",
    "snow_depth_cm": "snow_depth_cm", "sky_cover_oktas": "sky_cover_oktas",
    "wx_thunderstorm": "thunderstorm", "wx_snow": "snow",
    "wx_freezing_precip": "freezing_precip", "wx_fog": "fog", "wx_rain": "rain",
    "flight_category_ordinal": "flight_category_ordinal", "speci_count_1h": "speci_count_1h",
}
AIRPORT_COLUMNS = {"latitude": "latitude", "longitude": "longitude", "elevation_m": "elevation_m"}
SIDES = ("origin", "destination")


def _weather_fields(panel_schema: pa.Schema) -> list[pa.Field]:
    fields = []
    for side in SIDES:
        for source, suffix in WEATHER_COLUMNS.items():
            fields.append(pa.field(f"{side}_wx_{suffix}", panel_schema.field(source).type))
        fields += [
            pa.field(f"{side}_wx_age_minutes", pa.float64()),
            pa.field(f"{side}_wx_missing", pa.bool_(), nullable=False),
            pa.field(f"{side}_wx_stale", pa.bool_(), nullable=False),
            pa.field(f"{side}_wx_obs_time_utc", pa.timestamp("us", tz="UTC")),
        ]
    return fields


def set_b_model_inputs(panel_schema: pa.Schema) -> list[str]:
    """Names of the Set B columns that may be model inputs (everything except the audit timestamp)."""
    names = [f"{side}_{name}" for side in SIDES for name in AIRPORT_COLUMNS.values()]
    names += [
        field.name for field in _weather_fields(panel_schema) if not field.name.endswith("_obs_time_utc")
    ]
    return names


def build_weather_features(
    features: Path,
    airports: Path,
    weather: Path,
    output: Path,
    report_lag_minutes: int = 0,
    max_age_minutes: int = 360,
    stale_after_minutes: int = 120,
) -> dict:
    """Publish one weather row per Set A feature row, using only observations at or before the cutoff.

    The join keys on the observation's own timestamp, never on its hourly bucket. An
    observation is usable when obs_time_utc <= cutoff_utc - report_lag_minutes. Missing
    stations and observations older than max_age_minutes yield null weather with a
    missing flag. Observations older than stale_after_minutes are flagged stale.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    if report_lag_minutes < 0 or not 0 < stale_after_minutes <= max_age_minutes:
        raise ValueError("Expected lag >= 0 and 0 < stale_after_minutes <= max_age_minutes.")
    partitions = sorted(features.glob("split=*/service_month=*/features.parquet"))
    if not partitions:
        raise ValueError(f"No Set A feature partitions found in {features}.")

    reference = pq.read_table(
        airports, columns=["iata_code", "isd_station_id", *AIRPORT_COLUMNS]
    ).to_pylist()
    by_airport = {row["iata_code"].strip().upper(): row for row in reference if row["iata_code"]}

    cutoffs = [pq.read_table(path, columns=["cutoff_utc"]).column("cutoff_utc") for path in partitions]
    cutoff_us = np.concatenate([_micros(column) for column in cutoffs])
    lowest = int(cutoff_us.min()) - (max_age_minutes + report_lag_minutes) * MICROS_PER_MINUTE
    highest = int(cutoff_us.max())
    panel = _load_panel(weather, lowest, highest)
    station_codes = {s: i for i, s in enumerate(pc.unique(panel["isd_station_id"]).to_pylist())}
    codes = pc.index_in(panel["isd_station_id"], pa.array(list(station_codes))).to_numpy()
    times = _micros(panel["obs_time_utc"])
    time_zero = int(times.min())
    keys = (codes.astype(np.int64) << TIME_BITS) | (times - time_zero)
    order = np.argsort(keys, kind="stable")
    panel = panel.take(pa.array(order))
    keys = keys[order]
    times = times[order]

    schema_fields = [
        pa.field("flight_id", pa.string(), nullable=False),
        *[pa.field(f"{side}_{name}", pa.float64()) for side in SIDES for name in AIRPORT_COLUMNS.values()],
        *_weather_fields(panel.schema),
    ]
    schema = pa.schema(schema_fields)

    counts = Counter()
    by_month = defaultdict(Counter)
    by_airport_counts = defaultdict(Counter)
    ages = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        for path in partitions:
            split = path.parent.parent.name.removeprefix("split=")
            month = path.parent.name.removeprefix("service_month=")
            table = pq.read_table(path, columns=["flight_id", "origin", "destination", "cutoff_utc"])
            flight_cutoffs = _micros(table["cutoff_utc"])
            columns = {"flight_id": table["flight_id"]}
            matched = {}
            joined = {}
            for side in SIDES:
                airports_here = [code for code in table[side].to_pylist()]
                for name, source in AIRPORT_COLUMNS.items():
                    columns[f"{side}_{name}"] = pa.array(
                        [_float(by_airport.get(code, {}).get(source)) for code in airports_here],
                        type=pa.float64(),
                    )
                stations = [by_airport.get(code, {}).get("isd_station_id") for code in airports_here]
                index, observed_us = _lookup(
                    stations, station_codes, flight_cutoffs, report_lag_minutes, time_zero,
                    keys, times, max_age_minutes,
                )
                found = index >= 0
                if (observed_us[found] > flight_cutoffs[found] - report_lag_minutes * MICROS_PER_MINUTE).any():
                    raise ValueError(f"{path}: a {side} observation is later than the cutoff minus the lag.")
                taken = panel.take(pa.array(np.where(found, index, 0), mask=~found))
                for source, suffix in WEATHER_COLUMNS.items():
                    columns[f"{side}_wx_{suffix}"] = taken[source]
                age_minutes = np.where(found, (flight_cutoffs - observed_us) / MICROS_PER_MINUTE, np.nan)
                columns[f"{side}_wx_age_minutes"] = pa.array(age_minutes, mask=~found, type=pa.float64())
                columns[f"{side}_wx_missing"] = pa.array(~found)
                columns[f"{side}_wx_stale"] = pa.array(found & (age_minutes > stale_after_minutes))
                columns[f"{side}_wx_obs_time_utc"] = taken["obs_time_utc"]
                matched[side] = found
                joined[side] = age_minutes
                ages.append(age_minutes[found])
            ordered = pa.table({field.name: columns[field.name] for field in schema}, schema=schema)
            directory = result / f"split={split}" / f"service_month={month}"
            directory.mkdir(parents=True)
            pq.write_table(ordered, directory / "weather.parquet")

            counts["rows"] += table.num_rows
            by_month[month]["rows"] += table.num_rows
            for side in SIDES:
                counts[f"{side}_matched"] += int(matched[side].sum())
                by_month[month][f"{side}_matched"] += int(matched[side].sum())
                counts[f"{side}_stale"] += int((matched[side] & (joined[side] > stale_after_minutes)).sum())
            both = matched["origin"] & matched["destination"]
            counts["both_matched"] += int(both.sum())
            by_month[month]["both_matched"] += int(both.sum())
            for code, ok in zip(table["origin"].to_pylist(), matched["origin"]):
                by_airport_counts[code]["rows"] += 1
                by_airport_counts[code]["origin_matched"] += int(ok)

        all_ages = np.concatenate(ages) if ages else np.array([])
        report = {
            "airport_reference": airports.name,
            "airport_reference_sha256": _sha256(airports),
            "weather_file": weather.name,
            "weather_sha256": _sha256(weather),
            "report_lag_minutes": report_lag_minutes,
            "max_age_minutes": max_age_minutes,
            "stale_after_minutes": stale_after_minutes,
            "join_rule": "latest observation with obs_time_utc <= cutoff_utc - report_lag_minutes",
            "rows": counts["rows"],
            "origin_matched": counts["origin_matched"],
            "destination_matched": counts["destination_matched"],
            "both_matched": counts["both_matched"],
            "point_in_time_violations": 0,  # a violation raises before anything is published
            "origin_stale": counts["origin_stale"],
            "destination_stale": counts["destination_stale"],
            "age_minutes_percentiles": {
                str(q): float(np.percentile(all_ages, q)) for q in (1, 25, 50, 75, 95, 99)
            } if all_ages.size else {},
            "model_inputs": set_b_model_inputs(panel.schema),
        }
        (result / "weather_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_csv(result / "coverage_by_month.csv", ("service_month", "rows", "origin_matched",
                                                       "destination_matched", "both_matched"),
                   [(m, c["rows"], c["origin_matched"], c["destination_matched"], c["both_matched"])
                    for m, c in sorted(by_month.items())])
        _write_csv(result / "coverage_by_origin.csv", ("origin", "rows", "origin_matched"),
                   [(a, c["rows"], c["origin_matched"]) for a, c in sorted(by_airport_counts.items())])
        result.rename(output)
    return report


def _lookup(stations, station_codes, flight_cutoffs, lag_minutes, time_zero, keys, times, max_age_minutes):
    """Return (row index, observation time) of the latest usable observation, or -1."""
    size = len(stations)
    index = np.full(size, -1, dtype=np.int64)
    observed = np.zeros(size, dtype=np.int64)
    codes = np.array([station_codes.get(s, -1) for s in stations], dtype=np.int64)
    limit = flight_cutoffs - lag_minutes * MICROS_PER_MINUTE
    usable = (codes >= 0) & (limit >= time_zero)
    wanted = (codes[usable] << TIME_BITS) | (limit[usable] - time_zero)
    position = np.searchsorted(keys, wanted, side="right") - 1
    valid = position >= 0
    same_station = np.zeros(position.size, dtype=bool)
    same_station[valid] = (keys[position[valid]] >> TIME_BITS) == (wanted[valid] >> TIME_BITS)
    fresh = np.zeros(position.size, dtype=bool)
    fresh[same_station] = (
        flight_cutoffs[usable][same_station] - times[position[same_station]]
        <= max_age_minutes * MICROS_PER_MINUTE
    )
    chosen = np.where(fresh, position, -1)
    index[usable] = chosen
    observed[usable] = np.where(fresh, times[np.where(fresh, position, 0)], 0)
    return index, observed


def _load_panel(weather: Path, lowest: int, highest: int) -> pa.Table:
    names = ["isd_station_id", "obs_time_utc", *WEATHER_COLUMNS]
    schema = pq.read_schema(weather)
    missing = [name for name in [*names, "obs_missing"] if name not in schema.names]
    if missing:
        raise ValueError(f"{weather}: missing columns: {', '.join(missing)}.")
    table = pq.read_table(weather, columns=[*names, "obs_missing"])
    keep = pc.and_(
        pc.and_(pc.invert(table["obs_missing"]), pc.is_valid(table["obs_time_utc"])),
        pc.and_(
            pc.greater_equal(pc.cast(table["obs_time_utc"], pa.int64()), lowest),
            pc.less_equal(pc.cast(table["obs_time_utc"], pa.int64()), highest),
        ),
    )
    return table.filter(keep).select(names)


def _micros(column) -> np.ndarray:
    return pc.cast(pa.chunked_array(column) if not isinstance(column, pa.ChunkedArray) else column,
                   pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_numpy()


def _float(value):
    return None if value is None else float(value)


def _write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
