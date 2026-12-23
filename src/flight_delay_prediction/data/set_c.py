"""Set C: calendar, scheduled traffic, and rolling statistics from completed flights.

Every column is known at the prediction cutoff (60 minutes before departure):

* calendar columns depend only on the origin-local service date;
* traffic columns count scheduled departures and arrivals, which airlines publish
  well ahead of the flight;
* rolling columns use only flights whose outcome was known by the cutoff. A flight
  is known when it departs (scheduled time plus any positive delay) or, if it was
  canceled, no later than its scheduled departure time.
"""

import json
import platform
import subprocess
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BLOCK = 1 << 32  # minutes per entity block in the composite search key
HOLIDAY_YEARS = range(2018, 2025)
MAX_DAYS = 14

# name, entity, window in minutes
ROLLING_WINDOWS = (
    ("origin_3h", "origin", 180),
    ("origin_24h", "origin", 24 * 60),
    ("carrier_24h", "carrier", 24 * 60),
    ("route_28d", "route", 28 * 24 * 60),
)
TRAFFIC_WINDOWS = (
    ("traffic_origin_deps_pm30", "origin", 30),
    ("traffic_origin_deps_pm180", "origin", 180),
    ("traffic_dest_arrs_pm30", "destination", 30),
)
CALENDAR_COLUMNS = (
    "cal_day_of_week", "cal_month", "cal_is_holiday_actual", "cal_is_holiday_observed",
    "cal_days_to_next_holiday", "cal_days_since_holiday",
)
FEATURE_VERSION = "set-c-v1"


def federal_holidays(year: int) -> dict[date, str]:
    """Federal holidays (5 U.S.C. 6103) on their actual calendar dates."""
    def nth_weekday(month: int, weekday: int, n: int) -> date:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))

    last_monday_may = date(year, 5, 31) - timedelta(days=(date(year, 5, 31).weekday()) % 7)
    holidays = {
        date(year, 1, 1): "New Year's Day",
        nth_weekday(1, 0, 3): "Martin Luther King Jr. Day",
        nth_weekday(2, 0, 3): "Washington's Birthday",
        last_monday_may: "Memorial Day",
        date(year, 7, 4): "Independence Day",
        nth_weekday(9, 0, 1): "Labor Day",
        nth_weekday(10, 0, 2): "Columbus Day",
        date(year, 11, 11): "Veterans Day",
        nth_weekday(11, 3, 4): "Thanksgiving Day",
        date(year, 12, 25): "Christmas Day",
    }
    if year >= 2021:
        holidays[date(year, 6, 19)] = "Juneteenth"
    return holidays


def observed_date(day: date) -> date:
    """Saturday holidays are observed on Friday, Sunday holidays on Monday."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def holiday_dates() -> tuple[set[date], set[date]]:
    actual: set[date] = set()
    for year in HOLIDAY_YEARS:
        actual |= set(federal_holidays(year))
    return actual, {observed_date(day) for day in actual}


def calendar_columns(service_dates: pd.Series) -> dict[str, np.ndarray]:
    """Calendar columns from the origin-local service date."""
    actual, observed = holiday_dates()
    days = pd.to_datetime(service_dates).reset_index(drop=True)
    ordinal = (days - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    actual_ord = {(pd.Timestamp(d) - pd.Timestamp("1970-01-01")).days for d in actual}
    observed_ord = {(pd.Timestamp(d) - pd.Timestamp("1970-01-01")).days for d in observed}
    union = np.array(sorted(actual_ord | observed_ord))
    after = np.searchsorted(union, ordinal, side="left")
    before = np.searchsorted(union, ordinal, side="right") - 1
    to_next = np.where(after < len(union), union[np.minimum(after, len(union) - 1)] - ordinal, MAX_DAYS)
    since = np.where(before >= 0, ordinal - union[np.maximum(before, 0)], MAX_DAYS)
    return {
        "cal_day_of_week": days.dt.dayofweek.to_numpy().astype(np.float64),
        "cal_month": days.dt.month.to_numpy().astype(np.float64),
        "cal_is_holiday_actual": np.isin(ordinal, list(actual_ord)).astype(np.float64),
        "cal_is_holiday_observed": np.isin(ordinal, list(observed_ord)).astype(np.float64),
        "cal_days_to_next_holiday": np.minimum(to_next, MAX_DAYS).astype(np.float64),
        "cal_days_since_holiday": np.minimum(since, MAX_DAYS).astype(np.float64),
    }


def window_sums(event_keys, event_minutes, values, query_keys, low, high, low_side, high_side):
    """Sum event values per query over entity-matched event times in a window.

    Events and queries share a composite key of entity and minute, so a single
    sorted array and cumulative sums answer every query.
    """
    composite = event_keys.astype(np.int64) * BLOCK + event_minutes
    order = np.argsort(composite, kind="stable")
    composite = composite[order]
    cumulative = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values[order], axis=0)])
    left = np.searchsorted(composite, query_keys.astype(np.int64) * BLOCK + low, side=low_side)
    right = np.searchsorted(composite, query_keys.astype(np.int64) * BLOCK + high, side=high_side)
    return cumulative[right] - cumulative[left]


def _minutes(series: pd.Series) -> np.ndarray:
    stamps = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return ((stamps - pd.Timestamp("1970-01-01")) // pd.Timedelta(minutes=1)).to_numpy().astype(np.int64)


def known_minutes(frame: pd.DataFrame, lag_minutes: int = 0) -> np.ndarray:
    """Minute at which each flight's outcome is known.

    Canceled flights count as known at their scheduled departure. Operated flights
    are known when they depart, taken as the scheduled time plus any positive delay
    (early departures are treated as on time, which is later and so more cautious).
    lag_minutes delays every outcome further, as a sensitivity check on this rule.
    """
    scheduled = _minutes(frame["scheduled_departure_utc"])
    delay = frame["departure_delay_minutes"].to_numpy(dtype=float)
    positive = np.where(np.isfinite(delay) & (frame["cancelled"].to_numpy(dtype=float) == 0), np.maximum(delay, 0), 0)
    return scheduled + np.ceil(positive).astype(np.int64) + lag_minutes


def compute_columns(frame: pd.DataFrame, prior: dict, strength: float, lag_minutes: int = 0) -> dict[str, np.ndarray]:
    """All Set C columns for the rows of one frame, in row order."""
    frame = frame.reset_index(drop=True)
    scheduled = _minutes(frame["scheduled_departure_utc"])
    cutoff = _minutes(frame["cutoff_utc"])
    arrival = scheduled + frame["scheduled_elapsed_minutes"].to_numpy(dtype=float)
    keys = {
        "origin": pd.factorize(frame["origin"])[0],
        "carrier": pd.factorize(frame["carrier_dot_id"])[0],
        "route": pd.factorize(frame["origin"].astype(str) + ">" + frame["destination"].astype(str))[0],
    }
    columns = dict(calendar_columns(frame["service_date"]))

    # scheduled traffic, excluding the flight itself
    origin_all = pd.concat([frame["origin"], frame["destination"]]).astype(str)
    shared = pd.factorize(origin_all)[0]
    origin_shared, destination_shared = shared[: len(frame)], shared[len(frame):]
    ones = np.ones((len(frame), 1))
    for name, entity, half in TRAFFIC_WINDOWS:
        if entity == "origin":
            count = window_sums(origin_shared, scheduled, ones, origin_shared,
                                scheduled - half, scheduled + half, "left", "left")[:, 0] - 1
            columns[name] = count
        else:
            valid = np.isfinite(arrival)
            arrival_minutes = np.where(valid, np.floor(arrival), 0).astype(np.int64)
            count = window_sums(destination_shared[valid], arrival_minutes[valid], ones[valid],
                                destination_shared, arrival_minutes - half, arrival_minutes + half,
                                "left", "left")[:, 0] - valid.astype(float)
            columns[name] = np.where(valid, count, np.nan)

    # rolling statistics from flights already completed at the cutoff
    known = known_minutes(frame, lag_minutes)
    cancelled = frame["cancelled"].to_numpy(dtype=float)
    delay_eligible = frame["delay_eligible"].to_numpy(dtype=bool)
    values = np.column_stack([
        frame["cancellation_eligible"].to_numpy(dtype=float),
        np.where(cancelled == 1, 1.0, 0.0),
        delay_eligible.astype(float),
        np.where(delay_eligible & (frame["delay_15_target"].to_numpy(dtype=float) == 1), 1.0, 0.0),
        np.where(delay_eligible, frame["nonnegative_delay_target_minutes"].to_numpy(dtype=float), 0.0),
    ])
    for name, entity, window in ROLLING_WINDOWS:
        totals = window_sums(keys[entity], known, values, keys[entity],
                             cutoff - window, cutoff, "right", "right")
        flights, canceled, operated, late, minutes = totals.T
        columns[f"{name}_flights"] = flights
        # Rates shrink toward the 2019-2021 rate, so a window with few flights stays near it.
        columns[f"{name}_cancel_rate"] = (canceled + strength * prior["cancel_rate"]) / (flights + strength)
        columns[f"{name}_delay15_rate"] = (late + strength * prior["delay15_rate"]) / (operated + strength)
        if entity == "origin":
            columns[f"{name}_mean_delay_minutes"] = (
                (minutes + strength * prior["mean_delay_minutes"]) / (operated + strength))
    return columns


def verify_point_in_time(frame: pd.DataFrame, columns: dict, rows: int, seed: int, lag_minutes: int = 0) -> int:
    """Recompute rolling counts for sampled rows by brute force and require equality."""
    frame = frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(frame), size=min(rows, len(frame)), replace=False)
    known = known_minutes(frame, lag_minutes)
    cutoff = _minutes(frame["cutoff_utc"])
    entity_values = {
        "origin": pd.factorize(frame["origin"])[0],
        "carrier": pd.factorize(frame["carrier_dot_id"])[0],
        "route": pd.factorize(frame["origin"].astype(str) + ">" + frame["destination"].astype(str))[0],
    }
    eligible = frame["cancellation_eligible"].to_numpy(dtype=bool)
    mismatches = 0
    for index in chosen:
        for name, entity, window in ROLLING_WINDOWS:
            used = (
                (entity_values[entity] == entity_values[entity][index]) & eligible
                & (known <= cutoff[index]) & (known > cutoff[index] - window)
            )
            if used.sum() != columns[f"{name}_flights"][index]:
                mismatches += 1
            if used.any() and (known[used] > cutoff[index]).any():
                mismatches += 1
        if known[index] <= cutoff[index]:  # a flight is never known before its own cutoff
            mismatches += 1
    if mismatches:
        raise ValueError(f"Set C point-in-time check failed for {mismatches} sampled comparisons.")
    return len(chosen)


def set_c_model_inputs(names: list[str]) -> list[str]:
    return [name for name in names if name != "flight_id"]


def build_set_c(
    features: Path, labels: Path, output: Path,
    include_holdout: bool = False, prior_strength: float = 10.0, verify_rows: int = 2000, seed: int = 42,
    outcome_lag_minutes: int = 0,
) -> dict:
    """Write one Set C partition for every Set A feature partition of the chosen splits.

    The holdout partitions are skipped unless include_holdout is true, because the
    rolling statistics for 2023 flights read 2023 outcomes. Scheduled traffic uses
    schedule columns only and so reads every split.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    splits = ("train", "validation", "test") if include_holdout else ("train", "validation")
    feature_paths = sorted(features.glob("split=*/service_month=*/features.parquet"))
    if not feature_paths:
        raise ValueError(f"No Set A feature partitions found in {features}.")

    parts = []
    for path in feature_paths:
        split = path.parent.parent.name.removeprefix("split=")
        month = path.parent.name.removeprefix("service_month=")
        frame = pq.read_table(path).to_pandas()
        if split in splits:
            label_path = labels / path.relative_to(features).with_name("labels.parquet")
            label_frame = pq.read_table(label_path).to_pandas()
            frame = frame.merge(label_frame, on="flight_id", how="left", validate="one_to_one")
            if frame["cancellation_eligible"].isna().any():
                raise ValueError(f"{path}: feature rows without label rows.")
        else:  # schedule only: no outcomes enter the table
            for name in ("cancelled", "departure_delay_minutes", "delay_eligible",
                         "cancellation_eligible", "delay_15_target", "nonnegative_delay_target_minutes"):
                frame[name] = np.nan if name in ("cancelled", "departure_delay_minutes",
                                                 "delay_15_target", "nonnegative_delay_target_minutes") else False
        frame["_split"], frame["_month"] = split, month
        parts.append(frame)
    table = pd.concat(parts, ignore_index=True)
    table["cancellation_eligible"] = table["cancellation_eligible"].astype(bool)
    table["delay_eligible"] = table["delay_eligible"].astype(bool)

    training = table[table["_split"] == "train"]
    prior = {
        "cancel_rate": float((training["cancelled"] == 1).sum() / training["cancellation_eligible"].sum()),
        "delay15_rate": float(training["delay_15_target"].sum() / training["delay_eligible"].sum()),
        "mean_delay_minutes": float(training["nonnegative_delay_target_minutes"].sum() / training["delay_eligible"].sum()),
    }
    columns = compute_columns(table, prior, prior_strength, outcome_lag_minutes)
    checked = verify_point_in_time(table, columns, verify_rows, seed, outcome_lag_minutes)
    names = list(columns)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as scratch:
        result = Path(scratch) / "build"
        result.mkdir()
        counts: Counter = Counter()
        coverage: dict[str, int] = Counter()
        for (split, month), index in table.groupby(["_split", "_month"]).indices.items():
            if split not in splits:
                continue
            arrays = {"flight_id": pa.array(table["flight_id"].to_numpy()[index], pa.string())}
            for name in names:
                arrays[name] = pa.array(columns[name][index], pa.float64(), from_pandas=True)
            directory = result / f"split={split}" / f"service_month={month}"
            directory.mkdir(parents=True)
            pq.write_table(pa.table(arrays), directory / "set_c.parquet")
            counts[split] += len(index)
            for name in names:
                coverage[name] += int(np.isfinite(columns[name][index]).sum())
        total = sum(counts.values())
        report = {
            "version": FEATURE_VERSION,
            "holdout_included": include_holdout,
            "rows_by_split": dict(counts),
            "rows": total,
            "prior_strength": prior_strength,
            "outcome_lag_minutes": outcome_lag_minutes,
            "prior_from_train_2019_2021": prior,
            "rolling_windows": [{"name": n, "entity": e, "window_minutes": w} for n, e, w in ROLLING_WINDOWS],
            "traffic_windows": [{"name": n, "entity": e, "half_window_minutes": w} for n, e, w in TRAFFIC_WINDOWS],
            "holiday_years": [HOLIDAY_YEARS.start, HOLIDAY_YEARS.stop - 1],
            "outcome_known_rule": "canceled: scheduled departure; operated: scheduled departure plus positive delay",
            "rolling_rule": "flights with known time in (cutoff - window, cutoff]",
            "point_in_time_rows_checked": checked,
            "point_in_time_violations": 0,  # a violation raises before anything is published
            "non_null_share": {name: round(coverage[name] / total, 4) for name in names} if total else {},
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_inputs": set_c_model_inputs(names),
        }
        (result / "set_c_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result.rename(output)
    return report


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
