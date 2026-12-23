"""Set C v2 and Set D: features for the study flights, computed from full BTS history.

Set C v2 has exactly the Set C columns; only the flights behind the statistics
differ (every reported flight, not the Kaggle sample).

Set D describes the same aircraft's previous flight. It is defined only when that
flight is linked: scheduled within the last 24 hours, scheduled to arrive at this
flight's origin, and due before this departure. Other flights get prior_link = 0
and are scored by the Set C models. BTS records the aircraft that actually flew,
which can differ from the one assigned at the cutoff, so Set D results are
somewhat optimistic.
"""

import json
import platform
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .set_c import (ROLLING_WINDOWS, TRAFFIC_WINDOWS, HOLIDAY_YEARS, _git_commit, _minutes, compute_columns,
                    set_c_model_inputs, verify_point_in_time)

SET_C_VERSION = "set-c-v2"
SET_D_VERSION = "set-d-v1"
SET_D_INPUTS = ("prior_turn_minutes", "prior_dep_delay", "prior_arr_delay", "prior_overdue_minutes")
LINK_WINDOW_MINUTES = 24 * 60
# Longer than the widest rolling window plus any realistic delay, so a yearly chunk is exact.
HISTORY_BEFORE_DAYS = 45
HISTORY_AFTER_DAYS = 3
HOLDOUT_START = date(2023, 1, 1)
OUTCOMES = ("cancelled", "departure_delay_minutes", "arrival_delay_minutes",
            "delay_15_target", "nonnegative_delay_target_minutes")


def prior_leg_columns(frame: pd.DataFrame, lag_minutes: int = 0) -> pd.DataFrame:
    """Previous-leg columns for every row, using only what had happened by the cutoff."""
    frame = frame.reset_index(drop=True)
    scheduled = _minutes(frame["scheduled_departure_utc"]).astype(float)
    cutoff = _minutes(frame["cutoff_utc"]).astype(float) - lag_minutes
    arrival = scheduled + frame["scheduled_elapsed_minutes"].to_numpy(dtype=float)
    departure_delay = np.where(frame["cancelled"].to_numpy(dtype=float) == 0,
                               frame["departure_delay_minutes"].to_numpy(dtype=float), np.nan)
    arrival_delay = frame["arrival_delay_minutes"].to_numpy(dtype=float)

    tail = frame["tail"].fillna("").to_numpy(dtype=object)
    order = np.lexsort((scheduled, pd.factorize(tail)[0]))
    previous, current = order[:-1], order[1:]
    turn = scheduled[current] - arrival[previous]
    linked = (
        (tail[current] != "") & (tail[current] == tail[previous])
        & (scheduled[current] - scheduled[previous] <= LINK_WINDOW_MINUTES)
        & (frame["destination"].to_numpy(dtype=object)[previous] == frame["origin"].to_numpy(dtype=object)[current])
        & (turn >= 0)
    )
    previous, current, turn = previous[linked], current[linked], turn[linked]

    departed = scheduled[previous] + np.maximum(departure_delay[previous], 0) <= cutoff[current]
    arrived = arrival[previous] + np.maximum(arrival_delay[previous], 0) <= cutoff[current]
    columns = {name: np.full(len(frame), np.nan) for name in SET_D_INPUTS}
    columns["prior_turn_minutes"][current] = turn
    columns["prior_dep_delay"][current[departed]] = departure_delay[previous[departed]]
    columns["prior_arr_delay"][current[arrived]] = arrival_delay[previous[arrived]]
    overdue = np.maximum(cutoff[current] - arrival[previous], 0)
    columns["prior_overdue_minutes"][current[~arrived]] = overdue[~arrived]
    link = np.zeros(len(frame))
    link[current] = 1.0
    return pd.DataFrame({**columns, "prior_link": link})


def build_history_features(
    features: Path, labels: Path, history: Path, set_c_output: Path, set_d_output: Path,
    include_holdout: bool = False, prior_strength: float = 10.0, verify_rows: int = 600, seed: int = 42,
    outcome_lag_minutes: int = 0, holdout_start: date = HOLDOUT_START,
) -> dict:
    """Write Set C v2 and Set D partitions for every study flight of the chosen splits."""
    for output in (set_c_output, set_d_output):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    splits = ("train", "validation", "test") if include_holdout else ("train", "validation")
    history_report = json.loads((history / "bts_report.json").read_text(encoding="utf-8"))
    cohort = _cohort(features, labels, splits)
    training = cohort[cohort["split"] == "train"]
    if training.empty:
        raise ValueError("No training rows: the prior rates come from the training split.")
    prior = {
        "cancel_rate": float((training["cancelled"] == 1).sum() / training["cancellation_eligible"].sum()),
        "delay15_rate": float(training["delay_15_target"].sum() / training["delay_eligible"].sum()),
        "mean_delay_minutes": float(training["nonnegative_delay_target_minutes"].sum() / training["delay_eligible"].sum()),
    }

    set_c_parts, set_d_parts, checked, disagreements = [], [], 0, 0
    for year, rows in cohort.groupby(cohort["service_date"].dt.year):
        low = date(int(year), 1, 1) - timedelta(days=HISTORY_BEFORE_DAYS)
        high = date(int(year), 12, 31) + timedelta(days=HISTORY_AFTER_DAYS)
        flights = _history(history, low, high)
        if not include_holdout:  # schedule columns stay, outcomes of the holdout never enter
            hidden = (flights["service_date"] >= pd.Timestamp(holdout_start)).to_numpy()
            flights.loc[hidden, list(OUTCOMES)] = np.nan
            flights.loc[hidden, ["cancellation_eligible", "delay_eligible"]] = False
        position = pd.Series(np.arange(len(flights)), index=flights["flight_id"]).reindex(rows["flight_id"])
        if position.isna().any():
            raise ValueError(f"{year}: {int(position.isna().sum()):,} study flights are missing from the BTS history.")
        position = position.to_numpy().astype(np.int64)
        labeled = rows["split"].isin(("train", "validation", "test")).to_numpy()
        disagreements += _disagreements(rows[labeled], flights.iloc[position[labeled]])

        columns = compute_columns(flights, prior, prior_strength, outcome_lag_minutes)
        checked += verify_point_in_time(flights, columns, verify_rows, seed + int(year), outcome_lag_minutes)
        keys = rows[["flight_id", "split", "service_month"]].reset_index(drop=True)
        set_c_parts.append(pd.concat(
            [keys, pd.DataFrame({name: values[position] for name, values in columns.items()})], axis=1))
        legs = prior_leg_columns(flights, outcome_lag_minutes).iloc[position].reset_index(drop=True)
        set_d_parts.append(pd.concat([keys, legs], axis=1))
        print(f"{year}: {len(rows):,} study flights from {len(flights):,} BTS flights", flush=True)
        del flights, columns

    if disagreements > 0.001 * len(cohort):
        raise ValueError(f"{disagreements:,} study flights have outcomes that differ from BTS.")
    set_c, set_d = pd.concat(set_c_parts, ignore_index=True), pd.concat(set_d_parts, ignore_index=True)
    shared = {
        "holdout_included": include_holdout,
        "outcome_lag_minutes": outcome_lag_minutes,
        "history_sha256": history_report["history_sha256"],
        "outcome_disagreements_with_bts": int(disagreements),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    names = [name for name in set_c.columns if name not in ("flight_id", "split", "service_month")]
    report_c = {
        **shared,
        "version": SET_C_VERSION,
        "prior_strength": prior_strength,
        "prior_from_train_2019_2021": prior,
        "rolling_windows": [{"name": n, "entity": e, "window_minutes": w} for n, e, w in ROLLING_WINDOWS],
        "traffic_windows": [{"name": n, "entity": e, "half_window_minutes": w} for n, e, w in TRAFFIC_WINDOWS],
        "holiday_years": [HOLIDAY_YEARS.start, HOLIDAY_YEARS.stop - 1],
        "point_in_time_rows_checked": checked,
        "point_in_time_violations": 0,  # a violation raises before anything is published
        "model_inputs": set_c_model_inputs(names),
    }
    report_d = {
        **shared,
        "version": SET_D_VERSION,
        "link_rule": "same tail, previous scheduled flight within 24 h, arriving at this origin before departure",
        "tail_caveat": "BTS records the aircraft that flew, not the one assigned at the cutoff",
        "linked_share": round(float(set_d["prior_link"].mean()), 4),
        "model_inputs": list(SET_D_INPUTS),
    }
    report_c.update(_write(set_c, set_c_output, "set_c", names, report_c))
    report_d.update(_write(set_d, set_d_output, "set_d", [*SET_D_INPUTS, "prior_link"], report_d))
    return {"set_c": report_c, "set_d": report_d}


def _cohort(features: Path, labels: Path, splits) -> pd.DataFrame:
    parts = []
    for path in sorted(features.glob("split=*/service_month=*/features.parquet")):
        split = path.parent.parent.name.removeprefix("split=")
        if split not in splits:
            continue
        frame = pq.read_table(path, columns=["flight_id", "service_date"]).to_pandas()
        label_path = labels / path.relative_to(features).with_name("labels.parquet")
        frame = frame.merge(pq.read_table(label_path).to_pandas(), on="flight_id", how="left", validate="one_to_one")
        if frame["cancellation_eligible"].isna().any():
            raise ValueError(f"{path}: feature rows without label rows.")
        frame["split"], frame["service_month"] = split, path.parent.name.removeprefix("service_month=")
        parts.append(frame)
    if not parts:
        raise ValueError(f"No Set A feature partitions found in {features}.")
    cohort = pd.concat(parts, ignore_index=True)
    cohort["service_date"] = pd.to_datetime(cohort["service_date"])
    cohort[["cancellation_eligible", "delay_eligible"]] = cohort[["cancellation_eligible", "delay_eligible"]].astype(bool)
    return cohort


def _history(history: Path, low: date, high: date) -> pd.DataFrame:
    paths = sorted(str(path) for path in history.glob("service_month=*/flights.parquet")
                   if f"{low:%Y-%m}" <= path.parent.name.removeprefix("service_month=") <= f"{high:%Y-%m}")
    if not paths:
        raise ValueError(f"No BTS history between {low} and {high}.")
    table = ds.dataset(paths, format="parquet").to_table(
        filter=(pc.field("service_date") >= pa.scalar(low)) & (pc.field("service_date") <= pa.scalar(high)))
    frame = table.to_pandas()
    frame["service_date"] = pd.to_datetime(frame["service_date"])
    return frame


def _disagreements(cohort: pd.DataFrame, flights: pd.DataFrame) -> int:
    """Study labels and BTS outcomes must describe the same flights."""
    differs = np.zeros(len(cohort), dtype=bool)
    for name in ("cancelled", "departure_delay_minutes"):
        a, b = cohort[name].to_numpy(dtype=float), flights[name].to_numpy(dtype=float)
        differs |= ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return int(differs.sum())


def _write(table: pd.DataFrame, output: Path, stem: str, names: list, report: dict) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as scratch:
        result = Path(scratch) / "build"
        result.mkdir()
        counts: Counter = Counter()
        for (split, month), index in table.groupby(["split", "service_month"]).indices.items():
            arrays = {"flight_id": pa.array(table["flight_id"].to_numpy()[index], pa.string())}
            for name in names:
                arrays[name] = pa.array(table[name].to_numpy(dtype=float)[index], pa.float64(), from_pandas=True)
            directory = result / f"split={split}" / f"service_month={month}"
            directory.mkdir(parents=True)
            pq.write_table(pa.table(arrays), directory / f"{stem}.parquet")
            counts[split] += len(index)
        extra = {"rows": int(len(table)), "rows_by_split": dict(counts),
                 "non_null_share": {name: round(float(np.isfinite(table[name].to_numpy(dtype=float)).mean()), 4)
                                    for name in names}}
        (result / f"{stem}_report.json").write_text(
            json.dumps({**report, **extra}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result.rename(output)
    return extra
