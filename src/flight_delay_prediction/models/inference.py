"""Single-flight replay using trusted, precomputed historical feature rows."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from numbers import Integral, Real
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from ..data.fixture import FEATURE_COLUMNS, SET_A_COLUMNS
from ..data.full_history import SET_C_VERSION
from ..data.schedule import normalize_flight_key, scheduled_departure_utc
from ..data.set_c import CALENDAR_COLUMNS, FEATURE_VERSION, ROLLING_WINDOWS, TRAFFIC_WINDOWS
from ..data.weather import AIRPORT_COLUMNS, SIDES, WEATHER_COLUMNS
from .artifacts import _verified_bytes, load_model
from .baselines import TASKS

WEATHER_INPUTS = {f"{side}_{field}" for side in SIDES for field in AIRPORT_COLUMNS.values()}
WEATHER_INPUTS.update(f"{side}_wx_{field}" for side in SIDES
                      for field in (*WEATHER_COLUMNS.values(), "age_minutes", "missing", "stale"))
OBS_TIMES = {f"{side}_wx_obs_time_utc" for side in SIDES}
CONTEXT_INPUTS = set(CALENDAR_COLUMNS) | {name for name, *_ in TRAFFIC_WINDOWS}
for prefix, entity, _ in ROLLING_WINDOWS:
    CONTEXT_INPUTS.update(f"{prefix}_{field}" for field in ("flights", "cancel_rate", "delay15_rate"))
    if entity == "origin":
        CONTEXT_INPUTS.add(f"{prefix}_mean_delay_minutes")


@dataclass(frozen=True)
class Prediction:
    flight_id: str
    cancellation_probability: float
    delay_15_probability_if_operated: float
    delay_minutes_if_operated: float
    model_version: str
    run_id: str
    feature_set: str
    feature_path: str
    families: dict[str, str]
    calibrated: dict[str, bool]
    thresholds: dict[str, float | None]
    missing_weather: bool | None
    stale_weather: bool | None
    fallback_used: bool
    task_paths: dict[str, str]
    task_versions: dict[str, str]
    task_runs: dict[str, str]


def _utc(value, name):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or pd.isna(value) or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC timestamp.")
    return value


def _number(value, name, *, nullable=False, flag=False):
    if nullable and (value is None or value is pd.NA or
                     isinstance(value, Real) and math.isnan(value)):
        return np.nan
    if flag and isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _schedule(row):
    missing = (FEATURE_COLUMNS - {"split"}) - row.keys()
    if missing:
        raise ValueError(f"Missing schedule fields: {sorted(missing)}")
    for name in ("carrier_dot_id", "flight_number"):
        if isinstance(row[name], bool) or not isinstance(row[name], Integral):
            raise ValueError(f"{name} must be an integer.")
    for name in ("flight_id", "origin", "destination", "origin_timezone"):
        if not isinstance(row[name], str):
            raise ValueError(f"{name} must be a string.")
    day = row["service_date"]
    if isinstance(day, datetime):
        day = day.date()
    if not isinstance(day, (str, date)):
        raise ValueError("Invalid service_date.")
    hhmm = row["scheduled_departure_hhmm"]
    if not isinstance(hhmm, str) or len(hhmm) != 4:
        raise ValueError("scheduled_departure_hhmm must be a four-digit string.")
    key = normalize_flight_key({
        "FL_DATE": str(day), "DOT_CODE": str(row["carrier_dot_id"]), "FL_NUMBER": str(row["flight_number"]),
        "ORIGIN": row["origin"], "DEST": row["destination"], "CRS_DEP_TIME": hhmm,
    })
    if (row["flight_id"] != key.flight_id or row["origin"] != key.origin
            or row["destination"] != key.destination):
        raise ValueError("Schedule fields must match the normalized flight_id.")
    try:
        departure = scheduled_departure_utc(key, ZoneInfo(row["origin_timezone"]))
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError("Invalid origin_timezone.") from exc
    cutoff = _utc(row["cutoff_utc"], "cutoff_utc")
    if (_utc(row["scheduled_departure_utc"], "scheduled_departure_utc") != departure
            or cutoff != departure - timedelta(minutes=60)):
        raise ValueError("Expected the scheduled UTC departure and its 60-minute cutoff.")
    inputs = {name: row[name] for name in SET_A_COLUMNS}
    for name in ("scheduled_elapsed_minutes", "distance_miles"):
        inputs[name] = _number(row[name], name, nullable=True)
        if inputs[name] < 0:
            raise ValueError(f"{name} cannot be negative.")
    return inputs, cutoff


def _weather_status(row, cutoff, policy):
    if not (WEATHER_INPUTS | OBS_TIMES).intersection(row):
        return True, False
    missing = (WEATHER_INPUTS | OBS_TIMES) - row.keys()
    if missing:
        raise ValueError(f"Incomplete weather row. Include the audit timestamps: {sorted(missing)}")
    unavailable = stale = False
    for side in SIDES:
        prefix = f"{side}_wx_"
        flags = [_number(row[prefix + field], prefix + field, flag=True) for field in ("missing", "stale")]
        if any(flag not in (0, 1) for flag in flags):
            raise ValueError(f"Invalid {side} weather flags.")
        observed = row[prefix + "obs_time_utc"]
        if flags[0]:
            fields = (*WEATHER_COLUMNS.values(), "age_minutes", "obs_time_utc")
            if flags[1] or any(not pd.isna(row[prefix + name]) for name in fields):
                raise ValueError(f"Missing {side} weather must have null observations and no stale flag.")
            unavailable = True
            continue
        age = (cutoff - _utc(observed, prefix + "obs_time_utc")).total_seconds() / 60
        if age < policy["report_lag_minutes"]:
            raise ValueError(f"{side} observation unavailable at cutoff minus report lag.")
        reported_age = _number(row[prefix + "age_minutes"], prefix + "age_minutes")
        if not math.isclose(age, reported_age, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Inconsistent {side} weather age.")
        if age > policy["max_age_minutes"]:
            unavailable = True
            continue
        if bool(flags[1]) != (age > policy["stale_after_minutes"]):
            raise ValueError(f"Inconsistent {side} stale flag.")
        stale |= bool(flags[1])
    return unavailable, stale


class InferenceService:
    """Load once per application. Supply a separate trusted Set A service for fallback."""

    def __init__(self, manifest_path: Path, *, trusted_manifest_sha256: str,
                 families: Mapping[str, str] | None = None, fallback: "InferenceService | None" = None):
        path = Path(manifest_path)
        manifest = json.loads(_verified_bytes(path, trusted_manifest_sha256))
        if families is not None and set(families) != set(TASKS):
            raise ValueError(f"Specify one family per task: {list(TASKS)}")
        self.models = {}
        for task in TASKS:
            try:
                self.models[task] = load_model(path, task, trusted_manifest_sha256=trusted_manifest_sha256,
                                               family=None if families is None else families[task])
            except (OSError, ValueError, ImportError, EOFError) as exc:
                raise ValueError(f"Cannot load {task} from {path}: {exc}") from exc
        self.feature_set = manifest["feature_set"]
        self.run_id = manifest.get("run_id", path.resolve().parent.name)
        self.dataset_hash = manifest["dataset"]["label_manifest_sha256"]
        self.version = trusted_manifest_sha256
        self.extra = tuple(manifest["allowlist"]["added_numeric"])
        self.weather = None
        expected = set()
        if self.feature_set in ("B", "C"):
            expected.update(WEATHER_INPUTS)
            policy = manifest.get("weather") or manifest["dataset"].get("weather")
            if not isinstance(policy, dict):
                raise ValueError("Missing weather policy in manifest.")
            self.weather = {**policy}
            self.weather.setdefault("stale_after_minutes", 120)  # original Set B default
            lag, stale, maximum = (self.weather.get(k) for k in
                                   ("report_lag_minutes", "stale_after_minutes", "max_age_minutes"))
            if not all(type(v) is int for v in (lag, stale, maximum)) or lag < 0 or not 0 < stale <= maximum:
                raise ValueError("Invalid weather timing policy in manifest.")
        if self.feature_set in ("C", "A+C"):
            context = manifest.get("set_c") or manifest["dataset"].get("set_c")
            if not isinstance(context, dict) or context.get("version") not in (FEATURE_VERSION, SET_C_VERSION):
                raise ValueError("Unsupported Set C feature version.")
            expected.update(CONTEXT_INPUTS)
        if set(self.extra) != expected:
            raise ValueError("Artifact inputs do not match the published feature contract.")
        if fallback is not None and (fallback.feature_set != "A" or fallback.dataset_hash != self.dataset_hash):
            raise ValueError("Fallback requires Set A models from the same label manifest.")
        self.fallback = fallback

    def prepare(self, row: Mapping, *, weather: Mapping | None = None,
                context: Mapping | None = None):
        """Validate cutoff-safe inputs and return the selected service, frame and weather flags."""
        if not isinstance(row, Mapping):
            raise ValueError("Expected a single flight feature mapping.")
        row = dict(row)
        for source, part, fields in (("weather", weather, WEATHER_INPUTS | OBS_TIMES),
                                     ("context", context, CONTEXT_INPUTS)):
            if part is None:
                continue
            if not isinstance(part, Mapping) or part.get("flight_id") != row.get("flight_id"):
                raise ValueError(f"{source} flight_id does not match the schedule.")
            values = {k: v for k, v in part.items() if k not in ("flight_id", "split", "service_month")}
            if not values or set(values) - fields or row.keys() & values.keys():
                raise ValueError(f"Unexpected or duplicate {source} columns.")
            row.update(values)
        allowed = FEATURE_COLUMNS | set(self.extra) | {"service_month"}
        if self.weather:
            allowed |= OBS_TIMES
        unexpected = set(row) - allowed
        if unexpected:
            raise ValueError(f"Unexpected fields. Supply only historical features: {sorted(map(str, unexpected))}")
        inputs, cutoff = _schedule(row)
        missing = stale = None
        selected = self
        if self.weather:
            missing, stale = _weather_status(row, cutoff, self.weather)
            if missing:
                if self.fallback is None:
                    raise ValueError("Weather unavailable. Configure compatible Set A fallback artifacts.")
                selected = self.fallback
        for name in selected.extra:
            if name not in row:
                raise ValueError(f"Missing required feature: {name}")
            is_flag = name.endswith(("_wx_ceiling_unlimited", "_wx_thunderstorm", "_wx_snow",
                                     "_wx_freezing_precip", "_wx_fog", "_wx_rain", "_wx_missing", "_wx_stale"))
            inputs[name] = _number(row[name], name, nullable=True, flag=is_flag)
        frame = pd.DataFrame([inputs], columns=[*SET_A_COLUMNS, *selected.extra])
        return selected, frame, missing, stale

    def prepare_task(self, task, row, *, weather=None, context=None, prior=None):
        selected, frame, missing, stale = self.prepare(row, weather=weather, context=context)
        return selected.models[task], frame, selected is not self, missing, stale

    @staticmethod
    def _score(task, model, frame):
        value = float(model.predict(frame)[0])
        if not math.isfinite(value) or value < 0 or (TASKS[task]["kind"] == "classification" and value > 1):
            raise ValueError(f"Invalid prediction for {task}. Check model and input compatibility.")
        return value

    def predict(self, row: Mapping, *, weather: Mapping | None = None,
                context: Mapping | None = None) -> Prediction:
        """Score one feature-only row. Never join labels or reconstruct historical outcomes."""
        selected, frame, missing, stale = self.prepare(row, weather=weather, context=context)
        return self._predict_prepared(row, selected, frame, missing, stale)

    def _predict_prepared(self, row, selected, frame, missing, stale, *, delays=None, extended=None):
        """Evaluate only the chosen task models and record the exact artifacts used."""
        models = dict(selected.models)
        if delays is not None:
            models.update(delays.models)
        scores = {task: self._score(task, model, extended if delays and task in delays.models else frame)
                  for task, model in models.items()}
        fallback = selected is not self
        path = "schedule_fallback" if fallback else f"set_{selected.feature_set.lower()}"
        paths = dict.fromkeys(models, path)
        version = selected.version
        if delays is not None:
            paths.update(dict.fromkeys(delays.models, "set_d"))
            version += "+" + delays.version
            path = "set_d"
        classifiers = {k: m for k, m in models.items() if TASKS[k]["kind"] == "classification"}
        return Prediction(
            flight_id=row["flight_id"], cancellation_probability=scores["cancellation"],
            delay_15_probability_if_operated=scores["delay_15"], delay_minutes_if_operated=scores["delay_minutes"],
            model_version=version, run_id=selected.run_id, feature_set="D" if delays else selected.feature_set,
            feature_path=path, task_paths=paths,
            task_versions={k: m.model_version for k, m in models.items()},
            task_runs={k: m.run_id for k, m in models.items()},
            families={k: m.family for k, m in models.items()},
            calibrated={k: m.calibrator is not None for k, m in classifiers.items()},
            thresholds={k: m.threshold for k, m in classifiers.items()},
            missing_weather=missing, stale_weather=stale, fallback_used=fallback,
        )
