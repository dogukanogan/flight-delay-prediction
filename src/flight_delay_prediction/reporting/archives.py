"""Validation-only readers. Never deserialize estimators or open test partitions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.holdout import FEATURE_SETS
from ..models.baselines import TASKS
from ..models.boosted import FAMILIES
from ..models.freeze import WINDOWS, apply_sigmoid

START, END = "2022-07-01", "2022-12-31"
BASELINES = {"classification": ("prevalence", "logistic_regression"),
             "regression": ("median", "ols_linear_regression")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_values(series, binary=False, probability=False):
    if not pd.api.types.is_numeric_dtype(series) or series.isna().any():
        raise ValueError(f"{series.name}: expected complete numeric values.")
    values = series.to_numpy(float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (probability and (values > 1).any()) or (binary and not series.isin([0, 1]).all())):
        raise ValueError(f"{series.name}: invalid target, score or decision.")


def validation_rows(frame, task):
    if task not in TASKS or not {"flight_id", "y_true"} <= set(frame):
        raise ValueError("Expected a supported task, flight_id and y_true.")
    ids = frame["flight_id"]
    pattern = r"2022-\d\d-\d\d\|\d+\|\d+\|[A-Z0-9]{3}\|[A-Z0-9]{3}\|(?:[01]\d[0-5]\d|2[0-3][0-5]\d|2400)"
    if (ids.empty or ids.isna().any() or not ids.is_unique or not pd.api.types.is_string_dtype(ids)
            or not ids.str.fullmatch(pattern).all()):
        raise ValueError("Expected unique normalized 2022 flight IDs.")
    dates = pd.to_datetime(ids.str[:10], format="%Y-%m-%d")
    if "service_date" in frame and not (pd.to_datetime(frame.service_date) == dates).all():
        raise ValueError("Service date differs from flight ID.")
    check_values(frame.y_true, binary=TASKS[task]["kind"] == "classification")
    selected = frame.assign(service_date=dates).loc[dates.between(START, END)]
    if selected.empty:
        raise ValueError("No July–December 2022 validation predictions.")
    return selected.set_index("flight_id").sort_index()


def match(reference, other):
    if (not reference.index.equals(other.index)
            or not np.array_equal(reference.y_true, other.y_true)
            or not reference.service_date.equals(other.service_date)):
        raise ValueError("Unmatched validation cohort: IDs, dates and labels must agree exactly.")


class Archive:
    def __init__(self, source, *, allow_set_d=False):
        path = Path(source)
        if path.is_dir():
            choices = [path / name for name in ("freeze_manifest.json", "metrics.json") if (path / name).is_file()]
            if len(choices) != 1:
                raise ValueError(f"{path}: specify one metrics.json or freeze manifest.")
            path = choices[0]
        if path.suffix != ".json":
            raise ValueError("Expected a JSON manifest or run directory.")
        self.root = path.parent
        self.meta = data = json.loads(path.read_text())
        self.feature = data["feature_set"]
        self.frozen = "selection_rule" in data
        self.baseline = data.get("evaluation_split") == "validation"
        self.name = data.get("run_id", self.root.name)
        self.dataset = data["dataset"]["label_manifest_sha256"]
        linked_delay_archive = (
            allow_set_d and self.feature == "D" and self.frozen
            and set(data["tasks"]) == {"delay_15", "delay_minutes"}
        )
        if (data.get("holdout_used") is not False or (self.feature not in FEATURE_SETS and not linked_delay_archive)
                or not self.name or not self.dataset or not data["tasks"]
                or not set(data["tasks"]) <= TASKS.keys()):
            raise ValueError(f"{path}: invalid validation run metadata.")
        if self.baseline:
            if data["fit_split"] != "train" or self.feature != "A":
                raise ValueError("Expected Set A baselines fitted on train.")
        elif type(data["seed"]) is not int or not data["windows"]:
            raise ValueError("Missing seed or validation windows.")
        if self.frozen:
            for name, (start, end) in WINDOWS.items():
                if data["windows"][name] != {"from": start, "to": end}:
                    raise ValueError("Unexpected validation window in freeze manifest.")
        self.source = {"path": str(path), "id": self.name, "feature_set": self.feature,
                       "dataset": self.dataset, "manifest_sha256": digest(path), "files": {},
                       "commit": data.get("code", data.get("build", {})).get("git_commit")}

    def read(self, task):
        spec = TASKS[task]
        classifier = spec["kind"] == "classification"
        entry = self.meta["tasks"][task]
        if not self.frozen and (entry["kind"] != spec["kind"] or entry["target"] != spec["target"]):
            raise ValueError(f"{task}: incompatible task metadata.")
        prefix = "scores_2022" if self.frozen else "validation_predictions"
        path = self.root / f"{prefix}_{task}.parquet"
        frame = pd.read_parquet(path)
        if not self.baseline and "service_date" not in frame:
            raise ValueError(f"{path}: missing service_date.")
        if self.frozen:
            if entry["family"] not in FAMILIES or not entry["best_params"]:
                raise ValueError("Invalid selected model.")
            if not classifier and (entry.get("threshold") is not None or entry.get("calibrator") is not None):
                raise ValueError("Classifier policy supplied for regression.")
            columns = ["raw"]
            if classifier:
                threshold = entry["threshold"]
                if entry["scores_used"] not in ("raw", "calibrated") or not 0 <= threshold <= 1:
                    raise ValueError("Invalid saved probability policy.")
                columns.extend(["calibrated", "decision"])
        elif self.baseline:
            columns = BASELINES[spec["kind"]]
        else:
            columns = list(entry["families"])
            if not columns or not set(columns) <= set(FAMILIES):
                raise ValueError("Unsupported boosted model family.")
        for column in columns:
            if column not in frame:
                raise ValueError(f"{path}: missing prediction column {column}.")
            check_values(frame[column], probability=classifier, binary=column == "decision")
        frame = validation_rows(frame, task)
        if self.frozen:
            for window, (start, end) in WINDOWS.items():
                if end < START:
                    continue
                subset = frame.loc[frame.service_date.between(start, end), "y_true"]
                counts = ({"positive": int(subset.sum()), "negative": int(len(subset) - subset.sum())}
                          if classifier else {"flights": len(subset)})
                if counts != entry["counts"][window]:
                    raise ValueError(f"{task}: archived counts differ from manifest in {window}.")
        if self.frozen and classifier:
            calibration = entry["calibrator"]
            if not calibration and entry["scores_used"] == "calibrated":
                raise ValueError("Calibrated policy has no fitted sigmoid.")
            calibrated = apply_sigmoid(calibration, frame.raw) if calibration else frame.raw
            if not np.allclose(calibrated, frame.calibrated, atol=1e-7):
                raise ValueError("Saved calibration disagrees with archived scores.")
            if not np.array_equal(frame[entry["scores_used"]] >= threshold, frame.decision):
                raise ValueError("Saved threshold disagrees with archived decisions.")
        self.source["files"][path.name] = digest(path)
        return frame

    def selection(self, task, family):
        entry = self.meta["tasks"][task]
        if self.frozen:
            return {"family": entry["family"], "column": entry.get("scores_used", "raw"),
                    "threshold": entry.get("threshold"), "params": entry["best_params"],
                    "objective": entry["regression_objective"], "run": entry["run"]}
        if self.baseline:
            raise ValueError("Choose a boosted or freeze run as primary.")
        choices = entry["families"]
        selected = family or (next(iter(choices)) if len(choices) == 1 else None)
        if selected not in choices:
            raise ValueError(f"Supply --family for {task} from {list(choices)}.")
        return {"family": selected, "column": selected, "threshold": None,
                "params": choices[selected]["best_params"], "run": self.name,
                "objective": self.meta.get("regression_objective", "squared")}


def weather_flags(directory):
    paths = [directory / f"split=validation/service_month=2022-{month:02d}/weather.parquet"
             for month in range(7, 13)]
    paths = [p for p in paths if p.is_file()]
    names = ["origin_wx_missing", "destination_wx_missing"]
    if not paths:
        raise ValueError("No validation weather found.")
    flags = pd.concat([pd.read_parquet(p, columns=["flight_id", *names]) for p in paths])
    flags = flags.set_index("flight_id", verify_integrity=True)
    for name in names:
        check_values(flags[name], binary=True)
    return flags.any(axis=1)
