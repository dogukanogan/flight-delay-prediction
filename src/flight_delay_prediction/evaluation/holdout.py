"""Score the frozen models once on the 2023 holdout, following docs/SUCCESS_CRITERIA.md.

A rehearsal runs the same code on 2022 (the validation split) to check the pipeline.
It reads no 2023 row and needs no sign-off, and its numbers are not results: the
frozen models were calibrated and tuned on parts of 2022.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, brier_score_loss

from ..data.dataset import attach_set_c, attach_set_d, attach_weather, load_split
from ..models.artifacts import load_model
from ..models.baselines import (
    TASKS, clipped_predictions, fit_linear, fit_logistic, model_inputs, positive_scores,
)
from .metrics import classification_metrics, regression_metrics

FEATURE_SETS = ("A", "B", "C")
CALIBRATION_BINS = 10
BRIER_TOLERANCE = 0.0005
LOW_SAMPLE = 100
SIGN_OFF_FIELDS = ("status", "sign_offs")


def calibration_error(y, scores, bins: int = CALIBRATION_BINS) -> float:
    """Expected calibration error over equal-count bins of the score."""
    order = np.argsort(scores, kind="stable")
    y, scores = np.asarray(y, dtype=float)[order], np.asarray(scores, dtype=float)[order]
    return float(sum(
        len(chunk) * abs(y[chunk].mean() - scores[chunk].mean())
        for chunk in np.array_split(np.arange(len(y)), bins) if len(chunk)
    ) / len(y))


def check_signed(artifact: Path, signed: Path, rehearsal: bool) -> dict:
    """Require the reviewed manifest to describe the same freeze as the model directory.

    Only the status and sign-offs may differ. Outside a rehearsal the reviewed
    manifest must be frozen and signed by both people.
    """
    built = json.loads(artifact.read_text(encoding="utf-8"))
    reviewed = json.loads(signed.read_text(encoding="utf-8"))
    strip = lambda data: {key: value for key, value in data.items() if key not in SIGN_OFF_FIELDS}
    if strip(built) != strip(reviewed):
        raise ValueError(f"{signed.name} does not describe the models in {artifact.parent.name}.")
    if not rehearsal:
        offs = reviewed.get("sign_offs") or {}
        if reviewed.get("status") != "frozen" or not offs.get("author") or not offs.get("reviewer"):
            raise PermissionError(f"{signed.name} needs both sign-offs and status 'frozen' before scoring 2023.")
    return reviewed


def check_inputs(manifest: dict, labels: Path, weather: Path, set_c: Path, rehearsal: bool,
                 set_d: Path | None = None) -> None:
    """The data used for scoring must be built the same way as for the freeze."""
    frozen = manifest["dataset"]
    if hashlib.sha256((labels / "manifest.json").read_bytes()).hexdigest() != frozen["label_manifest_sha256"]:
        raise ValueError("The labels differ from the ones used for the freeze.")
    if "weather" in frozen:
        report = json.loads((weather / "weather_report.json").read_text(encoding="utf-8"))
        for key in ("weather_sha256", "report_lag_minutes", "max_age_minutes"):
            if report[key] != frozen["weather"][key]:
                raise ValueError(f"The weather build differs from the freeze: {key}.")
    if "set_c" in frozen:
        report = json.loads((set_c / "set_c_report.json").read_text(encoding="utf-8"))
        for key in ("version", "prior_strength", "outcome_lag_minutes", "prior_from_train_2019_2021"):
            # Set C builds made before the lag option existed have no lag recorded, which means 0.
            if report.get(key, 0 if key == "outcome_lag_minutes" else None) != frozen["set_c"][key]:
                raise ValueError(f"The Set C build differs from the freeze: {key}.")
        if report.get("history_sha256") != frozen["set_c"].get("history_sha256"):
            raise ValueError("The Set C build differs from the freeze: history_sha256.")
        if not rehearsal and not report["holdout_included"]:
            raise ValueError("Build Set C with --include-holdout for the final scoring.")
    if "set_d" in frozen:
        if set_d is None:
            raise ValueError("The frozen Set D models need the Set D directory.")
        report = json.loads((set_d / "set_d_report.json").read_text(encoding="utf-8"))
        for key in ("version", "outcome_lag_minutes", "history_sha256"):
            if report[key] != frozen["set_d"][key]:
                raise ValueError(f"The Set D build differs from the freeze: {key}.")
        if not rehearsal and not report["holdout_included"]:
            raise ValueError("Build Set D with --include-holdout for the final scoring.")


def score_holdout(
    models: list[Path], signed: list[Path], features: Path, labels: Path, weather: Path,
    set_c: Path, output: Path, rehearsal: bool = False, bootstrap: int = 100, seed: int = 42,
    set_d: Path | None = None,
) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. The holdout is scored once.")
    split = "validation" if rehearsal else "test"

    # Every check runs before any holdout row is read.
    frozen = {}
    for directory in models:
        artifact = directory / "freeze_manifest.json"
        feature_set = json.loads(artifact.read_text(encoding="utf-8"))["feature_set"]
        matches = [path for path in signed
                   if json.loads(path.read_text(encoding="utf-8"))["feature_set"] == feature_set]
        if len(matches) != 1:
            raise ValueError(f"Expected one reviewed manifest for feature set {feature_set}.")
        manifest = check_signed(artifact, matches[0], rehearsal)
        check_inputs(manifest, labels, weather, set_c, rehearsal, set_d)
        frozen[feature_set] = (artifact, manifest)
    if set(frozen) - {"D"} != set(FEATURE_SETS):
        raise ValueError(f"Need frozen models for feature sets {', '.join(FEATURE_SETS)}.")

    train = load_split(features, labels, "train").to_pandas()
    base = load_split(features, labels, split, allow_holdout=not rehearsal)
    tables = {"A": base}
    tables["B"] = attach_weather(base, weather, split)[0]
    tables["C"] = attach_set_c(tables["B"], set_c, split)[0]
    if "D" in frozen:
        tables["D"] = attach_set_d(tables["C"], set_d, split)[0]
    rows = {key: table.to_pandas().set_index("flight_id") for key, table in tables.items()}
    order = rows["C"].index
    rows = {key: frame.loc[order] for key, frame in rows.items()}
    full = rows["C"]
    days = pd.to_datetime(full["service_date"])
    primary = frozen["C"][1]

    results = {"tasks": {}}
    slice_rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        for name, task in TASKS.items():
            classification = task["kind"] == "classification"
            eligible = full[task["eligible"]].to_numpy(dtype=bool)
            y = full.loc[eligible, task["target"]].to_numpy(dtype=float)
            fit_rows = train[train[task["eligible"]]]
            y_fit = fit_rows[task["target"]].to_numpy(dtype=float)

            predictions, raw = {}, None
            for feature_set in FEATURE_SETS:
                artifact, manifest = frozen[feature_set]
                # The digest is of a manifest just checked against the reviewed copy.
                model = load_model(artifact, name, trusted_manifest_sha256=_sha256(artifact))
                inputs = rows[feature_set].loc[eligible]
                predictions[feature_set] = model.predict(inputs)
                if feature_set == "C" and classification:
                    calibrator = manifest["tasks"][name]["calibrator"]
                    used_calibrated = model.calibrator is not None
                    uncalibrated = _raw_scores(model, inputs)
                    raw = {"raw": uncalibrated, "used_calibrated": used_calibrated, "calibrator": calibrator}

            # "D" is the routed system: Set D where the previous leg is linked, Set C elsewhere.
            linked = None
            if "D" in frozen and name in frozen["D"][1]["tasks"]:
                artifact = frozen["D"][0]
                model = load_model(artifact, name, trusted_manifest_sha256=_sha256(artifact))
                inputs = rows["D"].loc[eligible]
                linked = (inputs["prior_link"] == 1).to_numpy()
                routed = np.array(predictions["C"], dtype=float)
                if linked.any():
                    routed[linked] = model.predict(inputs.loc[linked])
                predictions["D"] = routed

            fit_inputs, score_inputs = model_inputs(fit_rows), model_inputs(full.loc[eligible])
            if classification:
                logistic, _ = fit_logistic(fit_inputs, y_fit)
                predictions["logistic"] = positive_scores(logistic, score_inputs)
                predictions["prevalence"] = np.full(len(y), y_fit.mean())
            else:
                linear, _ = fit_linear(fit_inputs, y_fit)
                predictions["linear"] = clipped_predictions(linear, score_inputs)
                predictions["median"] = np.full(len(y), np.median(y_fit))

            entry = {"eligible": int(len(y)), "methods": {}}
            if classification:
                entry["positive"] = int(y.sum())
            for method, values in predictions.items():
                if classification:
                    threshold = frozen[method][1]["tasks"][name]["threshold"] if method in frozen else 0.5
                    if method == "D":
                        threshold = np.where(linked, threshold, frozen["C"][1]["tasks"][name]["threshold"])
                    metrics = {
                        "at_threshold": _at_threshold(y, values, threshold),
                        "at_0.5": classification_metrics(y, values, 0.5),
                        "calibration_error": calibration_error(y, values),
                    }
                else:
                    metrics = regression_metrics(y, values)
                entry["methods"][method] = metrics
            entry["differences"] = _differences(
                task["kind"], y, predictions, days[eligible], bootstrap, seed)
            if linked is not None:
                score = classification_metrics if classification else regression_metrics
                entry["linked"] = {
                    "flights": int(linked.sum()), "share": float(linked.mean()),
                    **{method: score(y[linked], predictions[method][linked]) for method in ("C", "D")},
                }
            if classification:
                entry["brier_frozen_choice"] = _brier_choice(y, raw)
            results["tasks"][name] = entry

            saved = {"flight_id": order[eligible].to_numpy(), "service_date": days[eligible].dt.date.to_numpy(),
                     "y_true": y, **predictions}
            if classification:
                saved["C_raw"] = raw["raw"]
            pd.DataFrame(saved).to_parquet(result / f"predictions_{name}.parquet", index=False)
            threshold = primary["tasks"][name].get("threshold")
            slice_rows.extend(_slices(name, task["kind"], full.loc[eligible], days[eligible], y,
                                      predictions, threshold, primary["slices"]))

        results.update(
            run="rehearsal_2022" if rehearsal else "holdout_2023",
            holdout_used=not rehearsal,
            split=split,
            created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            seed=seed,
            bootstrap_resamples=bootstrap,
            manifests={key: {"sha256": _sha256(path), "git_commit": manifest["code"]["git_commit"]}
                       for key, (path, manifest) in frozen.items()},
            claims=_claims(results["tasks"]),
        )
        (result / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(slice_rows).to_csv(result / "slices.csv", index=False)
        result.rename(output)
    return results


def _at_threshold(y, values, threshold) -> dict:
    """classification_metrics, also for one threshold per row (the routed system)."""
    if np.ndim(threshold) == 0:
        return classification_metrics(y, values, threshold)
    out = classification_metrics(y, values)
    decided = classification_metrics(y, (values >= threshold).astype(float), 0.5)
    out.update({key: decided[key] for key in ("precision", "recall", "f1", "confusion_matrix")})
    out["threshold"] = "per row: the Set D threshold where linked, the Set C threshold elsewhere"
    return out


def _raw_scores(model, inputs) -> np.ndarray:
    from ..models.boosted import predict

    return predict(model.model, TASKS[model.task]["kind"], model.encoder.transform(inputs, model.family))


def _brier_choice(y, raw) -> dict:
    """Brier score of the frozen choice and of the alternative, for claim 3."""
    from ..models.freeze import apply_sigmoid

    uncalibrated = float(brier_score_loss(y, raw["raw"]))
    if raw["calibrator"] is None:
        return {"used": uncalibrated, "other": None}
    calibrated = float(brier_score_loss(y, apply_sigmoid(raw["calibrator"], raw["raw"])))
    used, other = (calibrated, uncalibrated) if raw["used_calibrated"] else (uncalibrated, calibrated)
    return {"used": used, "other": other}


def _differences(kind, y, predictions, days, bootstrap, seed) -> dict:
    """First minus second, with a 95% service-day bootstrap interval."""
    if kind == "classification":
        metric, pairs = average_precision_score, [("C", "B"), ("B", "A"), ("C", "logistic"), ("C", "prevalence")]
    else:
        metric = lambda truth, values: np.abs(values - truth).mean()
        pairs = [("C", "B"), ("B", "A"), ("C", "linear"), ("C", "median")]
    if "D" in predictions:
        pairs.append(("D", "C"))
    groups = pd.Series(np.arange(len(y))).groupby(days.to_numpy()).apply(np.asarray).tolist()
    rng = np.random.default_rng(seed)
    names = sorted({name for pair in pairs for name in pair})
    samples = {name: [] for name in names}
    for _ in range(bootstrap):
        draw = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for name in names:
            samples[name].append(metric(y[draw], predictions[name][draw]))
    out = {}
    for first, second in pairs:
        row = {"difference": float(metric(y, predictions[first]) - metric(y, predictions[second]))}
        if bootstrap > 0:
            spread = np.array(samples[first]) - np.array(samples[second])
            row["ci_low"], row["ci_high"] = (float(q) for q in np.percentile(spread, [2.5, 97.5]))
        out[f"{first}_minus_{second}"] = row
    return out


def _claims(tasks: dict) -> dict:
    """Apply the written pass conditions. None means no interval was computed."""
    def better(row, higher_is_better):
        if "ci_low" not in row:
            return None
        return row["ci_low"] > 0 if higher_is_better else row["ci_high"] < 0

    def combine(values):
        return None if any(v is None for v in values) else all(values)

    claims = {"1_beats_baselines": {}, "2_information_helps": {},
              "3_usable_probabilities": {}, "4_threshold_beats_half": {}}
    for name, entry in tasks.items():
        higher = TASKS[name]["kind"] == "classification"
        diffs = entry["differences"]
        baselines = ("logistic", "prevalence") if higher else ("median",)
        claims["1_beats_baselines"][name] = combine([better(diffs[f"C_minus_{b}"], higher) for b in baselines])
        if "D_minus_C" in diffs:
            claims.setdefault("5_previous_leg_helps", {})[name] = better(diffs["D_minus_C"], higher)
        claims["2_information_helps"][name] = combine(
            [better(diffs["C_minus_B"], higher), better(diffs["B_minus_A"], higher)])
        if higher:
            brier = entry["brier_frozen_choice"]
            claims["3_usable_probabilities"][name] = (
                brier["other"] is None or brier["used"] - brier["other"] <= BRIER_TOLERANCE)
            chosen = entry["methods"]["C"]
            claims["4_threshold_beats_half"][name] = (
                (chosen["at_threshold"]["f1"] or 0) > (chosen["at_0.5"]["f1"] or 0))
    return claims


def _slices(task, kind, frame, days, y, predictions, threshold, definition) -> list[dict]:
    """One row per group and feature set, with counts and a low-sample mark."""
    airports = set(definition["airport"]["airports"])
    month = days.dt.month
    season = month.map(lambda m: ("DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA",
                                  "SON", "SON", "SON", "DJF")[m - 1])
    columns = definition["missing_weather"]["columns"]
    missing = (frame[columns].to_numpy(dtype=float) == 1).any(axis=1)
    groupings = {
        "airport": frame["origin"].where(frame["origin"].isin(airports), "OTHER").to_numpy(),
        "season": season.to_numpy(),
        "month": days.dt.strftime("%Y-%m").to_numpy(),
        "missing_weather": np.where(missing, "missing", "present"),
    }
    rows = []
    for grouping, labels in groupings.items():
        for label in sorted(set(labels)):
            mask = labels == label
            positives = int(y[mask].sum()) if kind == "classification" else None
            count = int(mask.sum())
            for method in (key for key in (*FEATURE_SETS, "D") if key in predictions):
                values = predictions[method][mask]
                row = {"task": task, "slice": grouping, "group": label, "feature_set": method,
                       "flights": count, "positive": positives,
                       "low_sample": (positives if kind == "classification" else count) < LOW_SAMPLE}
                if kind == "classification":
                    both = 0 < positives < count
                    row["average_precision"] = float(average_precision_score(y[mask], values)) if both else None
                    row["brier"] = float(brier_score_loss(y[mask], values))
                    if method == "C":
                        row["f1"] = classification_metrics(y[mask], values, threshold)["f1"]
                else:
                    row["mae_minutes"] = float(np.abs(values - y[mask]).mean())
                rows.append(row)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
