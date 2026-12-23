"""Freeze the experiment before any 2023 scoring.

Refits the chosen model for each task on the 2019-2021 training rows, calibrates and
sets thresholds on 2022 windows that played no part in choosing settings, saves the
models, and writes a manifest. The 2023 holdout is never read.
"""

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

from ..data.dataset import attach_set_c, attach_set_d, attach_weather, linked_only, load_split
from ..evaluation.metrics import classification_metrics, regression_metrics
from .artifacts import artifact_metadata, save_model
from .baselines import TASKS
from .boosted import BoostedEncoder, make_model, predict
from .train_boosted import _feature_set, _inputs, delay_task_names

WINDOWS = {
    "selection_2022_jan_jun": ("2022-01-01", "2022-06-30"),
    "calibration_2022_jul_sep": ("2022-07-01", "2022-09-30"),
    "threshold_2022_oct_dec": ("2022-10-01", "2022-12-31"),
}
MIN_PER_CLASS = 50
CLIP = 1e-6
TOP_AIRPORTS = 20
REPRODUCTION_TOLERANCE = 1e-3
MANIFEST_NAME = "freeze_manifest.json"


def fit_sigmoid(scores, y) -> dict | None:
    """Platt scaling: a logistic fit on the log-odds of the raw score.

    Returns None unless both classes have at least MIN_PER_CLASS examples.
    """
    y = np.asarray(y, dtype=int)
    positives = int(y.sum())
    if min(positives, y.size - positives) < MIN_PER_CLASS:
        return None
    # C is large so the fit is effectively unpenalized, as in a plain Platt fit.
    model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(scores).reshape(-1, 1), y)
    return {"intercept": float(model.intercept_[0]), "slope": float(model.coef_[0][0])}


def apply_sigmoid(calibrator: dict, scores) -> np.ndarray:
    z = calibrator["intercept"] + calibrator["slope"] * _logit(scores)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(scores) -> np.ndarray:
    p = np.clip(np.asarray(scores, dtype=float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def choose_threshold(scores, y) -> tuple[float, float] | None:
    """The threshold with the highest F1, ties going to the higher threshold.

    Predicts positive when score >= threshold. Returns None if a class is missing.
    """
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    if positives == 0 or positives == y.size:
        return None
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    true_positive = np.cumsum(sorted_y)
    predicted = np.arange(1, y.size + 1)
    group_end = np.append(sorted_scores[1:] != sorted_scores[:-1], True)  # a cut cannot split tied scores
    f1 = 2 * true_positive / (predicted + positives)
    f1 = np.where(group_end, f1, -1.0)
    best = int(np.argmax(f1))  # first maximum is the highest threshold
    return float(sorted_scores[best]), float(f1[best])


def freeze_experiment(
    runs: list[Path], features: Path, labels: Path, output: Path,
    weather: Path | None = None, set_c: Path | None = None, seed: int = 42, allow_dirty: bool = False,
    set_d: Path | None = None,
) -> dict:
    """Freeze the chosen models. The code must be committed unless allow_dirty is set."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    if not allow_dirty and _git(["status", "--porcelain"]) != "":
        raise ValueError("The working tree has uncommitted changes. Commit them so the manifest names the exact code.")
    metrics = {run: json.loads((run / "metrics.json").read_text(encoding="utf-8")) for run in runs}
    expected = _feature_set(weather, set_c, set_d)
    for run, data in metrics.items():
        if data["feature_set"] != expected:
            raise ValueError(f"{run.name} used feature set {data['feature_set']}, not {expected}.")
        if data["seed"] != seed:
            raise ValueError(f"{run.name} used seed {data['seed']}, not {seed}.")
    if any(data["holdout_used"] for data in metrics.values()):
        raise ValueError("A run read the holdout; it cannot be frozen.")

    train_table, validation_table = load_split(features, labels, "train"), load_split(features, labels, "validation")
    extra: list[str] = []
    if weather is not None:
        train_table, extra = attach_weather(train_table, weather, "train")
        validation_table, _ = attach_weather(validation_table, weather, "validation")
    set_c_names: list[str] = []
    if set_c is not None:
        train_table, set_c_names = attach_set_c(train_table, set_c, "train")
        validation_table, _ = attach_set_c(validation_table, set_c, "validation")
    extra = extra + set_c_names
    task_names = tuple(TASKS)
    if set_d is not None:
        train_table, d_names = attach_set_d(train_table, set_d, "train")
        validation_table, _ = attach_set_d(validation_table, set_d, "validation")
        train_table, validation_table = linked_only(train_table), linked_only(validation_table)
        extra = extra + d_names
        task_names = delay_task_names()
    train, validation = train_table.to_pandas(), validation_table.to_pandas()
    del train_table, validation_table
    validation["service_date"] = pd.to_datetime(validation["service_date"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "frozen"
        (result / "models").mkdir(parents=True)
        tasks = {}
        for name in task_names:
            task = TASKS[name]
            run, family, summary = _choose(runs, metrics, name, task["kind"])
            fit_rows = train[train[task["eligible"]]]
            score_rows = validation[validation[task["eligible"]]].reset_index(drop=True)
            y_fit = fit_rows[task["target"]].to_numpy()
            y = score_rows[task["target"]].to_numpy()
            encoder = BoostedEncoder(tuple(extra)).fit(_inputs(fit_rows, extra))
            objective = metrics[run].get("regression_objective", "squared") if task["kind"] == "regression" else "squared"
            model = make_model(family, task["kind"], summary["best_params"], seed, objective)
            model.fit(encoder.transform(_inputs(fit_rows, extra), family), y_fit)
            raw = predict(model, task["kind"], encoder.transform(_inputs(score_rows, extra), family))

            difference = _reproduction_difference(run, name, family, score_rows["flight_id"], raw)
            if difference > REPRODUCTION_TOLERANCE:
                raise ValueError(f"{name}: the refit differs from {run.name} by {difference:g}.")

            saved = save_model(result, name, family, encoder, model, expected, frozen=True)
            masks = {key: ((score_rows["service_date"] >= low) & (score_rows["service_date"] <= high)).to_numpy()
                     for key, (low, high) in WINDOWS.items()}
            entry = {
                "run": run.name, "family": family, "regression_objective": objective,
                "best_params": summary["best_params"], "selection_score": summary["selection_score"],
                "train_rows": int(len(fit_rows)), **saved,
                "max_difference_from_run": difference,
                "counts": _counts(task["kind"], y, masks),
            }
            scores = {"flight_id": score_rows["flight_id"].to_numpy(), "service_date": score_rows["service_date"].dt.date.to_numpy(),
                      "y_true": y, "raw": raw}
            if task["kind"] == "classification":
                entry.update(_calibrate_and_threshold(y, raw, masks, scores))
            else:
                median = float(np.median(y_fit))
                entry["train_median_minutes"] = median
                entry["metrics"] = {
                    key: {"model": regression_metrics(y[m], raw[m]),
                          "train_median": regression_metrics(y[m], np.full(int(m.sum()), median))}
                    for key, m in masks.items()
                }
            pd.DataFrame(scores).to_parquet(result / f"scores_2022_{name}.parquet", index=False)
            tasks[name] = entry
            print(f"{name}: froze {family} from {run.name}", flush=True)

        manifest = {
            "status": "pending_review",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "holdout_used": False,
            "sign_offs": {"author": None, "reviewer": None},
            "code": {"git_commit": _git(["rev-parse", "HEAD"]), "working_tree_clean": _git(["status", "--porcelain"]) == "",
                     "python": platform.python_version(), "packages": _versions()},
            "dataset": _dataset(features, labels, weather, set_c, set_d),
            "feature_set": expected,
            **artifact_metadata(output.name, extra),
            "preprocessing": "carrier, origin, and destination as categories with levels fixed on 2019-2021 rows; "
                             "HHMM as minute of day; added columns numeric with missing values left as NaN",
            "seed": seed,
            "training": "2019-01-01 through 2021-12-31",
            "windows": {key: {"from": low, "to": high} for key, (low, high) in WINDOWS.items()},
            "selection_rule": "per task, the family with the best Jan-Jun 2022 score across the listed runs",
            "calibration_rule": f"sigmoid on Jul-Sep 2022 when each class has at least {MIN_PER_CLASS} examples; "
                                "raw or calibrated by Brier score on Oct-Dec 2022",
            "threshold_rule": "highest F1 on Oct-Dec 2022, ties to the higher threshold; 0.5 if a class is missing",
            "slices": _slices(train, extra),
            "tasks": tasks,
        }
        (result / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result.rename(output)
    return manifest


def _choose(runs, metrics, name, kind):
    best = None
    for run in runs:
        task = metrics[run]["tasks"].get(name)
        if task is None:
            continue
        for family, summary in task["families"].items():
            score = summary["selection_score"]
            better = best is None or (score > best[3] if kind == "classification" else score < best[3])
            if better:
                best = (run, family, summary, score)
    if best is None:
        raise ValueError(f"No run has results for {name}.")
    return best[:3]


def _reproduction_difference(run, name, family, flight_ids, values) -> float:
    saved = pq.read_table(run / f"validation_predictions_{name}.parquet").to_pandas().set_index("flight_id")
    return float(np.abs(saved.loc[flight_ids, family].to_numpy() - values).max())


def _counts(kind, y, masks) -> dict:
    out = {}
    for key, mask in masks.items():
        count = int(mask.sum())
        if kind == "classification":
            positives = int(y[mask].sum())
            out[key] = {"positive": positives, "negative": count - positives}
        else:
            out[key] = {"flights": count}
    return out


def _calibrate_and_threshold(y, raw, masks, scores) -> dict:
    calibration, threshold_window = masks["calibration_2022_jul_sep"], masks["threshold_2022_oct_dec"]
    calibrator = fit_sigmoid(raw[calibration], y[calibration])
    out = {"calibrator": calibrator, "calibration_note": None}
    calibrated = apply_sigmoid(calibrator, raw) if calibrator else raw
    scores["calibrated"] = calibrated
    brier_raw = classification_metrics(y[threshold_window], raw[threshold_window])["brier"]
    brier_calibrated = classification_metrics(y[threshold_window], calibrated[threshold_window])["brier"] if calibrator else None
    use_calibrated = calibrator is not None and brier_calibrated < brier_raw
    out["brier_on_threshold_window"] = {"raw": brier_raw, "calibrated": brier_calibrated}
    out["scores_used"] = "calibrated" if use_calibrated else "raw"
    if calibrator is None:
        out["calibration_note"] = f"a class had fewer than {MIN_PER_CLASS} examples in Jul-Sep 2022; raw scores kept"
    final = calibrated if use_calibrated else raw
    chosen = choose_threshold(final[threshold_window], y[threshold_window])
    if chosen is None:
        out["threshold"], out["threshold_note"] = 0.5, "a class is missing in Oct-Dec 2022; 0.5 used"
    else:
        out["threshold"], out["threshold_note"] = chosen[0], None
    out["metrics"] = {
        key: {"at_threshold": classification_metrics(y[m], final[m], out["threshold"]),
              "at_0.5": classification_metrics(y[m], final[m], 0.5)}
        for key, m in masks.items()
    }
    scores["decision"] = (final >= out["threshold"]).astype(int)
    return out


def _slices(train: pd.DataFrame, extra: list[str]) -> dict:
    top = train["origin"].value_counts().head(TOP_AIRPORTS).index.tolist()
    return {
        "airport": {"rule": f"origin airport; the {TOP_AIRPORTS} busiest origins in 2019-2021, all others pooled as OTHER",
                    "airports": sorted(top)},
        "season": {"rule": "origin-local service month: DJF, MAM, JJA, SON"},
        "month": {"rule": "origin-local service month of the holdout"},
        "missing_weather": {"rule": "origin or destination weather missing flag set",
                            "columns": [name for name in extra if name.endswith("_wx_missing")]},
    }


def _dataset(features, labels, weather, set_c, set_d=None) -> dict:
    info = {"features": features.name, "labels": labels.name,
            "label_manifest_sha256": _sha256(labels / "manifest.json")}
    if weather is not None:
        report = json.loads((weather / "weather_report.json").read_text(encoding="utf-8"))
        info["weather"] = {"directory": weather.name, "weather_sha256": report["weather_sha256"],
                           "report_lag_minutes": report["report_lag_minutes"], "max_age_minutes": report["max_age_minutes"],
                           "stale_after_minutes": report["stale_after_minutes"]}
    if set_c is not None:
        report = json.loads((set_c / "set_c_report.json").read_text(encoding="utf-8"))
        info["set_c"] = {"directory": set_c.name, "version": report["version"], "prior_strength": report["prior_strength"],
                         "outcome_lag_minutes": report.get("outcome_lag_minutes", 0),
                         "prior_from_train_2019_2021": report["prior_from_train_2019_2021"]}
        if "history_sha256" in report:
            info["set_c"]["history_sha256"] = report["history_sha256"]
    if set_d is not None:
        report = json.loads((set_d / "set_d_report.json").read_text(encoding="utf-8"))
        info["set_d"] = {"directory": set_d.name, "version": report["version"],
                         "outcome_lag_minutes": report["outcome_lag_minutes"],
                         "history_sha256": report["history_sha256"]}
    return info


def _versions() -> dict:
    import catboost, lightgbm, optuna, sklearn, xgboost

    return {"catboost": catboost.__version__, "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__,
            "optuna": optuna.__version__, "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
