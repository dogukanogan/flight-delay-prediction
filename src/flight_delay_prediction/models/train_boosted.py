"""Tune and fit CatBoost, LightGBM, and XGBoost on Set A. The holdout is never read."""

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost
import lightgbm
import numpy as np
import optuna
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
import xgboost

from ..data.dataset import attach_set_c, attach_set_d, attach_weather, linked_only, load_split
from ..evaluation.metrics import classification_metrics, regression_metrics
from .artifacts import artifact_metadata, save_model
from .baselines import TASKS, model_inputs
from .boosted import FAMILIES, BoostedEncoder, make_model, predict, suggest_params
from .train_baselines import _git_commit

SELECTION_END = pd.Timestamp("2022-06-30")
WINDOWS = {
    "selection_2022_jan_jun": "service date through 2022-06-30; used to choose settings",
    "aside_2022_jul_dec": "service dates from 2022-07-01; not used to choose settings",
}


def run_boosted(
    features: Path, labels: Path, output: Path, trials: int = 12, tune_rows: int = 300_000,
    seed: int = 42, baselines: Path | None = None, families: tuple[str, ...] = FAMILIES,
    weather: Path | None = None, set_c: Path | None = None,
    regression_objective: str = "squared", only_tasks: tuple[str, ...] | None = None,
    save_models: bool = False, set_d: Path | None = None,
) -> dict:
    """Tune each family with the same Optuna budget, refit on all training rows, score 2022."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    delay_tasks = delay_task_names()
    if set_d is not None:
        if weather is None or set_c is None:
            raise ValueError("Set D adds to Set C: pass the weather and Set C directories too.")
        only_tasks = only_tasks or delay_tasks
        if set(only_tasks) - set(delay_tasks):
            raise ValueError("Set D is for the delay tasks only: a missing tail number would reveal cancellations.")
    manifest_path = labels / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{labels} has no manifest.json. Build it with build-labels.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    train_table = load_split(features, labels, "train")
    validation_table = load_split(features, labels, "validation")
    extra: list[str] = []
    weather_report = None
    weather_names: list[str] = []
    if weather is not None:
        train_table, extra = attach_weather(train_table, weather, "train")
        weather_names = list(extra)
        validation_table, _ = attach_weather(validation_table, weather, "validation")
        weather_report = json.loads((weather / "weather_report.json").read_text(encoding="utf-8"))
    set_c_report = None
    if set_c is not None:
        train_table, c_names = attach_set_c(train_table, set_c, "train")
        validation_table, _ = attach_set_c(validation_table, set_c, "validation")
        extra = extra + c_names
        set_c_report = json.loads((set_c / "set_c_report.json").read_text(encoding="utf-8"))
        if set_c_report["holdout_included"]:
            raise ValueError("This Set C build includes holdout outcomes; build it without --include-holdout.")
    set_d_report = None
    if set_d is not None:
        train_table, d_names = attach_set_d(train_table, set_d, "train")
        validation_table, _ = attach_set_d(validation_table, set_d, "validation")
        train_table, validation_table = linked_only(train_table), linked_only(validation_table)
        extra = extra + d_names
        set_d_report = json.loads((set_d / "set_d_report.json").read_text(encoding="utf-8"))
        if set_d_report["holdout_included"]:
            raise ValueError("This Set D build includes holdout outcomes; build it without --include-holdout.")
    train, validation = train_table.to_pandas(), validation_table.to_pandas()
    del train_table, validation_table
    validation["service_date"] = pd.to_datetime(validation["service_date"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        tasks = {}
        for name, task in TASKS.items():
            if only_tasks is not None and name not in only_tasks:
                continue
            objective = regression_objective if task["kind"] == "regression" else "squared"
            fit_rows = train[train[task["eligible"]]]
            score_rows = validation[validation[task["eligible"]]]
            fit_inputs, score_inputs = _inputs(fit_rows, extra), _inputs(score_rows, extra)
            y_fit = fit_rows[task["target"]].to_numpy()
            y_score = score_rows[task["target"]].to_numpy()
            encoder = BoostedEncoder(tuple(extra)).fit(fit_inputs)
            selection = (score_rows["service_date"] <= SELECTION_END).to_numpy()

            tune_index = np.random.default_rng(seed).permutation(len(fit_rows))[:tune_rows]
            tune_inputs, y_tune = fit_inputs.iloc[tune_index], y_fit[tune_index]

            summary = {
                "kind": task["kind"], "target": task["target"],
                "train_eligible_count": int(len(fit_rows)),
                "tuning_rows": int(len(tune_index)), "trials_per_family": trials, "families": {},
            }
            predictions = {}
            for family in families:
                frames = {
                    "tune": encoder.transform(tune_inputs, family),
                    "fit": encoder.transform(fit_inputs, family),
                    "score": encoder.transform(score_inputs, family),
                }
                best = _tune(family, task["kind"], frames, y_tune, y_score, selection, trials, seed, objective)
                started = time.time()
                model = make_model(family, task["kind"], best["params"], seed, objective).fit(frames["fit"], y_fit)
                values = predict(model, task["kind"], frames["score"])
                predictions[family] = values
                summary["families"][family] = {
                    "best_params": best["params"],
                    "selection_score": best["score"],
                    "trial_scores": best["history"],
                    "final_fit_and_score_seconds": round(time.time() - started, 1),
                    "metrics": _window_metrics(task["kind"], y_score, values, selection),
                }
                print(f"{name} {family}: selection score {best['score']:.4f}, "
                      f"final fit {summary['families'][family]['final_fit_and_score_seconds']} s",
                      file=sys.stderr, flush=True)
                if save_models:
                    summary["families"][family].update(save_model(
                        result, name, family, encoder, model, _feature_set(weather, set_c, set_d)))
                del frames, model
            if baselines is not None:
                summary["baselines"] = _baseline_metrics(baselines, name, task["kind"], score_rows, selection)
            tasks[name] = summary
            table = pa.table({
                "flight_id": score_rows["flight_id"].to_numpy(),
                "service_date": score_rows["service_date"].dt.date.to_numpy(),
                "y_true": y_score, **predictions,
            })
            pq.write_table(table, result / f"validation_predictions_{name}.parquet")

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "build": {
                "git_commit": _git_commit(), "python": platform.python_version(),
                "catboost": catboost.__version__, "lightgbm": lightgbm.__version__,
                "xgboost": xgboost.__version__, "optuna": optuna.__version__,
                "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            },
            "dataset": {"features": features.name, "labels": labels.name,
                        "label_manifest_sha256": _sha256(manifest_path)},
            "feature_set": _feature_set(weather, set_c, set_d),
            "set_d": None if set_d_report is None else {
                "directory": set_d.name, "version": set_d_report["version"],
                "linked_flights_only": True, "model_input_count": len(d_names),
            },
            "regression_objective": regression_objective,
            "set_c": None if set_c_report is None else {
                "directory": set_c.name, "version": set_c_report["version"],
                "prior_strength": set_c_report["prior_strength"], "model_input_count": len(c_names),
            },
            "weather": None if weather_report is None else {
                "directory": weather.name,
                "weather_sha256": weather_report["weather_sha256"],
                "report_lag_minutes": weather_report["report_lag_minutes"],
                "max_age_minutes": weather_report["max_age_minutes"],
                "stale_after_minutes": weather_report["stale_after_minutes"],
                "model_input_count": len(weather_names),
            },
            "seed": seed, "holdout_used": False,
            "tuning": {
                "sampler": "TPE", "trials_per_family": trials, "tuning_rows_max": tune_rows,
                "tuning_fit_split": "train (random sample)",
                "objective": "average precision (classification) or MAE (regression)",
                "selection_window": "validation service dates through 2022-06-30",
            },
            "windows": WINDOWS,
            "encoding": "carrier, origin, destination categorical; HHMM as minute of day; "
                        "weather and Set C columns numeric with missing values left as NaN",
            "tasks": tasks,
        }
        if save_models:
            splits = json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
            manifest.update(artifact_metadata(output.name, extra),
                            training=splits["train"], validation=splits["validation"])
        (result / "metrics.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        result.rename(output)
    return manifest


def delay_task_names() -> tuple[str, ...]:
    return tuple(name for name, task in TASKS.items() if task["eligible"] == "delay_eligible")


def _feature_set(weather, set_c, set_d=None) -> str:
    """A, B (A plus weather), A+C (A plus Set C), C (all of those), or D (C plus the previous leg)."""
    if set_d is not None:
        return "D"
    if set_c is None:
        return "B" if weather is not None else "A"
    return "C" if weather is not None else "A+C"


def _inputs(frame: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    """The allowlisted Set A inputs plus any Set B columns."""
    inputs = model_inputs(frame)
    for name in extra:
        inputs[name] = frame[name].to_numpy(dtype=float)
    return inputs


def _tune(family, kind, frames, y_tune, y_score, selection, trials, seed, loss="squared") -> dict:
    classification = kind == "classification"
    history = []

    def objective(trial):
        params = suggest_params(family, trial)
        model = make_model(family, kind, params, seed, loss).fit(frames["tune"], y_tune)
        values = predict(model, kind, frames["score"][selection])
        if classification:
            score = classification_metrics(y_score[selection], values)["average_precision"]
        else:
            score = regression_metrics(y_score[selection], values)["mae_minutes"]
        history.append(score)
        return score

    study = optuna.create_study(
        direction="maximize" if classification else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=trials)
    return {"params": study.best_params, "score": study.best_value, "history": history}


def _window_metrics(kind, y, values, selection) -> dict:
    out = {}
    for window, mask in (("selection_2022_jan_jun", selection), ("aside_2022_jul_dec", ~selection)):
        out[window] = (
            classification_metrics(y[mask], values[mask]) if kind == "classification"
            else regression_metrics(y[mask], values[mask])
        )
    return out


def _baseline_metrics(baselines: Path, task: str, kind: str, score_rows, selection) -> dict:
    """Score saved baseline predictions on the same flights and windows."""
    saved = pq.read_table(baselines / f"validation_predictions_{task}.parquet").to_pandas()
    saved = saved.set_index("flight_id").loc[score_rows["flight_id"]]
    y = score_rows[TASKS[task]["target"]].to_numpy()
    out = {}
    for column in saved.columns.drop("y_true"):
        values = saved[column].to_numpy()
        if kind == "classification" and column == "majority_class":
            continue
        out[column] = _window_metrics(kind, y, values, selection)
    return out


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
