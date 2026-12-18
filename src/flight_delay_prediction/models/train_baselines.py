"""Fit the Set A baselines on the training split and score the validation split."""

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn

from ..data.dataset import load_split
from ..evaluation.metrics import classification_metrics, regression_metrics
from .baselines import (
    TASKS, ConstantClassifier, MedianRegressor, clipped_predictions, fit_linear,
    fit_logistic, model_inputs, positive_scores,
)

DEFAULT_THRESHOLD = 0.5


def run_baselines(features: Path, labels: Path, output: Path) -> dict:
    """Train on 2019-2021 and evaluate on 2022. The 2023 holdout is never read."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    manifest_path = labels / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{labels} has no manifest.json. Build it with build-labels.")

    train = load_split(features, labels, "train").to_pandas()
    validation = load_split(features, labels, "validation").to_pandas()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        tasks = {}
        for name, task in TASKS.items():
            fit_rows = train[train[task["eligible"]]]
            score_rows = validation[validation[task["eligible"]]]
            fit_inputs, score_inputs = model_inputs(fit_rows), model_inputs(score_rows)
            y_fit = fit_rows[task["target"]].to_numpy()
            y_score = score_rows[task["target"]].to_numpy()
            if task["kind"] == "classification":
                summary, predictions = _classification(fit_inputs, y_fit, score_inputs, y_score)
            else:
                summary, predictions = _regression(fit_inputs, y_fit, score_inputs, y_score)
            summary.update(train_eligible_count=int(len(fit_rows)), target=task["target"])
            tasks[name] = summary
            table = pa.table({"flight_id": score_rows["flight_id"].to_numpy(), "y_true": y_score, **predictions})
            pq.write_table(table, result / f"validation_predictions_{name}.parquet")

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "build": {
                "git_commit": _git_commit(),
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
            },
            "dataset": {
                "label_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "source_archive_sha256": json.loads(manifest_path.read_text())["source"]["archive_sha256"],
                "features": features.name,
                "labels": labels.name,
            },
            "feature_set": "A",
            "fit_split": "train",
            "evaluation_split": "validation",
            "holdout_used": False,
            "classifier_decision_threshold": DEFAULT_THRESHOLD,
            "logistic_regression": {"penalty": "l2", "C": 1.0, "class_weight": None},
            "tasks": tasks,
        }
        (result / "metrics.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        result.rename(output)
    return manifest


def _classification(fit_inputs, y_fit, score_inputs, y_score) -> tuple[dict, dict]:
    constant = ConstantClassifier().fit(y_fit)
    size = len(y_score)
    logistic, omitted = fit_logistic(fit_inputs, y_fit)
    scores = positive_scores(logistic, score_inputs)
    prevalence_scores = constant.scores(size)
    summary = {
        "kind": "classification",
        "training_prevalence": constant.prevalence_,
        "majority_class": constant.majority_class_,
        "omitted_numeric_features": omitted,
        "models": {
            "prevalence": classification_metrics(y_score, prevalence_scores),
            "majority_class": classification_metrics(
                y_score, constant.decisions(size), threshold=DEFAULT_THRESHOLD
            ),
            "logistic_regression": classification_metrics(y_score, scores, threshold=DEFAULT_THRESHOLD),
        },
    }
    return summary, {
        "prevalence": prevalence_scores, "majority_class": constant.decisions(size),
        "logistic_regression": scores,
    }


def _regression(fit_inputs, y_fit, score_inputs, y_score) -> tuple[dict, dict]:
    median = MedianRegressor().fit(y_fit)
    size = len(y_score)
    linear, omitted = fit_linear(fit_inputs, y_fit)
    linear_predictions = clipped_predictions(linear, score_inputs)
    median_predictions = median.predict(size)
    summary = {
        "kind": "regression",
        "training_median_minutes": median.median_,
        "omitted_numeric_features": omitted,
        "models": {
            "median": regression_metrics(y_score, median_predictions),
            "ols_linear_regression": regression_metrics(y_score, linear_predictions),
        },
    }
    return summary, {"median": median_predictions, "ols_linear_regression": linear_predictions}


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
