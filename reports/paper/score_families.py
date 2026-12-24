"""Post hoc: score all three boosted families on the 2023 holdout for one unified table.

Added on 24 December 2026, after the one-time holdout scoring. It changes no frozen
model, choice or result. It refits the three families on 2019-2021 with the settings
recorded during 2022 tuning, gives each the frozen calibration and threshold rule on
2022 predictions, and scores 2023. The refit of each frozen family must reproduce
its archived holdout predictions.

    python reports/paper/score_families.py --artifacts artifacts --processed data/processed
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from flight_delay_prediction.data.dataset import (
    attach_set_c, attach_set_d, attach_weather, load_split,
)
from flight_delay_prediction.evaluation.holdout import _at_threshold, calibration_error
from flight_delay_prediction.evaluation.metrics import regression_metrics
from flight_delay_prediction.models.baselines import TASKS
from flight_delay_prediction.models.boosted import FAMILIES, BoostedEncoder, make_model, predict
from flight_delay_prediction.models.freeze import WINDOWS, apply_sigmoid, choose_threshold, fit_sigmoid
from flight_delay_prediction.models.train_boosted import _inputs

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = {"C": "freeze_manifest.json", "D": "freeze_manifest_set_d.json"}
RUNS = {"C": "set-c-v2", "D": "set-d-v1"}
TOLERANCE = 1e-3


def window(frame, name):
    low, high = WINDOWS[name]
    dates = pd.to_datetime(frame.service_date)
    return ((dates >= low) & (dates <= high)).to_numpy()


def calibrate(validation, family):
    """The frozen rule: sigmoid on Jul-Sep, Brier choice and F1 threshold on Oct-Dec."""
    y, raw = validation.y_true.to_numpy(), validation[family].to_numpy()
    fit, choose = window(validation, "calibration_2022_jul_sep"), window(validation, "threshold_2022_oct_dec")
    calibrator = fit_sigmoid(raw[fit], y[fit])
    if calibrator is not None and (brier_score_loss(y[choose], apply_sigmoid(calibrator, raw[choose]))
                                   >= brier_score_loss(y[choose], raw[choose])):
        calibrator = None
    scores = raw if calibrator is None else apply_sigmoid(calibrator, raw)
    chosen = choose_threshold(scores[choose], y[choose])
    return calibrator, 0.5 if chosen is None else chosen[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    args = parser.parse_args()
    data = args.processed
    features, labels = data / "set-a-v1", data / "set-a-v2-labels"

    tables = {}
    for split in ("train", "test"):
        base = load_split(features, labels, split, allow_holdout=split == "test")
        base, weather_names = attach_weather(base, data / "set-b-v1-lag0", split)
        base, c_names = attach_set_c(base, data / "set-c-v2-all", split)
        full, d_names = attach_set_d(base, data / "set-d-v1-all", split)
        tables[split] = full.to_pandas()
    extra = {"C": weather_names + c_names, "D": weather_names + c_names + d_names}
    train, test = tables["train"], tables["test"].set_index("flight_id")
    manifests = {key: json.loads((ROOT / "frozen" / name).read_text()) for key, name in MANIFESTS.items()}

    out = {}
    for task_name, task in TASKS.items():
        classification = task["kind"] == "classification"
        archived = pd.read_parquet(args.artifacts / "holdout-2023" / f"predictions_{task_name}.parquet")
        archived = archived.set_index("flight_id")
        rows = test.loc[archived.index]
        y = archived.y_true.to_numpy()
        linked = (rows.prior_link == 1).to_numpy()
        entry = {"eligible": int(len(y)), "methods": {}}
        raws, routed_c = {}, {}
        for feature_set in ("C", "D"):
            frozen = manifests[feature_set]["tasks"].get(task_name)
            if frozen is None:
                continue
            run = RUNS[feature_set] + ("" if classification else "-abs")
            directory = args.artifacts / f"boosted-{run}"
            record = json.loads((directory / "metrics.json").read_text())["tasks"][task_name]["families"]
            fit_rows = linked_only_frame(train) if feature_set == "D" else train
            fit_rows = fit_rows[fit_rows[task["eligible"]]]
            y_fit = fit_rows[task["target"]].to_numpy()
            encoder = BoostedEncoder(tuple(extra[feature_set])).fit(_inputs(fit_rows, extra[feature_set]))
            score_rows = rows[linked] if feature_set == "D" else rows
            score_inputs = _inputs(score_rows.reset_index(), extra[feature_set])
            for family in FAMILIES:
                objective = "squared" if classification else "absolute"
                model = make_model(family, task["kind"], record[family]["best_params"], 42, objective)
                model.fit(encoder.transform(_inputs(fit_rows, extra[feature_set]), family), y_fit)
                raw = predict(model, task["kind"], encoder.transform(score_inputs, family))
                values, threshold, calibrator = raw, None, None
                if classification:
                    validation = pd.read_parquet(directory / f"validation_predictions_{task_name}.parquet")
                    calibrator, threshold = calibrate(validation, family)
                    if calibrator is not None:
                        values = apply_sigmoid(calibrator, raw)
                if feature_set == "C":
                    routed_c[family] = (values, threshold)
                    final, final_threshold = values, threshold
                else:
                    base_values, base_threshold = routed_c[family]
                    final = np.array(base_values, dtype=float)
                    final[linked] = values
                    final_threshold = np.where(linked, threshold, base_threshold) if classification else None

                selected = family == frozen["family"]
                if selected:
                    column = "C_raw" if feature_set == "C" and classification else feature_set
                    difference = float(np.abs((raw if column == "C_raw" else final) - archived[column]).max())
                    if difference > TOLERANCE:
                        raise ValueError(f"{task_name} {feature_set}: refit differs from the archive by {difference:g}.")
                    if classification and abs(threshold - frozen["threshold"]) > TOLERANCE:
                        raise ValueError(f"{task_name} {feature_set}: threshold differs from the frozen one.")
                if classification:
                    metrics = {**_at_threshold(y, final, final_threshold),
                               "calibration_error": calibration_error(y, final),
                               "scores": "calibrated" if calibrator else "raw"}
                else:
                    metrics = regression_metrics(y, final)
                entry["methods"][f"{feature_set}:{family}"] = {
                    **metrics, "frozen_choice": selected,
                    **({"difference_from_archive": difference} if selected else {}),
                }
                print(task_name, feature_set, family, "done", flush=True)
        for name in ("prevalence", "logistic") if classification else ("median", "linear"):
            values = archived[name].to_numpy()
            entry["methods"][name] = (
                {**_at_threshold(y, values, 0.5), "calibration_error": calibration_error(y, values)}
                if classification else regression_metrics(y, values))
        out[task_name] = entry

    result = {
        "note": "Post hoc comparison added after the one-time scoring; no frozen choice or result changed.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tasks": out,
    }
    path = ROOT / "reports" / "holdout-2023" / "families.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("written", path)


def linked_only_frame(frame):
    return frame[frame.prior_link == 1]


if __name__ == "__main__":
    main()
